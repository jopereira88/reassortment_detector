"""Equivalence tests for the collapsed, parallel implementations of hot stages.

The screening and bootstrap-confirmation stages were restructured to collapse
assemblies that cannot be distinguished by the data (identical tip pairs) onto
weighted representatives, and to replay bootstrap replicates from a compact
postorder encoding. These tests pin those optimisations to the straightforward
per-assembly reference implementations they replaced.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from reassortment_detector.config import (
    PhylogenyConfig,
    ScreeningConfig,
    StringencyProfile,
)
from reassortment_detector.core.distances import (
    build_screening_classes,
    compute_class_screening_metrics,
    compute_knn_overlap,
    compute_patristic_matrix,
    compute_spearman_correlations,
    run_dual_metric_screening,
    screen_segment_pair,
)
from reassortment_detector.core.splits import (
    confirm_bootstrap_splits,
    extract_forest_split_frequencies,
    extract_induced_split_frequencies,
)
from reassortment_detector.io.metadata import load_metadata
from reassortment_detector.io.trees import load_all_segment_trees, load_segment_trees

HEADER = (
    "organism;cluster_number;centroid;accession;assembly;segment;genotype;"
    "ha_subtype;na_subtype;host;country;collection_date;length;identity_to_centroid\n"
)


def _random_distance_matrix(n_tips: int, seed: int) -> np.ndarray:
    """Build a symmetric, zero-diagonal distance matrix with repeated values.

    Parameters
    ----------
    n_tips : int
        Matrix dimension.
    seed : int
        Seed for the random generator.

    Returns
    -------
    np.ndarray
        Symmetric ``float64`` matrix with ties, to exercise tie handling.
    """
    rng = np.random.default_rng(seed)
    # Coarse rounding deliberately creates ties, which rank averaging and the
    # tie-inclusive k-NN threshold must handle identically in both paths.
    upper = np.round(rng.uniform(0.0, 0.2, size=(n_tips, n_tips)), 3)
    matrix = np.triu(upper, 1)
    matrix = matrix + matrix.T
    np.fill_diagonal(matrix, 0.0)
    return matrix


def test_collapsed_screening_matches_per_assembly_reference() -> None:
    """Weighted class metrics must match the dense per-assembly computation."""
    rng = np.random.default_rng(7)
    n_tips_i, n_tips_j = 11, 9
    matrix_i = _random_distance_matrix(n_tips_i, seed=1)
    matrix_j = _random_distance_matrix(n_tips_j, seed=2)

    # 40 assemblies drawn from a small tip pool, so most tip pairs repeat.
    n_asm = 40
    tips_i = rng.integers(0, n_tips_i, size=n_asm)
    tips_j = rng.integers(0, n_tips_j, size=n_asm)

    class_key_to_index: dict[tuple[int, int], int] = {}
    class_of_assembly: list[int] = []
    weights: list[int] = []
    positions_i: list[int] = []
    positions_j: list[int] = []
    for asm in range(n_asm):
        key = (int(tips_i[asm]), int(tips_j[asm]))
        index = class_key_to_index.get(key)
        if index is None:
            index = len(weights)
            class_key_to_index[key] = index
            weights.append(0)
            positions_i.append(key[0])
            positions_j.append(key[1])
        weights[index] += 1
        class_of_assembly.append(index)

    assert len(weights) < n_asm, "fixture should actually collapse assemblies"

    from reassortment_detector.core.distances import ScreeningUnitClasses

    classes = ScreeningUnitClasses(
        shared_assemblies=[f"ASM{idx}" for idx in range(n_asm)],
        class_of_assembly=np.asarray(class_of_assembly, dtype=np.int64),
        weights=np.asarray(weights, dtype=np.int64),
        tip_positions_i=np.asarray(positions_i, dtype=np.intp),
        tip_positions_j=np.asarray(positions_j, dtype=np.intp),
    )

    # Reference: expand to the full assembly-by-assembly distance matrices.
    asm_i = matrix_i[np.ix_(tips_i, tips_i)]
    asm_j = matrix_j[np.ix_(tips_j, tips_j)]

    for k in (1, 3, 10):
        ref_overlaps, ref_divergences = compute_knn_overlap(asm_i, asm_j, k=k)
        ref_rhos = compute_spearman_correlations(asm_i, asm_j)

        overlaps, divergences, rhos = compute_class_screening_metrics(
            matrix_i=matrix_i,
            matrix_j=matrix_j,
            classes=classes,
            k=k,
        )

        for asm in range(n_asm):
            class_idx = class_of_assembly[asm]
            # k-NN overlap and divergence are exact: both reduce to integer
            # counts and to selecting the same matrix entries.
            assert overlaps[class_idx] == ref_overlaps[asm]
            assert divergences[class_idx] == ref_divergences[asm]
            # Spearman aggregates the same terms in a different order, so it is
            # equal only up to floating-point associativity.
            assert rhos[class_idx] == pytest.approx(ref_rhos[asm], abs=1e-12)


def _write_segment_fixture(
    tmp_path: Path,
    rows: list[str],
    replicates: dict[str, list[str]],
) -> tuple[Path, dict[str, tuple[Path, Path]]]:
    """Write a metadata table and per-segment tree files.

    Parameters
    ----------
    tmp_path : Path
        Pytest temporary directory.
    rows : list[str]
        Metadata rows.
    replicates : dict[str, list[str]]
        Newick replicate strings keyed by segment.

    Returns
    -------
    tuple[Path, dict[str, tuple[Path, Path]]]
        Metadata path and per-segment ``(contree, ufboot)`` paths.
    """
    meta_path = tmp_path / "metadata.csv"
    meta_path.write_text(HEADER + "\n".join(rows) + "\n", encoding="utf-8")

    tree_paths: dict[str, tuple[Path, Path]] = {}
    for segment, trees in replicates.items():
        c_path = tmp_path / f"{segment}.contree"
        u_path = tmp_path / f"{segment}.ufboot"
        c_path.write_text(trees[0].strip() + "\n", encoding="utf-8")
        u_path.write_text("\n".join(t.strip() for t in trees) + "\n", encoding="utf-8")
        tree_paths[segment] = (c_path, u_path)
    return meta_path, tree_paths


def _shared_centroid_fixture(tmp_path: Path) -> tuple[Path, dict[str, tuple[Path, Path]]]:
    """Build a two-segment fixture where several assemblies share centroids.

    Parameters
    ----------
    tmp_path : Path
        Pytest temporary directory.

    Returns
    -------
    tuple[Path, dict[str, tuple[Path, Path]]]
        Metadata path and per-segment ``(contree, ufboot)`` paths.
    """
    rows: list[str] = []
    # A1/A2/A3 share one PB2 centroid and one HA centroid: one unit class.
    for idx, asm in enumerate(["A1", "A2", "A3"], start=1):
        rows.append(
            f"IAV;1;T_A;ACC_P{idx};{asm};PB2;G1;H1;N1;Human;PT;2025-01-01;2280;99.9"
        )
        rows.append(
            f"IAV;1;H_A;ACC_H{idx};{asm};HA;G1;H1;N1;Human;PT;2025-01-01;1700;99.9"
        )
    for idx, asm in enumerate(["B1", "B2", "C1", "C2", "JUMP"], start=10):
        rows.append(
            f"IAV;{idx};T_{asm};ACC_P{idx};{asm};PB2;G1;H1;N1;Human;PT;2025-01-01;2280;100.0"
        )
        rows.append(
            f"IAV;{idx};H_{asm};ACC_H{idx};{asm};HA;G1;H1;N1;Human;PT;2025-01-01;1700;100.0"
        )

    pb2 = (
        "(((T_A:0.01,T_JUMP:0.012):0.01,(T_B1:0.01,T_B2:0.011):0.02):0.1,"
        "(T_C1:0.01,T_C2:0.013):0.1);"
    )
    ha = (
        "((H_A:0.01,(H_B1:0.01,H_B2:0.011):0.02):0.1,"
        "((H_C1:0.01,H_C2:0.013):0.02,H_JUMP:0.015):0.1);"
    )
    return _write_segment_fixture(
        tmp_path,
        rows,
        {"PB2": [pb2] * 20, "HA": [ha] * 20},
    )


def test_screening_pipeline_matches_dense_reference(tmp_path: Path) -> None:
    """Full screening over shared centroids must match the dense reference path."""
    meta_path, tree_paths = _shared_centroid_fixture(tmp_path)
    meta_idx = load_metadata(meta_path)
    phylogeny = PhylogenyConfig(
        active_profile="standard_95",
        profile=StringencyProfile(95.0, 95.0, 95.0),
    )
    segment_trees = load_all_segment_trees(tree_paths, meta_idx, phylogeny)
    matrices = {
        seg: compute_patristic_matrix(trees) for seg, trees in segment_trees.items()
    }
    config = ScreeningConfig(knn_k=3, knn_overlap_threshold=0.5, spearman_threshold=0.8)

    results = screen_segment_pair(
        segment_i="HA",
        segment_j="PB2",
        matrix_i=matrices["HA"],
        matrix_j=matrices["PB2"],
        metadata_index=meta_idx,
        screening_config=config,
    )

    classes = build_screening_classes(
        segment_i="HA",
        segment_j="PB2",
        matrix_i=matrices["HA"],
        matrix_j=matrices["PB2"],
        metadata_index=meta_idx,
    )
    assert classes is not None
    tips_i = classes.tip_positions_i[classes.class_of_assembly]
    tips_j = classes.tip_positions_j[classes.class_of_assembly]
    asm_i = matrices["HA"].matrix[np.ix_(tips_i, tips_i)]
    asm_j = matrices["PB2"].matrix[np.ix_(tips_j, tips_j)]

    ref_overlaps, ref_divergences = compute_knn_overlap(asm_i, asm_j, k=config.knn_k)
    ref_rhos = compute_spearman_correlations(asm_i, asm_j)

    assert len(results) == len(classes.shared_assemblies)
    for position, result in enumerate(results):
        assert result.assembly == classes.shared_assemblies[position]
        assert result.knn_overlap == ref_overlaps[position]
        assert result.patristic_divergence == ref_divergences[position]
        assert result.spearman_rho == pytest.approx(ref_rhos[position], abs=1e-12)


def test_forest_split_frequencies_match_parsed_trees(tmp_path: Path) -> None:
    """Replaying the encoded forest must reproduce tree-based split frequencies."""
    meta_path, tree_paths = _shared_centroid_fixture(tmp_path)
    meta_idx = load_metadata(meta_path)
    contree_path, ufboot_path = tree_paths["PB2"]

    segment = load_segment_trees(
        segment="PB2",
        contree_path=contree_path,
        ufboot_path=ufboot_path,
        expected_centroids=set(meta_idx.tip_to_assemblies["PB2"].keys()),
        keep_bootstrap_trees=True,
    )

    # One bit per assembly, as the original per-assembly projection did.
    assemblies = [
        asm
        for asm in meta_idx.assemblies
        if "PB2" in meta_idx.assembly_to_tips[asm]
    ]
    tip_bitmasks: dict[str, int] = {}
    for bit, asm in enumerate(assemblies):
        tip = meta_idx.assembly_to_tips[asm]["PB2"]
        tip_bitmasks[tip] = tip_bitmasks.get(tip, 0) | (1 << bit)

    reference = extract_induced_split_frequencies(
        trees=segment.ufboot_trees,
        tip_bitmasks=tip_bitmasks,
        n_shared_assemblies=len(assemblies),
        min_frequency=70.0,
    )

    # Collapsed: one bit per distinct tip, weighted by its assembly count.
    tip_order = segment.tip_labels
    tip_to_class = {label: idx for idx, label in enumerate(tip_order)}
    class_weights = [0] * len(tip_order)
    for asm in assemblies:
        class_weights[tip_to_class[meta_idx.assembly_to_tips[asm]["PB2"]]] += 1

    collapsed = extract_forest_split_frequencies(
        forest=segment.forest,
        tip_masks=[1 << tip_to_class[label] for label in tip_order],
        tip_weights=class_weights,
        n_units=len(tip_order),
        total_weight=len(assemblies),
        min_frequency=70.0,
    )

    assert len(collapsed) == len(reference)
    assert sorted(collapsed.values()) == sorted(reference.values())


def test_parallel_jobs_match_serial_results(tmp_path: Path) -> None:
    """Running stages across worker processes must not change any result."""
    meta_path, tree_paths = _shared_centroid_fixture(tmp_path)
    meta_idx = load_metadata(meta_path)
    phylogeny = PhylogenyConfig(
        active_profile="standard_95",
        profile=StringencyProfile(95.0, 95.0, 95.0),
    )
    config = ScreeningConfig(knn_k=3, knn_overlap_threshold=0.5, spearman_threshold=0.8)

    serial_trees = load_all_segment_trees(tree_paths, meta_idx, phylogeny, jobs=1)
    parallel_trees = load_all_segment_trees(tree_paths, meta_idx, phylogeny, jobs=4)

    assert sorted(serial_trees) == sorted(parallel_trees)
    for segment, trees in serial_trees.items():
        other = parallel_trees[segment]
        assert trees.tip_labels == other.tip_labels
        assert trees.forest.n_replicates == other.forest.n_replicates
        assert np.array_equal(trees.forest.tokens, other.forest.tokens)
        assert np.array_equal(trees.forest.offsets, other.forest.offsets)

    serial_screen = run_dual_metric_screening(meta_idx, serial_trees, config, jobs=1)
    parallel_screen = run_dual_metric_screening(meta_idx, parallel_trees, config, jobs=4)
    assert serial_screen.pair_results == parallel_screen.pair_results
    assert serial_screen.candidate_assemblies == parallel_screen.candidate_assemblies

    serial_splits = confirm_bootstrap_splits(
        meta_idx, serial_trees, phylogeny, serial_screen, jobs=1
    )
    parallel_splits = confirm_bootstrap_splits(
        meta_idx, parallel_trees, phylogeny, parallel_screen, jobs=4
    )
    assert serial_splits.pair_conflicts == parallel_splits.pair_conflicts
    assert serial_splits.confirmed_pairs == parallel_splits.confirmed_pairs


def test_incompatibility_prefilter_matches_brute_force() -> None:
    """The vectorized four-gamete pre-filter must select exactly the same pairs."""
    from reassortment_detector.core.splits import (
        _IncompatibilityFilter,
        find_incompatible_split_quadrants,
    )

    rng = np.random.default_rng(11)
    n_units = 137  # deliberately not a multiple of 64
    full_mask = (1 << n_units) - 1

    def random_split() -> int:
        """Draw a random non-trivial canonical split bitmask.

        Returns
        -------
        int
            Canonical split bitmask over ``n_units`` units.
        """
        while True:
            mask = int(rng.integers(0, 1 << 62)) | (int(rng.integers(0, 1 << 62)) << 62)
            mask &= full_mask
            ones = mask.bit_count()
            if 2 <= ones <= n_units - 2:
                complement = full_mask ^ mask
                return mask if mask < complement else complement

    splits_i = [random_split() for _ in range(40)]
    splits_j = [random_split() for _ in range(60)]
    # Include exact duplicates, which must stay compatible with themselves.
    splits_j.extend(splits_i[:5])

    pre_filter = _IncompatibilityFilter(splits_j, n_units)
    for split_i in splits_i:
        expected = [
            index
            for index, split_j in enumerate(splits_j)
            if find_incompatible_split_quadrants(split_i, split_j, full_mask)
        ]
        assert list(pre_filter.partners(split_i)) == expected


def test_incompatibility_prefilter_handles_nested_and_disjoint_splits() -> None:
    """Nested, disjoint, and complementary splits must never be reported."""
    from reassortment_detector.core.splits import _IncompatibilityFilter

    n_units = 70  # spans two words, with the upper word partly used
    nested_outer = 0b1111
    nested_inner = 0b0011
    disjoint = 0b110000
    crossing = 0b1001100

    pre_filter = _IncompatibilityFilter(
        [nested_inner, disjoint, nested_outer, crossing], n_units
    )
    partners = list(pre_filter.partners(nested_outer))

    # Only the crossing split shares members with, and members outside, both sides.
    assert partners == [3]


def test_patristic_matrix_matches_treeswift_distance_matrix(tmp_path: Path) -> None:
    """The vectorized patristic fill must match treeswift's own distance matrix."""
    import random

    import treeswift

    from reassortment_detector.io.trees import SegmentTrees
    from reassortment_detector.io.forest import BootstrapForest

    rng = random.Random(23)

    def random_newick(n_tips: int) -> str:
        """Build a random tree with varied branch lengths and a polytomy.

        Parameters
        ----------
        n_tips : int
            Number of tips.

        Returns
        -------
        str
            Newick string.
        """
        nodes = [f"T{idx}:{rng.uniform(0.001, 0.2):.4f}" for idx in range(n_tips)]
        while len(nodes) > 1:
            take = min(rng.choice([2, 2, 2, 3]), len(nodes))
            picked = [nodes.pop(rng.randrange(len(nodes))) for _ in range(take)]
            nodes.append(f"({','.join(picked)}):{rng.uniform(0.001, 0.2):.4f}")
        return nodes[0].rsplit(":", 1)[0] + ";"

    for n_tips in (2, 3, 8, 40):
        newick = random_newick(n_tips)
        tree = treeswift.read_tree_newick(newick)
        tip_labels = tuple(sorted(str(leaf.label) for leaf in tree.traverse_leaves()))

        segment = SegmentTrees(
            segment="PB2",
            contree=tree,
            forest=BootstrapForest(
                segment="PB2",
                tip_labels=tip_labels,
                tokens=np.zeros(0, dtype=np.int32),
                offsets=np.zeros(1, dtype=np.int64),
            ),
            ufboot_trees=[],
            tip_labels=tip_labels,
            tip_name_map={label: label for label in tip_labels},
            unmatched_metadata_tips=(),
        )

        result = compute_patristic_matrix(segment)
        reference = treeswift.read_tree_newick(newick).distance_matrix(leaf_labels=True)

        for label_a, row in reference.items():
            index_a = result.tip_to_index[str(label_a)]
            for label_b, distance in row.items():
                index_b = result.tip_to_index[str(label_b)]
                assert result.matrix[index_a, index_b] == pytest.approx(
                    float(distance), rel=1e-12, abs=1e-15
                )
        assert np.array_equal(result.matrix, result.matrix.T)
        assert np.all(np.diag(result.matrix) == 0.0)


def test_sort_order_reuse_matches_independent_sorting() -> None:
    """Order-reusing rank and quantile helpers must match the standalone versions."""
    from reassortment_detector.core.distances import (
        _kth_smallest_from_sorted_order,
        _ranks_from_sorted_order,
        _weighted_average_ranks,
        _weighted_kth_smallest,
    )
    from scipy.stats import rankdata

    rng = np.random.default_rng(31)
    for size in (1, 2, 5, 50):
        # Coarse rounding guarantees tie groups of varying width.
        values = np.round(rng.uniform(0.0, 0.05, size=size), 3)
        weights = rng.integers(0, 4, size=size).astype(np.int64)
        if weights.sum() == 0:
            weights[0] = 1
        order = np.argsort(values, kind="stable")

        assert np.array_equal(
            _ranks_from_sorted_order(values, weights, order),
            _weighted_average_ranks(values, weights),
        )

        # Both must equal scipy's ranks over the explicitly expanded multiset.
        expanded = np.repeat(values, weights)
        expanded_ranks = rankdata(expanded, method="average")
        for position, value in enumerate(values):
            if weights[position] == 0:
                continue
            matching = expanded_ranks[expanded == value]
            assert _weighted_average_ranks(values, weights)[position] == pytest.approx(
                matching.mean()
            )

        for k in range(1, int(weights.sum()) + 1):
            assert _kth_smallest_from_sorted_order(
                values, weights, order, k
            ) == _weighted_kth_smallest(values, weights, k)
            assert _weighted_kth_smallest(values, weights, k) == float(
                np.partition(expanded, k - 1)[k - 1]
            )


def _reference_closest_neighbor(
    assembly: str,
    segments: tuple[str, ...],
    metadata_index: object,
    segment_matrices: dict,
    meta_by_asm: dict,
) -> str:
    """Reproduce the original O(assemblies^2) closest-neighbour scan.

    Parameters
    ----------
    assembly : str
        Query assembly.
    segments : tuple[str, ...]
        Candidate segments, in priority order.
    metadata_index : object
        Indexed metadata.
    segment_matrices : dict
        Tip-space patristic matrices keyed by segment.
    meta_by_asm : dict
        Per-assembly metadata annotations.

    Returns
    -------
    str
        The same summary string the vectorized search must produce.
    """
    if not segments or not segment_matrices:
        return ""

    seg_map = metadata_index.assembly_to_tips.get(assembly, {})
    for seg in segments:
        mat = segment_matrices.get(seg)
        tip = seg_map.get(seg)
        if mat is None or tip is None or tip not in mat.tip_to_index:
            continue

        tip_idx = mat.tip_to_index[tip]
        best_asm = None
        best_dist = float("inf")
        for other_asm in metadata_index.assemblies:
            if other_asm == assembly:
                continue
            other_tip = metadata_index.assembly_to_tips.get(other_asm, {}).get(seg)
            if other_tip is None or other_tip not in mat.tip_to_index:
                continue
            dist = float(mat.matrix[tip_idx, mat.tip_to_index[other_tip]])
            if dist < best_dist:
                best_dist = dist
                best_asm = other_asm

        if best_asm is None or not np.isfinite(best_dist):
            continue

        n_meta = meta_by_asm.get(best_asm, {})
        tags = [f"dist={best_dist:.4f}"]
        for key in ("genotype", "ha_subtype", "na_subtype", "host", "country"):
            value = n_meta.get(key, "")
            if value:
                tags.append(f"{key}={value}")
        return f"{seg}:{best_asm}({','.join(tags)})"
    return ""


def test_vectorized_closest_neighbor_matches_scan(tmp_path: Path) -> None:
    """The gathered neighbour search must equal the original per-assembly scan."""
    from reassortment_detector.reporting.tables import (
        _describe_closest_neighbor_group,
        _summarize_assembly_metadata,
        build_assembly_tip_indices,
    )

    meta_path, tree_paths = _shared_centroid_fixture(tmp_path)
    meta_idx = load_metadata(meta_path)
    phylogeny = PhylogenyConfig(
        active_profile="standard_95",
        profile=StringencyProfile(95.0, 95.0, 95.0),
    )
    segment_trees = load_all_segment_trees(tree_paths, meta_idx, phylogeny)
    matrices = {
        seg: compute_patristic_matrix(trees) for seg, trees in segment_trees.items()
    }
    meta_by_asm = _summarize_assembly_metadata(meta_idx)
    tip_indices = build_assembly_tip_indices(meta_idx, matrices)
    positions = {asm: pos for pos, asm in enumerate(meta_idx.assemblies)}

    for assembly in meta_idx.assemblies:
        for segments in (("HA",), ("PB2",), ("HA", "PB2"), ("PB2", "HA"), ()):
            assert _describe_closest_neighbor_group(
                assembly=assembly,
                segments=segments,
                metadata_index=meta_idx,
                segment_matrices=matrices,
                meta_by_asm=meta_by_asm,
                assembly_tip_indices=tip_indices,
                assembly_position=positions.get(assembly),
            ) == _reference_closest_neighbor(
                assembly=assembly,
                segments=segments,
                metadata_index=meta_idx,
                segment_matrices=matrices,
                meta_by_asm=meta_by_asm,
            )


def test_parallel_reporting_matches_serial(tmp_path: Path) -> None:
    """Parallel calls-table and subtree export must match serial output exactly."""
    import pandas as pd

    from reassortment_detector.core.classifier import classify_all_assemblies
    from reassortment_detector.reporting.subtrees import export_flagged_subtrees
    from reassortment_detector.reporting.tables import build_calls_dataframe

    meta_path, tree_paths = _shared_centroid_fixture(tmp_path)
    meta_idx = load_metadata(meta_path)
    phylogeny = PhylogenyConfig(
        active_profile="standard_95",
        profile=StringencyProfile(95.0, 95.0, 95.0),
    )
    # Serial and parallel must agree on flagged assemblies, so the fixture has
    # to flag some: admit every observation rather than depend on where the
    # production knn cut sits.
    config = ScreeningConfig(knn_k=3, knn_overlap_threshold=1.0, spearman_threshold=0.8)
    segment_trees = load_all_segment_trees(tree_paths, meta_idx, phylogeny)
    screening = run_dual_metric_screening(meta_idx, segment_trees, config)
    splits = confirm_bootstrap_splits(meta_idx, segment_trees, phylogeny, screening)
    calls, _ = classify_all_assemblies(meta_idx, screening, splits, phylogeny)

    serial = build_calls_dataframe(calls, meta_idx, screening, jobs=1)
    parallel = build_calls_dataframe(calls, meta_idx, screening, jobs=4)
    pd.testing.assert_frame_equal(serial, parallel)

    serial_trees, _ = export_flagged_subtrees(
        output_dir=tmp_path / "sub_serial",
        classifications=calls,
        metadata_index=meta_idx,
        segment_trees=segment_trees,
        screening_summary=screening,
        include_candidates=True,
        jobs=1,
    )
    parallel_trees, _ = export_flagged_subtrees(
        output_dir=tmp_path / "sub_parallel",
        classifications=calls,
        metadata_index=meta_idx,
        segment_trees=segment_trees,
        screening_summary=screening,
        include_candidates=True,
        jobs=4,
    )

    assert [(r.assembly, r.segment, r.segment_role, r.tip_count) for r in serial_trees] == [
        (r.assembly, r.segment, r.segment_role, r.tip_count) for r in parallel_trees
    ]
    assert serial_trees, "fixture should flag at least one assembly"
    for serial_rec, parallel_rec in zip(serial_trees, parallel_trees, strict=True):
        assert (
            serial_rec.newick_path.read_text() == parallel_rec.newick_path.read_text()
        )


def test_permutation_control_is_unchanged_by_worker_count() -> None:
    """Verify dispatching the control's pairs across workers changes nothing.

    The permutation control dispatches one task per segment pair. Pairs are
    independent and the permuted index is built once before the pool is forked,
    so several workers must reproduce the serial result exactly.
    """
    from reassortment_detector.core.controls import run_permutation_control
    from tests.test_controls import (  # noqa: PLC0415
        NWK_A,
        NWK_B,
        _config,
        _multi_metadata,
        _segment_trees,
    )

    trees = {
        "MP": _segment_trees("MP", [NWK_A] * 10 + [NWK_B] * 10),
        "NS": _segment_trees("NS", [NWK_B] * 20),
        "HA": _segment_trees("HA", [NWK_A] * 20),
    }
    metadata = _multi_metadata(segments=("MP", "NS", "HA"))

    serial = run_permutation_control(
        segment="MP",
        segment_trees=trees,
        metadata_index=metadata,
        phylogeny_config=_config(),
        seed=4,
        jobs=1,
    )
    parallel = run_permutation_control(
        segment="MP",
        segment_trees=trees,
        metadata_index=metadata,
        phylogeny_config=_config(),
        seed=4,
        jobs=2,
    )

    assert serial.pairs == parallel.pairs
    assert serial.diagnostics == parallel.diagnostics
    assert serial.screening_results == parallel.screening_results
    assert serial.conflicts == parallel.conflicts
    assert serial.fpr_table.equals(parallel.fpr_table)
