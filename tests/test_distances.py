"""Unit tests for patristic distance calculation and dual-metric screening."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from reassortment_detector.config import ScreeningConfig
from reassortment_detector.core.distances import (
    compute_knn_overlap,
    compute_patristic_matrix,
    compute_spearman_correlations,
    run_dual_metric_screening,
)
from reassortment_detector.io.metadata import load_metadata
from reassortment_detector.io.trees import load_segment_trees

HEADER = (
    "organism;cluster_number;centroid;accession;assembly;segment;genotype;"
    "ha_subtype;na_subtype;host;country;collection_date;length;identity_to_centroid\n"
)


def _build_fixture(
    tmp_path: Path,
    metadata_rows: list[str],
    trees_by_segment: dict[str, str],
) -> tuple[Path, dict[str, tuple[Path, Path]]]:
    """Write metadata and consensus/bootstrap Newick files to a temporary directory.

    Parameters
    ----------
    tmp_path : Path
        Pytest temporary directory.
    metadata_rows : list[str]
        Semicolon-delimited metadata rows.
    trees_by_segment : dict[str, str]
        Mapping from segment name to Newick string.

    Returns
    -------
    tuple[Path, dict[str, tuple[Path, Path]]]
        Metadata file path and mapping of segment to ``(contree, ufboot)`` paths.
    """
    meta_path = tmp_path / "metadata.csv"
    meta_path.write_text(HEADER + "\n".join(metadata_rows) + "\n", encoding="utf-8")

    tree_paths: dict[str, tuple[Path, Path]] = {}
    for seg, newick in trees_by_segment.items():
        c_path = tmp_path / f"{seg}.contree"
        u_path = tmp_path / f"{seg}.ufboot"
        c_path.write_text(newick.strip() + "\n", encoding="utf-8")
        u_path.write_text(newick.strip() + "\n", encoding="utf-8")
        tree_paths[seg] = (c_path, u_path)

    return meta_path, tree_paths


def test_compute_patristic_matrix_exact_distances(tmp_path: Path) -> None:
    """Verify unrooted patristic distances match exact Newick branch sums."""
    c_path = tmp_path / "PB2.contree"
    u_path = tmp_path / "PB2.ufboot"
    newick = "((T1:0.01,T2:0.02)99:0.03,(T3:0.04,T4:0.05)99:0.06);"
    c_path.write_text(newick + "\n", encoding="utf-8")
    u_path.write_text(newick + "\n", encoding="utf-8")

    seg_trees = load_segment_trees(
        segment="PB2",
        contree_path=c_path,
        ufboot_path=u_path,
        expected_centroids={"T1", "T2", "T3", "T4"},
    )
    mat = compute_patristic_matrix(seg_trees)

    i1, i2, i3 = mat.tip_to_index["T1"], mat.tip_to_index["T2"], mat.tip_to_index["T3"]
    assert mat.matrix[i1, i1] == 0.0
    assert mat.matrix[i1, i2] == pytest.approx(0.03)
    assert mat.matrix[i1, i3] == pytest.approx(0.01 + 0.03 + 0.06 + 0.04)


def test_concordant_segments_with_different_rates_pass_screening(tmp_path: Path) -> None:
    """Verify rate scaling across segments does not trigger false positives."""
    rows = [
        "IAV;1;C1;ACC1;ASM1;PB2;G1;H1;N1;Avian;PT;2025-01-01;2280;100.0",
        "IAV;1;C1;ACC2;ASM1;HA;G1;H1;N1;Avian;PT;2025-01-01;1700;100.0",
        "IAV;2;C2;ACC3;ASM2;PB2;G1;H1;N1;Avian;PT;2025-01-01;2280;100.0",
        "IAV;2;C2;ACC4;ASM2;HA;G1;H1;N1;Avian;PT;2025-01-01;1700;100.0",
        "IAV;3;C3;ACC5;ASM3;PB2;G1;H1;N1;Avian;PT;2025-01-01;2280;100.0",
        "IAV;3;C3;ACC6;ASM3;HA;G1;H1;N1;Avian;PT;2025-01-01;1700;100.0",
        "IAV;4;C4;ACC7;ASM4;PB2;G1;H1;N1;Avian;PT;2025-01-01;2280;100.0",
        "IAV;4;C4;ACC8;ASM4;HA;G1;H1;N1;Avian;PT;2025-01-01;1700;100.0",
    ]
    # HA evolves 10x faster than PB2, but topology and relative distances are identical
    trees = {
        "PB2": "((C1:0.001,C2:0.002)99:0.005,(C3:0.003,C4:0.004)99:0.006);",
        "HA": "((C1:0.010,C2:0.020)99:0.050,(C3:0.030,C4:0.040)99:0.060);",
    }
    meta_path, tree_paths = _build_fixture(tmp_path, rows, trees)
    meta_idx = load_metadata(meta_path)
    seg_trees = {
        seg: load_segment_trees(seg, c, u, set(meta_idx.tip_to_assemblies[seg].keys()))
        for seg, (c, u) in tree_paths.items()
    }

    summary = run_dual_metric_screening(
        metadata_index=meta_idx,
        segment_trees=seg_trees,
        screening_config=ScreeningConfig(knn_k=2, knn_overlap_threshold=0.5, spearman_threshold=0.8),
    )

    assert summary.candidate_assemblies == ()
    assert len(summary.pair_results) == 4
    for res in summary.pair_results:
        assert res.knn_overlap == pytest.approx(1.0)
        assert res.spearman_rho == pytest.approx(1.0)
        assert res.is_candidate is False


def _build_ladder_newick(tips: list[str], stem_length: float = 0.15) -> str:
    """Build a well-supported ladder Newick clade with distinct branch lengths.

    Parameters
    ----------
    tips : list[str]
        Ordered tip labels to place along the ladder clade.
    stem_length : float, optional
        Branch length connecting the clade to the rest of the tree.

    Returns
    -------
    str
        Newick clade representation without trailing semicolon.
    """
    subtree = f"{tips[0]}:0.0020"
    for idx, tip in enumerate(tips[1:], start=1):
        leaf_len = 0.0020 + idx * 0.0001
        branch_len = stem_length if idx == len(tips) - 1 else 0.0010
        subtree = f"({subtree},{tip}:{leaf_len:.4f})99:{branch_len:.4f}"
    return subtree


def test_reassortant_flagged_by_both_knn_and_spearman(tmp_path: Path) -> None:
    """Verify an assembly jumping between distant clades is flagged by both metrics."""
    clade_a = [f"A{i}" for i in range(1, 17)]
    clade_b = [f"B{i}" for i in range(1, 17)]
    assemblies = clade_a + ["REASSORT"] + clade_b

    rows: list[str] = []
    for idx, asm in enumerate(assemblies, start=1):
        rows.append(
            f"IAV;{idx};T_{asm};ACC_P_{idx};{asm};PB2;G1;H1;N1;Human;PT;2025-01-01;2280;100.0"
        )
        rows.append(
            f"IAV;{idx};T_{asm};ACC_H_{idx};{asm};HA;G1;H1;N1;Human;PT;2025-01-01;1700;100.0"
        )

    pb2_clade_a = _build_ladder_newick([f"T_{asm}" for asm in clade_a + ["REASSORT"]])
    pb2_clade_b = _build_ladder_newick([f"T_{asm}" for asm in clade_b])
    ha_clade_a = _build_ladder_newick([f"T_{asm}" for asm in clade_a])
    ha_clade_b = _build_ladder_newick([f"T_{asm}" for asm in clade_b + ["REASSORT"]])

    trees = {
        "PB2": f"({pb2_clade_a},{pb2_clade_b});",
        "HA": f"({ha_clade_a},{ha_clade_b});",
    }

    meta_path, tree_paths = _build_fixture(tmp_path, rows, trees)
    meta_idx = load_metadata(meta_path)
    seg_trees = {
        seg: load_segment_trees(seg, c, u, set(meta_idx.tip_to_assemblies[seg].keys()))
        for seg, (c, u) in tree_paths.items()
    }

    summary = run_dual_metric_screening(
        metadata_index=meta_idx,
        segment_trees=seg_trees,
        screening_config=ScreeningConfig(
            knn_k=4,
            knn_overlap_threshold=0.5,
            spearman_threshold=0.8,
        ),
    )

    by_asm = {res.assembly: res for res in summary.pair_results}
    reassort_res = by_asm["REASSORT"]

    assert reassort_res.knn_flagged is True
    assert reassort_res.spearman_flagged is True
    assert reassort_res.is_candidate is True
    assert reassort_res.knn_overlap == pytest.approx(0.0)
    assert reassort_res.spearman_rho < 0.0
    assert reassort_res.patristic_divergence > 0.25
    assert summary.candidate_assemblies == ("REASSORT",)

def test_shared_99_percent_centroids_tie_inclusive_knn(tmp_path: Path) -> None:
    """Verify assemblies sharing >99% centroids (d=0) receive symmetric tie-inclusive k-NN."""
    # ASM1, ASM2, ASM3 all map to C1 (d=0 between them); ASM4 -> C2; ASM5 -> C3
    rows = [
        "IAV;1;C1;ACC1;ASM1;PB2;G1;H1;N1;Human;PT;2025-01-01;2280;99.9",
        "IAV;1;C1;ACC2;ASM1;HA;G1;H1;N1;Human;PT;2025-01-01;1700;99.9",
        "IAV;1;C1;ACC3;ASM2;PB2;G1;H1;N1;Human;PT;2025-01-01;2280;99.8",
        "IAV;1;C1;ACC4;ASM2;HA;G1;H1;N1;Human;PT;2025-01-01;1700;99.8",
        "IAV;1;C1;ACC5;ASM3;PB2;G1;H1;N1;Human;PT;2025-01-01;2280;99.7",
        "IAV;1;C1;ACC6;ASM3;HA;G1;H1;N1;Human;PT;2025-01-01;1700;99.7",
        "IAV;2;C2;ACC7;ASM4;PB2;G1;H1;N1;Human;PT;2025-01-01;2280;100.0",
        "IAV;2;C2;ACC8;ASM4;HA;G1;H1;N1;Human;PT;2025-01-01;1700;100.0",
        "IAV;3;C3;ACC9;ASM5;PB2;G1;H1;N1;Human;PT;2025-01-01;2280;100.0",
        "IAV;3;C3;ACC10;ASM5;HA;G1;H1;N1;Human;PT;2025-01-01;1700;100.0",
    ]
    trees = {
        "PB2": "((C1:0.01,C2:0.02)99:0.05,C3:0.08);",
        "HA": "((C1:0.01,C2:0.02)99:0.05,C3:0.08);",
    }
    meta_path, tree_paths = _build_fixture(tmp_path, rows, trees)
    meta_idx = load_metadata(meta_path)
    seg_trees = {
        seg: load_segment_trees(seg, c, u, set(meta_idx.tip_to_assemblies[seg].keys()))
        for seg, (c, u) in tree_paths.items()
    }

    # Even with k=1, both d=0 cluster mates are included symmetrically -> Jaccard == 1.0
    summary = run_dual_metric_screening(
        metadata_index=meta_idx,
        segment_trees=seg_trees,
        screening_config=ScreeningConfig(knn_k=1, knn_overlap_threshold=0.5, spearman_threshold=0.8),
    )

    assert summary.candidate_assemblies == ()
    for res in summary.pair_results:
        assert res.knn_overlap == pytest.approx(1.0)
        assert res.spearman_rho == pytest.approx(1.0)


def test_local_knn_shift_flags_candidate_even_when_spearman_high() -> None:
    """Verify dual-metric OR rule flags local neighborhood shifts caught by k-NN alone."""
    # Construct two 6x6 distance matrices where index 0 swaps nearest neighbor (1 <-> 2)
    # while global distances to distant items (3, 4, 5) preserve high Spearman rho.
    dist_i = np.array(
        [
            [0.0, 0.01, 0.05, 0.20, 0.30, 0.40],
            [0.01, 0.0, 0.05, 0.20, 0.30, 0.40],
            [0.05, 0.05, 0.0, 0.20, 0.30, 0.40],
            [0.20, 0.20, 0.20, 0.0, 0.10, 0.20],
            [0.30, 0.30, 0.30, 0.10, 0.0, 0.10],
            [0.40, 0.40, 0.40, 0.20, 0.10, 0.0],
        ],
        dtype=np.float64,
    )
    dist_j = np.array(
        [
            [0.0, 0.05, 0.01, 0.20, 0.30, 0.40],
            [0.05, 0.0, 0.05, 0.20, 0.30, 0.40],
            [0.01, 0.05, 0.0, 0.20, 0.30, 0.40],
            [0.20, 0.20, 0.20, 0.0, 0.10, 0.20],
            [0.30, 0.30, 0.30, 0.10, 0.0, 0.10],
            [0.40, 0.40, 0.40, 0.20, 0.10, 0.0],
        ],
        dtype=np.float64,
    )

    overlaps, _ = compute_knn_overlap(dist_i, dist_j, k=1)
    rhos = compute_spearman_correlations(dist_i, dist_j)

    # For assembly 0: k=1 neighbor changes from {1} to {2} -> overlap = 0.0
    assert overlaps[0] == pytest.approx(0.0)
    # Global Spearman rho remains >= 0.80 (only ranks 1 and 2 swapped out of 5)
    assert rhos[0] == pytest.approx(0.90)

def _reassortant_fixture(tmp_path: Path) -> tuple[object, dict]:
    """Build the clade-jumping fixture used by the candidate-rule tests.

    Returns
    -------
    tuple
        The metadata index and the loaded segment trees, ready for screening.
    """
    clade_a = [f"A{i}" for i in range(1, 17)]
    clade_b = [f"B{i}" for i in range(1, 17)]
    assemblies = clade_a + ["REASSORT"] + clade_b

    rows: list[str] = []
    for idx, asm in enumerate(assemblies, start=1):
        rows.append(
            f"IAV;{idx};T_{asm};ACC_P_{idx};{asm};PB2;G1;H1;N1;Human;PT;2025-01-01;2280;100.0"
        )
        rows.append(
            f"IAV;{idx};T_{asm};ACC_H_{idx};{asm};HA;G1;H1;N1;Human;PT;2025-01-01;1700;100.0"
        )

    pb2_clade_a = _build_ladder_newick([f"T_{asm}" for asm in clade_a + ["REASSORT"]])
    pb2_clade_b = _build_ladder_newick([f"T_{asm}" for asm in clade_b])
    ha_clade_a = _build_ladder_newick([f"T_{asm}" for asm in clade_a])
    ha_clade_b = _build_ladder_newick([f"T_{asm}" for asm in clade_b + ["REASSORT"]])

    trees = {
        "PB2": f"({pb2_clade_a},{pb2_clade_b});",
        "HA": f"({ha_clade_a},{ha_clade_b});",
    }

    meta_path, tree_paths = _build_fixture(tmp_path, rows, trees)
    meta_idx = load_metadata(meta_path)
    seg_trees = {
        seg: load_segment_trees(seg, c, u, set(meta_idx.tip_to_assemblies[seg].keys()))
        for seg, (c, u) in tree_paths.items()
    }
    return meta_idx, seg_trees


def test_candidate_rule_knn_only_ignores_spearman_flag(tmp_path: Path) -> None:
    """Under knn_only, a spearman-flagged observation is not a candidate."""
    meta_idx, seg_trees = _reassortant_fixture(tmp_path)

    # knn_overlap_threshold 0.0 can never flag (the test is strict inequality);
    # spearman_threshold 1.0 flags every rho below perfect correlation.
    summary = run_dual_metric_screening(
        metadata_index=meta_idx,
        segment_trees=seg_trees,
        screening_config=ScreeningConfig(
            knn_k=4,
            knn_overlap_threshold=0.0,
            spearman_threshold=1.0,
            candidate_rule="knn_only",
        ),
    )

    by_asm = {res.assembly: res for res in summary.pair_results}
    assert by_asm["REASSORT"].spearman_flagged is True
    assert by_asm["REASSORT"].knn_flagged is False
    assert by_asm["REASSORT"].is_candidate is False
    assert summary.candidate_assemblies == ()
    for res in summary.pair_results:
        assert res.is_candidate == res.knn_flagged


def test_candidate_rule_knn_or_spearman_restores_disjunction(tmp_path: Path) -> None:
    """The legacy rule still admits on the spearman flag alone."""
    meta_idx, seg_trees = _reassortant_fixture(tmp_path)

    summary = run_dual_metric_screening(
        metadata_index=meta_idx,
        segment_trees=seg_trees,
        screening_config=ScreeningConfig(
            knn_k=4,
            knn_overlap_threshold=0.0,
            spearman_threshold=1.0,
            candidate_rule="knn_or_spearman",
        ),
    )

    by_asm = {res.assembly: res for res in summary.pair_results}
    assert by_asm["REASSORT"].knn_flagged is False
    assert by_asm["REASSORT"].is_candidate is True
    assert "REASSORT" in summary.candidate_assemblies
    for res in summary.pair_results:
        assert res.is_candidate == (res.knn_flagged or res.spearman_flagged)
