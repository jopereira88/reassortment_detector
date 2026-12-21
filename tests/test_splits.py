"""Unit tests for .ufboot split extraction and topological incongruence detection."""

from __future__ import annotations

from pathlib import Path

import pytest

from reassortment_detector.config import PhylogenyConfig, StringencyProfile
from reassortment_detector.core.splits import (
    confirm_bootstrap_splits,
    extract_forest_split_frequencies,
    extract_induced_split_frequencies,
    find_incompatible_split_quadrants,
)
from reassortment_detector.io.metadata import load_metadata
from reassortment_detector.io.trees import load_segment_trees

HEADER = (
    "organism;cluster_number;centroid;accession;assembly;segment;genotype;"
    "ha_subtype;na_subtype;host;country;collection_date;length;identity_to_centroid\n"
)


def _write_two_segment_fixture(
    tmp_path: Path,
    metadata_rows: list[str],
    pb2_ufboot: list[str],
    ha_ufboot: list[str],
) -> tuple[Path, dict[str, tuple[Path, Path]]]:
    """Write metadata and multi-replicate .ufboot files for PB2 and HA.

    Parameters
    ----------
    tmp_path : Path
        Pytest temporary directory.
    metadata_rows : list[str]
        Semicolon-delimited metadata rows.
    pb2_ufboot : list[str]
        List of Newick strings representing PB2 bootstrap replicates.
    ha_ufboot : list[str]
        List of Newick strings representing HA bootstrap replicates.

    Returns
    -------
    tuple[Path, dict[str, tuple[Path, Path]]]
        Metadata path and mapping of segment to ``(contree, ufboot)`` paths.
    """
    meta_path = tmp_path / "metadata.csv"
    meta_path.write_text(HEADER + "\n".join(metadata_rows) + "\n", encoding="utf-8")

    tree_paths: dict[str, tuple[Path, Path]] = {}
    for seg, replicates in (("PB2", pb2_ufboot), ("HA", ha_ufboot)):
        c_path = tmp_path / f"{seg}.contree"
        u_path = tmp_path / f"{seg}.ufboot"
        c_path.write_text(replicates[0].strip() + "\n", encoding="utf-8")
        u_path.write_text("\n".join(r.strip() for r in replicates) + "\n", encoding="utf-8")
        tree_paths[seg] = (c_path, u_path)

    return meta_path, tree_paths


def test_four_gamete_incompatible_splits_identifies_jumping_taxon() -> None:
    """Verify four-gamete test isolates the single taxon jumping between clades."""
    # 7 taxa: bit 0=A1, 1=A2, 2=REASSORT, 3=B1, 4=B2, 5=C1, 6=C2
    full_mask = (1 << 7) - 1
    # Split X: {A1, A2, REASSORT} vs {B1, B2, C1, C2}
    split_x = (1 << 0) | (1 << 1) | (1 << 2)
    # Split Y: {B1, B2, REASSORT} vs {A1, A2, C1, C2}
    split_y = (1 << 3) | (1 << 4) | (1 << 2)

    min_quads = find_incompatible_split_quadrants(split_x, split_y, full_mask)
    assert min_quads == [1 << 2]


def test_four_gamete_compatible_splits_returns_empty() -> None:
    """Verify nested/compatible splits return no conflict quadrants."""
    full_mask = (1 << 6) - 1
    # Split X: {0, 1} vs {2, 3, 4, 5}
    split_x = (1 << 0) | (1 << 1)
    # Split Y: {0, 1, 2} vs {3, 4, 5} (nested refinement -> compatible)
    split_y = (1 << 0) | (1 << 1) | (1 << 2)

    assert find_incompatible_split_quadrants(split_x, split_y, full_mask) == []


def test_tiered_ufboot_thresholds_99_95_90(tmp_path: Path) -> None:
    """Verify adjustable profiles (99%, 95%, 90%) classify a 96%-supported conflict."""
    # 7 assemblies: A1, A2, REASSORT, B1, B2, C1, C2
    assemblies = ["A1", "A2", "REASSORT", "B1", "B2", "C1", "C2"]
    rows: list[str] = []
    for idx, asm in enumerate(assemblies, start=1):
        rows.append(
            f"IAV;{idx};T_{asm};ACC_P_{idx};{asm};PB2;G1;H1;N1;Human;PT;2025-01-01;2280;100.0"
        )
        rows.append(
            f"IAV;{idx};T_{asm};ACC_H_{idx};{asm};HA;G1;H1;N1;Human;PT;2025-01-01;1700;100.0"
        )

    # PB2: 96/100 trees group REASSORT with Clade A; 4/100 group REASSORT with Clade B
    pb2_clade_a = "(((T_A1:0.01,T_A2:0.01):0.01,T_REASSORT:0.01):0.1,((T_B1:0.01,T_B2:0.01):0.1,(T_C1:0.01,T_C2:0.01):0.1):0.05);"
    pb2_noise = "((T_A1:0.01,T_A2:0.01):0.1,(((T_B1:0.01,T_B2:0.01):0.01,T_REASSORT:0.01):0.1,(T_C1:0.01,T_C2:0.01):0.1):0.05);"
    pb2_reps = [pb2_clade_a] * 96 + [pb2_noise] * 4

    # HA: 98/100 trees group REASSORT with Clade B; 2/100 group REASSORT with Clade A
    ha_clade_b = "((T_A1:0.01,T_A2:0.01):0.1,(((T_B1:0.01,T_B2:0.01):0.01,T_REASSORT:0.01):0.1,(T_C1:0.01,T_C2:0.01):0.1):0.05);"
    ha_noise = "(((T_A1:0.01,T_A2:0.01):0.01,T_REASSORT:0.01):0.1,((T_B1:0.01,T_B2:0.01):0.1,(T_C1:0.01,T_C2:0.01):0.1):0.05);"
    ha_reps = [ha_clade_b] * 98 + [ha_noise] * 2

    meta_path, tree_paths = _write_two_segment_fixture(tmp_path, rows, pb2_reps, ha_reps)
    meta_idx = load_metadata(meta_path)
    seg_trees = {
        seg: load_segment_trees(seg, c, u, set(meta_idx.tip_to_assemblies[seg].keys()))
        for seg, (c, u) in tree_paths.items()
    }

    # Bottleneck support is min(96.0, 98.0) = 96.0%
    # 1. Under strict_99: 96.0% is candidate (>=70%), NOT confirmed (<99%)
    cfg_99 = PhylogenyConfig(
        active_profile="strict_99",
        profile=StringencyProfile(99.0, 99.0, 99.0),
        candidate_min_ufboot=70.0,
    )
    res_99 = confirm_bootstrap_splits(meta_idx, seg_trees, cfg_99)
    assert res_99.confirmed_pairs == []
    assert len(res_99.candidate_pairs) == 1
    assert res_99.candidate_pairs[0].assembly == "REASSORT"
    assert res_99.candidate_pairs[0].ufboot_support == pytest.approx(96.0)

    # 2. Under standard_95: 96.0% IS confirmed (>=95%)
    cfg_95 = PhylogenyConfig(
        active_profile="standard_95",
        profile=StringencyProfile(95.0, 95.0, 95.0),
        candidate_min_ufboot=70.0,
    )
    res_95 = confirm_bootstrap_splits(meta_idx, seg_trees, cfg_95)
    assert len(res_95.confirmed_pairs) == 1
    assert res_95.confirmed_pairs[0].assembly == "REASSORT"
    assert res_95.confirmed_pairs[0].conflict_set_size == 1
    # REASSORT alone resolves the incompatibility, and the two half-splits
    # containing it are {A1,A2,REASSORT} in PB2 and {B1,B2,REASSORT} in HA,
    # three assemblies each. The breadth share is therefore 1/3: one genome
    # out of the clade it was carved from, not one out of the whole tree.
    assert res_95.confirmed_pairs[0].conflict_split_size == 3

    # 3. Under permissive_90: 96.0% IS confirmed (>=90%)
    cfg_90 = PhylogenyConfig(
        active_profile="permissive_90",
        profile=StringencyProfile(90.0, 90.0, 90.0),
        candidate_min_ufboot=70.0,
    )
    res_90 = confirm_bootstrap_splits(meta_idx, seg_trees, cfg_90)
    assert len(res_90.confirmed_pairs) == 1
    assert res_90.confirmed_pairs[0].assembly == "REASSORT"


def test_shared_99_percent_centroid_pinpoints_only_jumping_assembly(tmp_path: Path) -> None:
    """Verify two assemblies sharing a >99% centroid in PB2 only flag the one jumping in HA."""
    # ASM_STAY and ASM_JUMP share centroid C_SHARED in PB2 (inside Clade A),
    # but in HA ASM_STAY remains in Clade A while ASM_JUMP moves to Clade B.
    rows = [
        "IAV;1;T_A1;ACC1;A1;PB2;G1;H1;N1;Human;PT;2025-01-01;2280;100.0",
        "IAV;1;T_A1;ACC2;A1;HA;G1;H1;N1;Human;PT;2025-01-01;1700;100.0",
        "IAV;2;T_A2;ACC3;A2;PB2;G1;H1;N1;Human;PT;2025-01-01;2280;100.0",
        "IAV;2;T_A2;ACC4;A2;HA;G1;H1;N1;Human;PT;2025-01-01;1700;100.0",
        "IAV;3;C_SHARED;ACC5;ASM_STAY;PB2;G1;H1;N1;Human;PT;2025-01-01;2280;99.8",
        "IAV;4;T_STAY_HA;ACC6;ASM_STAY;HA;G1;H1;N1;Human;PT;2025-01-01;1700;100.0",
        "IAV;3;C_SHARED;ACC7;ASM_JUMP;PB2;G1;H1;N1;Human;PT;2025-01-01;2280;99.7",
        "IAV;5;T_JUMP_HA;ACC8;ASM_JUMP;HA;G1;H1;N1;Human;PT;2025-01-01;1700;100.0",
        "IAV;6;T_B1;ACC9;B1;PB2;G1;H1;N1;Human;PT;2025-01-01;2280;100.0",
        "IAV;6;T_B1;ACC10;B1;HA;G1;H1;N1;Human;PT;2025-01-01;1700;100.0",
        "IAV;7;T_B2;ACC11;B2;PB2;G1;H1;N1;Human;PT;2025-01-01;2280;100.0",
        "IAV;7;T_B2;ACC12;B2;HA;G1;H1;N1;Human;PT;2025-01-01;1700;100.0",
        "IAV;8;T_C1;ACC13;C1;PB2;G1;H1;N1;Human;PT;2025-01-01;2280;100.0",
        "IAV;8;T_C1;ACC14;C1;HA;G1;H1;N1;Human;PT;2025-01-01;1700;100.0",
        "IAV;9;T_C2;ACC15;C2;PB2;G1;H1;N1;Human;PT;2025-01-01;2280;100.0",
        "IAV;9;T_C2;ACC16;C2;HA;G1;H1;N1;Human;PT;2025-01-01;1700;100.0",
    ]

    pb2_tree = "(((T_A1:0.01,T_A2:0.01):0.01,C_SHARED:0.01):0.1,((T_B1:0.01,T_B2:0.01):0.1,(T_C1:0.01,T_C2:0.01):0.1):0.05);"
    ha_tree = "(((T_A1:0.01,T_A2:0.01):0.01,T_STAY_HA:0.01):0.1,(((T_B1:0.01,T_B2:0.01):0.01,T_JUMP_HA:0.01):0.1,(T_C1:0.01,T_C2:0.01):0.1):0.05);"

    meta_path, tree_paths = _write_two_segment_fixture(
        tmp_path, rows, [pb2_tree] * 10, [ha_tree] * 10
    )
    meta_idx = load_metadata(meta_path)
    seg_trees = {
        seg: load_segment_trees(seg, c, u, set(meta_idx.tip_to_assemblies[seg].keys()))
        for seg, (c, u) in tree_paths.items()
    }

    cfg = PhylogenyConfig(
        active_profile="standard_95",
        profile=StringencyProfile(95.0, 95.0, 95.0),
        candidate_min_ufboot=70.0,
    )
    summary = confirm_bootstrap_splits(meta_idx, seg_trees, cfg)

    assert len(summary.confirmed_pairs) == 1
    assert summary.confirmed_pairs[0].assembly == "ASM_JUMP"
    assert summary.confirmed_pairs[0].ufboot_support == pytest.approx(100.0)


def test_unmapped_extra_tips_in_tree_do_not_distort_split_induction(tmp_path: Path) -> None:
    """Verify extra background tips absent from shared assemblies are masked cleanly."""
    c_path = tmp_path / "PB2.contree"
    u_path = tmp_path / "PB2.ufboot"
    # T_EXTRA1 and T_EXTRA2 are in the tree but have bitmask 0
    newick = "(((T1:0.01,T_EXTRA1:0.01):0.01,T2:0.01):0.1,((T3:0.01,T_EXTRA2:0.01):0.01,T4:0.01):0.1);"
    c_path.write_text(newick + "\n", encoding="utf-8")
    u_path.write_text(newick + "\n", encoding="utf-8")

    seg_trees = load_segment_trees(
        segment="PB2",
        contree_path=c_path,
        ufboot_path=u_path,
        expected_centroids={"T1", "T2", "T3", "T4"},
        keep_bootstrap_trees=True,
    )
    tip_masks = {"T1": 1 << 0, "T2": 1 << 1, "T3": 1 << 2, "T4": 1 << 3}
    freqs = extract_induced_split_frequencies(
        trees=seg_trees.ufboot_trees,
        tip_bitmasks=tip_masks,
        n_shared_assemblies=4,
    )

    # Canonical split {0, 1} vs {2, 3} -> bitmask 0b0011 = 3 at 100%
    assert freqs == {3: pytest.approx(100.0)}

    # The encoded forest must induce exactly the same split frequencies.
    tip_order = seg_trees.tip_labels
    forest_freqs = extract_forest_split_frequencies(
        forest=seg_trees.forest,
        tip_masks=[tip_masks.get(label, 0) for label in tip_order],
        tip_weights=[1 if label in tip_masks else 0 for label in tip_order],
        n_units=4,
        total_weight=4,
    )
    assert forest_freqs == freqs