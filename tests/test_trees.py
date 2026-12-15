"""Unit tests for IQ-TREE 3 tree loading, tip reconciliation, and collapsing."""

from __future__ import annotations

from pathlib import Path

import pytest

from reassortment_detector.io.trees import load_segment_trees


def test_load_segment_trees_reconciles_sanitized_tips(tmp_path: Path) -> None:
    """Verify IQ-TREE sanitized tip names map back to original metadata centroids."""
    contree_file = tmp_path / "HA.contree"
    ufboot_file = tmp_path / "HA.ufboot"

    # IQ-TREE replaces spaces and ':' with '_'
    contree_file.write_text(
        "((A_H1N1_2025:0.01,B_virus_1:0.02)98:0.03,C_ref:0.04);\n",
        encoding="utf-8",
    )
    ufboot_file.write_text(
        "((A_H1N1_2025:0.01,B_virus_1:0.02):0.03,C_ref:0.04);\n"
        "((A_H1N1_2025:0.02,B_virus_1:0.01):0.03,C_ref:0.04);\n",
        encoding="utf-8",
    )

    expected_centroids = {"A/H1N1:2025", "B virus:1", "C_ref", "D_missing"}
    # Note: '/' is not sanitized by default unless space/colon, so test space & colon
    expected_centroids = {"A:H1N1:2025", "B virus:1", "C_ref", "D_missing"}

    seg_trees = load_segment_trees(
        segment="HA",
        contree_path=contree_file,
        ufboot_path=ufboot_file,
        expected_centroids=expected_centroids,
        collapse_threshold=95.0,
        keep_bootstrap_trees=True,
    )

    assert seg_trees.tip_labels == ("A:H1N1:2025", "B virus:1", "C_ref")
    assert seg_trees.unmatched_metadata_tips == ("D_missing",)
    assert len(seg_trees.ufboot_trees) == 2
    assert seg_trees.forest.n_replicates == 2
    assert seg_trees.forest.tip_labels == seg_trees.tip_labels

    # Verify bootstrap trees also received reconciled tip names
    b0_tips = sorted(str(leaf.label) for leaf in seg_trees.ufboot_trees[0].traverse_leaves())
    assert b0_tips == ["A:H1N1:2025", "B virus:1", "C_ref"]


def test_collapse_low_support_branches_preserves_distances(tmp_path: Path) -> None:
    """Verify branches below threshold collapse into polytomies without losing length."""
    contree_file = tmp_path / "PB2.contree"
    ufboot_file = tmp_path / "PB2.ufboot"

    # Internal node between T1 and T2 has UFBoot support 85 (below 95 threshold)
    contree_file.write_text(
        "((T1:0.01,T2:0.02)85:0.05,(T3:0.03,T4:0.04)99:0.06);\n",
        encoding="utf-8",
    )
    ufboot_file.write_text(
        "((T1:0.01,T2:0.02):0.05,(T3:0.03,T4:0.04):0.06);\n",
        encoding="utf-8",
    )

    seg_trees = load_segment_trees(
        segment="PB2",
        contree_path=contree_file,
        ufboot_path=ufboot_file,
        expected_centroids={"T1", "T2", "T3", "T4"},
        collapse_threshold=95.0,
    )

    # Root should now have 3 children (T1, T2, and the 99%-supported clade)
    assert len(seg_trees.contree.root.children) == 3

    # Patristic distance between T1 and T2 must remain (0.01+0.05) + (0.02+0.05) = 0.13
    dist_matrix = seg_trees.contree.distance_matrix(leaf_labels=True)
    assert dist_matrix["T1"]["T2"] == pytest.approx(0.13)


def test_collapse_supports_alrt_ufboot_combined_labels(tmp_path: Path) -> None:
    """Verify SH-aLRT/UFBoot labels (e.g., '70.0/96') parse the UFBoot value."""
    contree_file = tmp_path / "NA.contree"
    ufboot_file = tmp_path / "NA.ufboot"

    # UFBoot is 96 (>= 95), even though SH-aLRT is 70.0 -> should NOT collapse at 95
    contree_file.write_text(
        "((T1:0.01,T2:0.02)70.0/96:0.05,T3:0.04);\n",
        encoding="utf-8",
    )
    ufboot_file.write_text(
        "((T1:0.01,T2:0.02):0.05,T3:0.04);\n",
        encoding="utf-8",
    )

    seg_trees_95 = load_segment_trees(
        segment="NA",
        contree_path=contree_file,
        ufboot_path=ufboot_file,
        expected_centroids={"T1", "T2", "T3"},
        collapse_threshold=95.0,
    )
    assert len(seg_trees_95.contree.root.children) == 2

    # At strict 99% threshold, 96 < 99 -> should collapse into polytomy
    seg_trees_99 = load_segment_trees(
        segment="NA",
        contree_path=contree_file,
        ufboot_path=ufboot_file,
        expected_centroids={"T1", "T2", "T3"},
        collapse_threshold=99.0,
    )
    assert len(seg_trees_99.contree.root.children) == 3


def test_inconsistent_bootstrap_tips_raises_value_error(tmp_path: Path) -> None:
    """Verify mismatched tip sets between .contree and .ufboot raise ValueError."""
    contree_file = tmp_path / "MP.contree"
    ufboot_file = tmp_path / "MP.ufboot"

    contree_file.write_text("((T1:0.01,T2:0.02)99:0.03,T3:0.04);\n", encoding="utf-8")
    ufboot_file.write_text("((T1:0.01,T_OTHER:0.02):0.03,T3:0.04);\n", encoding="utf-8")

    with pytest.raises(ValueError, match="unexpected tip"):
        load_segment_trees(
            segment="MP",
            contree_path=contree_file,
            ufboot_path=ufboot_file,
            expected_centroids={"T1", "T2", "T3"},
        )