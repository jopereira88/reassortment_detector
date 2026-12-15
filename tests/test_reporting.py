"""Unit tests for TSV report generation and pruned subtree exports."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import treeswift

from reassortment_detector.config import PhylogenyConfig, ScreeningConfig, StringencyProfile
from reassortment_detector.core.classifier import (
    STATUS_REASSORTANT,
    classify_all_assemblies,
)
from reassortment_detector.core.distances import run_dual_metric_screening
from reassortment_detector.core.splits import confirm_bootstrap_splits
from reassortment_detector.io.metadata import load_metadata
from reassortment_detector.io.trees import load_segment_trees
from reassortment_detector.reporting.subtrees import export_flagged_subtrees
from reassortment_detector.reporting.tables import export_reassortment_reports

HEADER = (
    "organism;cluster_number;centroid;accession;assembly;segment;genotype;"
    "ha_subtype;na_subtype;host;country;collection_date;length;identity_to_centroid\n"
)


def _build_ladder(tips: list[str], stem: float = 0.15) -> str:
    """Build a well-supported Newick ladder clade."""
    sub = f"{tips[0]}:0.0020"
    for idx, tip in enumerate(tips[1:], start=1):
        leaf_len = 0.0020 + idx * 0.0001
        branch_len = stem if idx == len(tips) - 1 else 0.0010
        sub = f"({sub},{tip}:{leaf_len:.4f})99:{branch_len:.4f}"
    return sub


def test_export_reports_and_pruned_subtrees(tmp_path: Path) -> None:
    """Verify TSV outputs and pruned Newick subtrees for a 3-segment reassortant."""
    clade_a = [f"A{i}" for i in range(1, 9)]
    clade_b = [f"B{i}" for i in range(1, 9)]
    assemblies = clade_a + ["REASSORT"] + clade_b

    rows: list[str] = []
    for idx, asm in enumerate(assemblies, start=1):
        geno = "G1" if asm in clade_a or asm == "REASSORT" else "G2"
        host = "Avian" if asm in clade_a else "Swine"
        for seg in ("PB2", "PB1", "HA"):
            rows.append(
                f"IAV;{idx};T_{asm};ACC_{seg}_{idx};{asm};{seg};{geno};H1;N1;{host};PT;2025-05-01;1700;99.6"
            )

    meta_path = tmp_path / "metadata.csv"
    meta_path.write_text(HEADER + "\n".join(rows) + "\n", encoding="utf-8")


    # PB2 and PB1 nest REASSORT inside Clade A; HA nests REASSORT inside Clade B
    backbone_nwk = (
        f"({_build_ladder([f'T_{a}' for a in clade_a[:4] + ['REASSORT'] + clade_a[4:]])},"
        f"{_build_ladder([f'T_{b}' for b in clade_b])});"
    )
    ha_nwk = (
        f"({_build_ladder([f'T_{a}' for a in clade_a])},"
        f"{_build_ladder([f'T_{b}' for b in clade_b[:4] + ['REASSORT'] + clade_b[4:]])});"
    )

    seg_trees = {}
    meta_idx = load_metadata(meta_path)
    for seg, nwk in (("PB2", backbone_nwk), ("PB1", backbone_nwk), ("HA", ha_nwk)):
        c_path = tmp_path / f"{seg}.contree"
        u_path = tmp_path / f"{seg}.ufboot"
        c_path.write_text(nwk + "\n", encoding="utf-8")
        u_path.write_text("\n".join([nwk] * 10) + "\n", encoding="utf-8")
        seg_trees[seg] = load_segment_trees(
            seg, c_path, u_path, set(meta_idx.tip_to_assemblies[seg].keys())
        )

    phylo_cfg = PhylogenyConfig(
        active_profile="standard_95",
        profile=StringencyProfile(95.0, 95.0, 95.0),
        min_patristic_divergence=0.015,
        candidate_min_ufboot=70.0,
    )
    screening = run_dual_metric_screening(
        meta_idx,
        seg_trees,
        ScreeningConfig(knn_k=3, knn_overlap_threshold=0.5, spearman_threshold=0.8),
    )
    splits = confirm_bootstrap_splits(meta_idx, seg_trees, phylo_cfg, screening)
    calls, _ = classify_all_assemblies(meta_idx, screening, splits, phylo_cfg)

    out_dir = tmp_path / "results"
    calls_file, pair_file = export_reassortment_reports(
        out_dir, calls, meta_idx, screening, splits
    )

    assert calls_file.is_file()
    assert pair_file.is_file()

    calls_df = pd.read_csv(calls_file, sep="\t")
    reassort_row = calls_df.loc[calls_df["assembly_id"] == "REASSORT"].iloc[0]
    assert reassort_row["status"] == STATUS_REASSORTANT
    assert reassort_row["discordant_segments"] == "HA"
    assert reassort_row["backbone_segments"] == "PB1,PB2"
    assert reassort_row["mapping_resolution_flag"] == "clustered_gt99"
    assert "G1" in str(reassort_row["closest_clade_backbone"])
    assert "G2" in str(reassort_row["closest_clade_discordant"])

    # Export pruned subtrees with context_k=3
    exported, manifest_file = export_flagged_subtrees(
        output_dir=out_dir / "subtrees",
        classifications=calls,
        metadata_index=meta_idx,
        segment_trees=seg_trees,
        screening_summary=screening,
        context_k=3,
    )

    assert manifest_file.is_file()
    # Expect 2 exported trees for REASSORT: discordant HA + representative backbone PB1
    assert len(exported) == 2
    roles = {rec.segment: rec.segment_role for rec in exported}
    assert roles == {"HA": "discordant", "PB1": "backbone"}

    for rec in exported:
        assert rec.newick_path.is_file()
        parsed = treeswift.read_tree_newick(str(rec.newick_path))
        leaf_set = {str(leaf.label) for leaf in parsed.traverse_leaves()}
        assert "T_REASSORT" in leaf_set
        assert len(leaf_set) == rec.tip_count
        assert len(leaf_set) < len(assemblies)

    # Confirm original consensus trees were not mutated by pruning
    assert len(list(seg_trees["HA"].contree.traverse_leaves())) == len(assemblies)