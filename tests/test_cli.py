"""End-to-end integration tests for the reassortment-detector CLI."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from reassortment_detector.cli import main, resolve_tree_paths
from reassortment_detector.core.classifier import (
    STATUS_CANDIDATE,
    STATUS_NON_REASSORTANT,
    STATUS_REASSORTANT,
)

HEADER = (
    "organism;cluster_number;centroid;accession;assembly;segment;genotype;"
    "ha_subtype;na_subtype;host;country;collection_date;length;identity_to_centroid\n"
)


def _build_ladder(tips: list[str], stem: float = 0.15) -> str:
    """Build a well-supported Newick ladder clade with distinct branch lengths.

    Parameters
    ----------
    tips : list[str]
        Ordered tip labels to place along the ladder clade.
    stem : float, optional
        Branch length connecting the clade to the rest of the tree.

    Returns
    -------
    str
        Newick clade representation without trailing semicolon.
    """
    sub = f"{tips[0]}:0.0020"
    for idx, tip in enumerate(tips[1:], start=1):
        leaf_len = 0.0020 + idx * 0.0001
        branch_len = stem if idx == len(tips) - 1 else 0.0010
        sub = f"({sub},{tip}:{leaf_len:.4f})99:{branch_len:.4f}"
    return sub


def _create_end_to_end_dataset(
    tmp_path: Path,
    ha_support_count: int = 100,
    total_replicates: int = 100,
) -> tuple[Path, Path, Path]:
    """Generate a synthetic 3-segment dataset (PB2, PB1, HA) with one reassortant.

    Parameters
    ----------
    tmp_path : Path
        Pytest temporary directory.
    ha_support_count : int, optional
        Number of HA bootstrap replicates placing ``REASSORT`` in Clade B.
    total_replicates : int, optional
        Total number of bootstrap replicates per segment.

    Returns
    -------
    tuple[Path, Path, Path]
        Paths to ``(metadata_path, trees_dir, config_path)``.
    """
    clade_a = [f"A{i}" for i in range(1, 9)]
    clade_b = [f"B{i}" for i in range(1, 9)]
    assemblies = clade_a + ["REASSORT"] + clade_b

    rows: list[str] = []
    for idx, asm in enumerate(assemblies, start=1):
        geno = "G1" if asm in clade_a or asm == "REASSORT" else "G2"
        host = "Avian" if asm in clade_a else "Swine"
        for seg in ("PB2", "PB1", "HA"):
            rows.append(
                f"IAV;{idx};T_{asm};ACC_{seg}_{idx};{asm};{seg};{geno};H1;N1;{host};PT;2025-05-01;1700;99.7"
            )

    meta_path = tmp_path / "metadata.csv"
    meta_path.write_text(HEADER + "\n".join(rows) + "\n", encoding="utf-8")

    # Nest REASSORT inside Clade A for backbone (PB2, PB1) and inside Clade B for HA
    backbone_nwk = (
        f"({_build_ladder([f'T_{a}' for a in clade_a[:4] + ['REASSORT'] + clade_a[4:]])},"
        f"{_build_ladder([f'T_{b}' for b in clade_b])});"
    )
    ha_jump_nwk = (
        f"({_build_ladder([f'T_{a}' for a in clade_a])},"
        f"{_build_ladder([f'T_{b}' for b in clade_b[:4] + ['REASSORT'] + clade_b[4:]])});"
    )

    trees_dir = tmp_path / "trees"
    trees_dir.mkdir(parents=True, exist_ok=True)

    for seg in ("PB2", "PB1"):
        (trees_dir / f"{seg}.contree").write_text(backbone_nwk + "\n", encoding="utf-8")
        (trees_dir / f"{seg}.ufboot").write_text(
            "\n".join([backbone_nwk] * total_replicates) + "\n", encoding="utf-8"
        )

    ha_reps = [ha_jump_nwk] * ha_support_count + [backbone_nwk] * (
        total_replicates - ha_support_count
    )
    (trees_dir / "HA.contree").write_text(ha_jump_nwk + "\n", encoding="utf-8")
    (trees_dir / "HA.ufboot").write_text("\n".join(ha_reps) + "\n", encoding="utf-8")

    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        """metadata:
  delimiter: ";"
  min_segments_per_assembly: 2
  min_sequence_length: 0
screening:
  knn_k: 3
  knn_overlap_threshold: 0.50
  spearman_threshold: 0.80
phylogeny:
  active_profile: "standard_95"
  profiles:
    strict_99:
      contree_collapse_threshold: 99.0
      ufboot_split_threshold: 99.0
      reassortant_min_ufboot: 99.0
    standard_95:
      contree_collapse_threshold: 95.0
      ufboot_split_threshold: 95.0
      reassortant_min_ufboot: 95.0
    permissive_90:
      contree_collapse_threshold: 90.0
      ufboot_split_threshold: 90.0
      reassortant_min_ufboot: 90.0
  min_patristic_divergence: 0.015
  candidate_min_ufboot: 70.0
""",
        encoding="utf-8",
    )

    return meta_path, trees_dir, config_path


def test_cli_end_to_end_trees_dir_standard_95(tmp_path: Path) -> None:
    """Verify full CLI execution with --trees-dir produces expected calls and subtrees."""
    meta_path, trees_dir, config_path = _create_end_to_end_dataset(
        tmp_path, ha_support_count=96, total_replicates=100
    )
    out_dir = tmp_path / "results_95"

    exit_code = main(
        [
            "--metadata",
            str(meta_path),
            "--trees-dir",
            str(trees_dir),
            "--config",
            str(config_path),
            "--profile",
            "standard_95",
            "--output-dir",
            str(out_dir),
            "--context-k",
            "3",
        ]
    )

    assert exit_code == 0

    calls_file = out_dir / "reassortment_calls.tsv"
    pairwise_file = out_dir / "pairwise_metrics.tsv"
    manifest_file = out_dir / "subtrees" / "subtree_manifest.tsv"

    assert calls_file.is_file()
    assert pairwise_file.is_file()
    assert manifest_file.is_file()

    calls_df = pd.read_csv(calls_file, sep="\t")
    reassort_row = calls_df.loc[calls_df["assembly_id"] == "REASSORT"].iloc[0]
    assert reassort_row["status"] == STATUS_REASSORTANT
    assert reassort_row["discordant_segments"] == "HA"
    assert reassort_row["backbone_segments"] == "PB1,PB2"
    assert reassort_row["profile_used"] == "standard_95"

    # All non-reassortant assemblies should be concordant
    others = calls_df.loc[calls_df["assembly_id"] != "REASSORT"]
    assert (others["status"] == STATUS_NON_REASSORTANT).all()

    manifest_df = pd.read_csv(manifest_file, sep="\t")
    assert len(manifest_df) == 2
    assert set(manifest_df["assembly_id"]) == {"REASSORT"}


def test_cli_profile_override_strict_99_and_include_candidates(tmp_path: Path) -> None:
    """Verify 96%-supported conflict becomes Candidate under strict_99 profile."""
    meta_path, trees_dir, config_path = _create_end_to_end_dataset(
        tmp_path, ha_support_count=96, total_replicates=100
    )
    out_dir = tmp_path / "results_99"

    exit_code = main(
        [
            "--metadata",
            str(meta_path),
            "--trees-dir",
            str(trees_dir),
            "--config",
            str(config_path),
            "--profile",
            "strict_99",
            "--include-candidates",
            "--output-dir",
            str(out_dir),
            "--context-k",
            "3",
        ]
    )

    assert exit_code == 0

    calls_df = pd.read_csv(out_dir / "reassortment_calls.tsv", sep="\t")
    reassort_row = calls_df.loc[calls_df["assembly_id"] == "REASSORT"].iloc[0]
    assert reassort_row["status"] == STATUS_CANDIDATE
    assert reassort_row["reason"] == "ufboot_below_profile_threshold"

    # Candidate subtrees are exported because --include-candidates was set
    manifest_df = pd.read_csv(out_dir / "subtrees" / "subtree_manifest.tsv", sep="\t")
    assert len(manifest_df) == 2


def test_cli_explicit_segment_trees_and_skip_subtrees(tmp_path: Path) -> None:
    """Verify repeatable --segment-tree option and --skip-subtrees flag."""
    meta_path, trees_dir, config_path = _create_end_to_end_dataset(
        tmp_path, ha_support_count=100, total_replicates=20
    )
    out_dir = tmp_path / "results_explicit"

    exit_code = main(
        [
            "--metadata",
            str(meta_path),
            "--segment-tree",
            f"PB2={trees_dir / 'PB2.contree'},{trees_dir / 'PB2.ufboot'}",
            "--segment-tree",
            f"HA={trees_dir / 'HA.contree'},{trees_dir / 'HA.ufboot'}",
            "--config",
            str(config_path),
            "--skip-subtrees",
            "--output-dir",
            str(out_dir),
        ]
    )

    assert exit_code == 0
    assert (out_dir / "reassortment_calls.tsv").is_file()
    assert not (out_dir / "subtrees").exists()


def test_cli_returns_nonzero_when_fewer_than_two_tree_pairs(tmp_path: Path) -> None:
    """Verify CLI returns exit code 1 when fewer than 2 segment tree pairs exist."""
    meta_path, _, _ = _create_end_to_end_dataset(
        tmp_path, ha_support_count=10, total_replicates=10
    )
    empty_trees = tmp_path / "empty_trees"
    empty_trees.mkdir()

    exit_code = main(
        [
            "--metadata",
            str(meta_path),
            "--trees-dir",
            str(empty_trees),
            "--output-dir",
            str(tmp_path / "out_fail"),
        ]
    )

    assert exit_code == 1


def test_cli_trees_dir_falls_back_to_treefile(tmp_path: Path) -> None:
    """Verify --trees-dir automatically falls back to .treefile when .contree is absent."""
    meta_path, trees_dir, config_path = _create_end_to_end_dataset(
        tmp_path, ha_support_count=100, total_replicates=20
    )

    # Rename all .contree files to .treefile to simulate IQ-TREE runs without consensus output
    for seg in ("PB2", "PB1", "HA"):
        contree_file = trees_dir / f"{seg}.contree"
        treefile = trees_dir / f"{seg}.treefile"
        contree_file.rename(treefile)

    out_dir = tmp_path / "results_treefile_fallback"
    exit_code = main(
        [
            "--metadata",
            str(meta_path),
            "--trees-dir",
            str(trees_dir),
            "--config",
            str(config_path),
            "--skip-subtrees",
            "--output-dir",
            str(out_dir),
        ]
    )

    assert exit_code == 0

    calls_df = pd.read_csv(out_dir / "reassortment_calls.tsv", sep="\t")
    reassort_row = calls_df.loc[calls_df["assembly_id"] == "REASSORT"].iloc[0]
    assert reassort_row["status"] == STATUS_REASSORTANT
    assert reassort_row["discordant_segments"] == "HA"
    assert reassort_row["backbone_segments"] == "PB1,PB2"


def test_resolve_tree_paths_prefers_contree_over_treefile(tmp_path: Path) -> None:
    """Verify .contree takes precedence when both .contree and .treefile exist."""
    trees_dir = tmp_path / "mixed_trees"
    trees_dir.mkdir()

    # PB2 has both .contree and .treefile -> should pick .contree
    (trees_dir / "PB2.contree").write_text("(A:0.1,B:0.1);\n", encoding="utf-8")
    (trees_dir / "PB2.treefile").write_text("(A:0.1,B:0.1);\n", encoding="utf-8")
    (trees_dir / "PB2.ufboot").write_text("(A:0.1,B:0.1);\n", encoding="utf-8")

    # HA has only .treefile -> should fall back to .treefile
    (trees_dir / "HA.treefile").write_text("(A:0.1,B:0.1);\n", encoding="utf-8")
    (trees_dir / "HA.ufboot").write_text("(A:0.1,B:0.1);\n", encoding="utf-8")

    resolved = resolve_tree_paths(
        trees_dir=trees_dir,
        explicit_trees=None,
        expected_segments=("HA", "PB2"),
    )

    assert resolved["PB2"][0] == trees_dir / "PB2.contree"
    assert resolved["HA"][0] == trees_dir / "HA.treefile"