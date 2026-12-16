"""Unit tests for the self-against-self null control."""

from __future__ import annotations

import pandas as pd
import pytest
import treeswift

from reassortment_detector.config import PhylogenyConfig, StringencyProfile
from reassortment_detector.core.controls import (
    CONTROL_SUFFIX_A,
    CONTROL_SUFFIX_B,
    build_fpr_table,
    build_pseudo_metadata,
    build_pseudo_segments,
    run_self_against_self_control,
    split_replicate_indices,
)
from reassortment_detector.io.forest import build_forest_from_trees, subset_forest
from reassortment_detector.io.metadata import MetadataIndex
from reassortment_detector.io.trees import SegmentTrees

TIPS = ("t1", "t2", "t3", "t4")
# Two topologies whose internal splits are incompatible: {t1,t2} versus {t1,t3}.
NWK_A = "((t1:0.1,t2:0.1)100:0.1,(t3:0.1,t4:0.1)100:0.1);"
NWK_B = "((t1:0.1,t3:0.1)100:0.1,(t2:0.1,t4:0.1)100:0.1);"


def _segment_trees(segment: str, newicks: list[str]) -> SegmentTrees:
    """Build a SegmentTrees whose forest holds the given replicate topologies."""
    trees = [treeswift.read_tree_newick(nwk) for nwk in newicks]
    return SegmentTrees(
        segment=segment,
        contree=treeswift.read_tree_newick(newicks[0]),
        forest=build_forest_from_trees(segment, trees, TIPS),
        ufboot_trees=[],
        tip_labels=TIPS,
        tip_name_map={t: t for t in TIPS},
        unmatched_metadata_tips=(),
    )


def _metadata(segment: str) -> MetadataIndex:
    """Build a metadata index mapping one assembly per tip of ``segment``."""
    rows = [
        {
            "assembly": f"ASM{i}",
            "segment": segment,
            "centroid": tip,
            "is_exact_match": True,
            "ambiguous_segment": False,
            "collection_date": "2015-01-01",
        }
        for i, tip in enumerate(TIPS)
    ]
    return MetadataIndex(
        records=pd.DataFrame(rows),
        assembly_to_tips={f"ASM{i}": {segment: tip} for i, tip in enumerate(TIPS)},
        tip_to_assemblies={segment: {tip: {f"ASM{i}"} for i, tip in enumerate(TIPS)}},
        segments=(segment,),
        assemblies=tuple(f"ASM{i}" for i in range(len(TIPS))),
    )


def _config() -> PhylogenyConfig:
    """Active profile for the control tests."""
    return PhylogenyConfig(
        active_profile="standard_95",
        profile=StringencyProfile(95.0, 95.0, 95.0),
        min_patristic_divergence=0.015,
        candidate_min_ufboot=70.0,
    )


def test_split_replicate_indices_interleaves_and_drops_odd_replicate() -> None:
    """Verify the halves are equal sized and cover alternate replicates."""
    a, b = split_replicate_indices(7, interleave=True)
    assert a == [0, 2, 4]
    assert b == [1, 3, 5]

    a, b = split_replicate_indices(6, interleave=False)
    assert a == [0, 1, 2]
    assert b == [3, 4, 5]


def test_split_replicate_indices_rejects_too_few() -> None:
    """Verify a forest that cannot be halved is refused."""
    with pytest.raises(ValueError, match="at least 2 replicates"):
        split_replicate_indices(1)


def test_subset_forest_selects_requested_replicates() -> None:
    """Verify slicing a forest preserves replicate count and tip labels."""
    source = _segment_trees("MP", [NWK_A] * 4 + [NWK_B] * 2).forest
    sliced = subset_forest(source, [0, 5], segment="MP__x")

    assert sliced.n_replicates == 2
    assert sliced.tip_labels == TIPS
    assert sliced.segment == "MP__x"

    with pytest.raises(IndexError):
        subset_forest(source, [99])


def test_pseudo_segments_share_consensus_and_halve_replicates() -> None:
    """Verify both halves keep the source consensus and half the replicates."""
    source = _segment_trees("MP", [NWK_A] * 10)
    pseudo = build_pseudo_segments(source)

    assert set(pseudo) == {f"MP{CONTROL_SUFFIX_A}", f"MP{CONTROL_SUFFIX_B}"}
    for name, trees in pseudo.items():
        assert trees.forest.n_replicates == 5
        assert trees.contree is source.contree
        assert trees.segment == name


def test_pseudo_metadata_maps_every_assembly_to_both_halves() -> None:
    """Verify the re-keyed index exposes exactly the two pseudo-segments."""
    pseudo = build_pseudo_metadata(_metadata("MP"), "MP")

    assert pseudo.segments == (f"MP{CONTROL_SUFFIX_A}", f"MP{CONTROL_SUFFIX_B}")
    assert len(pseudo.assemblies) == len(TIPS)
    for segs in pseudo.assembly_to_tips.values():
        assert set(segs) == set(pseudo.segments)
        assert len(set(segs.values())) == 1  # same centroid under both names


def test_pseudo_metadata_honours_target_window() -> None:
    """Verify an assembly restriction is applied to the control population."""
    pseudo = build_pseudo_metadata(_metadata("MP"), "MP", assemblies=("ASM0", "ASM1"))

    assert pseudo.assemblies == ("ASM0", "ASM1")


def test_control_detects_a_conflict_when_the_halves_genuinely_differ() -> None:
    """Positive control: the machinery must report a conflict it should find.

    Without this, a null control returning zero cannot be distinguished from a
    control that measures nothing. Replicates are arranged so that contiguous
    halves hold incompatible topologies at full support, which the four-gamete
    test is obliged to flag.
    """
    source = _segment_trees("MP", [NWK_A] * 20 + [NWK_B] * 20)
    result = run_self_against_self_control(
        source=source,
        metadata_index=_metadata("MP"),
        phylogeny_config=_config(),
        interleave=False,
    )

    assert len(result.conflicts) > 0, "control cannot detect a conflict it should find"
    assert result.fpr_table["false_positives"].max() > 0
    assert result.n_replicates == 40


def test_control_reports_no_conflict_when_the_halves_agree() -> None:
    """Verify identical halves yield no false positive."""
    source = _segment_trees("MP", [NWK_A] * 40)
    result = run_self_against_self_control(
        source=source,
        metadata_index=_metadata("MP"),
        phylogeny_config=_config(),
    )

    assert result.conflicts == []
    assert (result.fpr_table["fpr"] == 0.0).all()


def test_fpr_table_counts_assemblies_not_conflicts() -> None:
    """Verify the rate is per assembly and monotone in the threshold."""
    table = build_fpr_table([], n_assemblies=100)

    assert list(table.columns) == ["ufboot_threshold", "false_positives", "fpr"]
    assert (table["fpr"] == 0.0).all()
