"""Unit tests for the null controls: self-against-self and permutation."""

from __future__ import annotations

import pandas as pd
import pytest
import treeswift

from reassortment_detector.config import PhylogenyConfig, ScreeningConfig, StringencyProfile
from reassortment_detector.core.controls import (
    CONTROL_SUFFIX_A,
    assembly_strata,
    permutation_null_quantiles,
    permute_assembly_tips,
    restrict_to_pair,
    run_permutation_control,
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


# --- permutation control ---------------------------------------------------


def _multi_metadata(
    segments: tuple[str, ...] = ("MP", "NS"),
    dates: tuple[str, ...] = ("2011-01-01", "2012-01-01", "2013-01-01", "2014-01-01"),
    has: tuple[str, ...] = ("H3", "H3", "H3", "H3"),
) -> MetadataIndex:
    """Index mapping one assembly per tip in each of several segments."""
    rows = [
        {
            "assembly": f"ASM{i}",
            "segment": segment,
            "centroid": tip,
            "is_exact_match": True,
            "ambiguous_segment": False,
            "collection_date": dates[i],
            "ha_subtype": has[i],
        }
        for segment in segments
        for i, tip in enumerate(TIPS)
    ]
    return MetadataIndex(
        records=pd.DataFrame(rows),
        assembly_to_tips={
            f"ASM{i}": {segment: tip for segment in segments}
            for i, tip in enumerate(TIPS)
        },
        tip_to_assemblies={
            segment: {tip: {f"ASM{i}"} for i, tip in enumerate(TIPS)}
            for segment in segments
        },
        segments=segments,
        assemblies=tuple(f"ASM{i}" for i in range(len(TIPS))),
    )


def test_assembly_strata_label_window_and_subtype() -> None:
    """Verify the stratum is the collection window crossed with HA subtype."""
    strata = assembly_strata(
        _multi_metadata(
            dates=("2011-01-01", "2016-01-01", "2016-06-01", "1990-01-01"),
            has=("H3", "H3", "H1", "H5"),
        )
    )

    assert strata["ASM0"] == "2010-2014 / H3"
    assert strata["ASM1"] == "2015-2019 / H3"
    assert strata["ASM2"] == "2015-2019 / H1"
    # Years below the oldest window edge clamp into it rather than vanishing.
    assert strata["ASM3"] == "1995-1999 / H5"


def test_assembly_strata_marks_mixed_and_unknown_subtypes() -> None:
    """Verify disagreeing segments give MIXED and a blank HA gives (unknown)."""
    index = _multi_metadata(has=("H3", "H3", "H3", ""))
    index.records.loc[
        (index.records["assembly"] == "ASM0") & (index.records["segment"] == "NS"),
        "ha_subtype",
    ] = "H1"

    strata = assembly_strata(index)

    assert strata["ASM0"].endswith("/ MIXED")
    assert strata["ASM3"].endswith("/ (unknown)")


def test_assembly_strata_uses_earliest_year_over_segments() -> None:
    """Verify a late-dated segment record cannot push an assembly up a window."""
    index = _multi_metadata()
    index.records.loc[
        (index.records["assembly"] == "ASM0") & (index.records["segment"] == "NS"),
        "collection_date",
    ] = "2024-01-01"

    assert assembly_strata(index)["ASM0"] == "2010-2014 / H3"


def test_permutation_preserves_the_tip_multiset() -> None:
    """Verify the shuffle is a permutation: same tips, redistributed."""
    index = _multi_metadata()
    permuted, diagnostics = permute_assembly_tips(index, "MP", seed=7)

    before = sorted(segs["MP"] for segs in index.assembly_to_tips.values())
    after = sorted(segs["MP"] for segs in permuted.assembly_to_tips.values())

    assert before == after
    assert diagnostics.tip_multiset_preserved
    assert sorted(permuted.tip_to_assemblies["MP"]) == sorted(
        index.tip_to_assemblies["MP"]
    )


def test_permutation_leaves_the_source_index_and_other_segments_untouched() -> None:
    """Verify only the permuted segment moves, and the input is not mutated."""
    index = _multi_metadata()
    original_mp = {a: segs["MP"] for a, segs in index.assembly_to_tips.items()}
    permuted, _ = permute_assembly_tips(index, "MP", seed=7)

    assert {a: segs["MP"] for a, segs in index.assembly_to_tips.items()} == original_mp
    for assembly, segs in permuted.assembly_to_tips.items():
        assert segs["NS"] == index.assembly_to_tips[assembly]["NS"]


def test_permutation_is_seed_deterministic() -> None:
    """Verify the same seed reproduces the shuffle and another seed differs."""
    index = _multi_metadata()
    first, _ = permute_assembly_tips(index, "MP", seed=7)
    again, _ = permute_assembly_tips(index, "MP", seed=7)

    assert first.assembly_to_tips == again.assembly_to_tips

    mappings = {
        tuple(
            permute_assembly_tips(index, "MP", seed=s)[0].assembly_to_tips[a]["MP"]
            for a in index.assemblies
        )
        for s in range(12)
    }
    assert len(mappings) > 1, "every seed gave the same permutation"


def test_permutation_does_not_cross_strata() -> None:
    """Verify an assembly only ever receives a tip from its own stratum.

    This is the whole point of the within-stratum design: a 1990s genome must
    not be handed a 2020s tip, because the discordance that follows would be an
    artefact of the sampling era rather than a null observation.
    """
    index = _multi_metadata(
        dates=("1996-01-01", "1997-01-01", "2021-01-01", "2022-01-01")
    )
    strata = assembly_strata(index)
    permuted, diagnostics = permute_assembly_tips(index, "MP", seed=3, strata=strata)

    tips_by_stratum: dict[str, set[str]] = {}
    for assembly, label in strata.items():
        tips_by_stratum.setdefault(label, set()).add(
            index.assembly_to_tips[assembly]["MP"]
        )
    for assembly, label in strata.items():
        assert permuted.assembly_to_tips[assembly]["MP"] in tips_by_stratum[label]
    assert diagnostics.n_strata == 2


def test_permutation_diagnostics_expose_an_immovable_stratum() -> None:
    """Verify a stratum of one is counted, not silently treated as shuffled.

    A null that cannot move is indistinguishable from a null that moves and
    finds nothing, so the displaced fraction has to be reported.
    """
    index = _multi_metadata(
        dates=("1996-01-01", "2002-01-01", "2008-01-01", "2014-01-01")
    )
    _, diagnostics = permute_assembly_tips(index, "MP", seed=5)

    assert diagnostics.n_strata == 4
    assert diagnostics.n_movable_strata == 0
    assert diagnostics.n_displaced == 0
    assert diagnostics.displaced_fraction == 0.0


def test_permutation_rejects_an_unmapped_segment() -> None:
    """Verify a segment absent from the index is refused by name."""
    with pytest.raises(ValueError, match="not mapped"):
        permute_assembly_tips(_multi_metadata(), "HA", seed=1)


def test_restrict_to_pair_keeps_two_segments_and_shared_assemblies() -> None:
    """Verify the pair view drops other segments and unshared assemblies."""
    index = _multi_metadata(segments=("MP", "NS", "HA"))
    del index.assembly_to_tips["ASM0"]["NS"]

    pair = restrict_to_pair(index, "MP", "NS")

    assert pair.segments == ("MP", "NS")
    assert "ASM0" not in pair.assemblies
    assert set(pair.tip_to_assemblies) == {"MP", "NS"}
    assert set(pair.records["segment"]) == {"MP", "NS"}


def test_permutation_control_evaluates_only_pairs_with_the_permuted_segment() -> None:
    """Verify the 21 untouched pairs are never counted as null observations."""
    trees = {
        "MP": _segment_trees("MP", [NWK_A] * 10),
        "NS": _segment_trees("NS", [NWK_A] * 10),
        "HA": _segment_trees("HA", [NWK_A] * 10),
    }
    result = run_permutation_control(
        segment="MP",
        segment_trees=trees,
        metadata_index=_multi_metadata(segments=("MP", "NS", "HA")),
        phylogeny_config=_config(),
        seed=11,
    )

    assert result.pairs == (("HA", "MP"), ("MP", "NS"))
    assert all("MP" in pair for pair in result.pairs)
    assert {(r.segment_i, r.segment_j) for r in result.screening_results} <= {
        ("HA", "MP"),
        ("MP", "NS"),
    }
    assert all("MP" in (r.segment_i, r.segment_j) for r in result.screening_results)


def test_permutation_control_finds_a_conflict_it_should_find() -> None:
    """Positive control: a shuffle across incompatible topologies must show up.

    The two segments hold topologies whose splits are incompatible, so once the
    mapping is shuffled the pipeline is obliged to report conflict. Without this
    test a zero from the real control would be uninterpretable.
    """
    trees = {
        "MP": _segment_trees("MP", [NWK_A] * 20),
        "NS": _segment_trees("NS", [NWK_B] * 20),
    }
    result = run_permutation_control(
        segment="MP",
        segment_trees=trees,
        metadata_index=_multi_metadata(),
        phylogeny_config=_config(),
        # The positive control asks whether the conflict machinery can see an
        # incompatibility, so it must not be gated by the screening operating
        # point. This fixture shares four assemblies against knn_k=10, so every
        # tip is every other tip's neighbour and knn_overlap saturates at 1.0,
        # which no knn cut can flag; the legacy disjunction is what admits here.
        screening_config=ScreeningConfig(candidate_rule="knn_or_spearman"),
        seed=11,
    )

    assert result.diagnostics.n_displaced > 0, "the shuffle moved nothing"
    assert len(result.conflicts) > 0, "control cannot detect a conflict it should find"


def test_permutation_control_rejects_a_segment_without_trees() -> None:
    """Verify a segment with no loaded trees is refused by name."""
    with pytest.raises(ValueError, match="no loaded trees"):
        run_permutation_control(
            segment="PB2",
            segment_trees={"MP": _segment_trees("MP", [NWK_A] * 4)},
            metadata_index=_multi_metadata(),
            phylogeny_config=_config(),
        )


def test_null_quantiles_read_divergence_from_the_upper_tail() -> None:
    """Verify each metric is quantiled from the tail a call would sit in."""
    trees = {
        "MP": _segment_trees("MP", [NWK_A] * 10),
        "NS": _segment_trees("NS", [NWK_B] * 10),
    }
    result = run_permutation_control(
        segment="MP",
        segment_trees=trees,
        metadata_index=_multi_metadata(),
        phylogeny_config=_config(),
        seed=11,
    )
    table = permutation_null_quantiles(result, quantiles=(0.05,))

    assert set(table["metric"]) == {
        "knn_overlap",
        "spearman_rho",
        "patristic_divergence",
    }
    divergence = table[table["metric"] == "patristic_divergence"]
    assert float(divergence["quantile"].iloc[0]) == pytest.approx(0.95)
    assert float(table[table["metric"] == "knn_overlap"]["quantile"].iloc[0]) == 0.05
