"""Unit tests for KxK conflict matrices and assembly reassortment classification."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from reassortment_detector.config import PhylogenyConfig, StringencyProfile
from reassortment_detector.core.classifier import (
    STATUS_CANDIDATE,
    STATUS_NON_REASSORTANT,
    STATUS_NOT_ANALYSED,
    STATUS_REASSORTANT,
    classify_all_assemblies,
    classify_assembly,
)
from reassortment_detector.core.distances import (
    PairwiseScreeningResult,
    ScreeningSummary,
)
from reassortment_detector.core.matrix import (
    build_all_conflict_matrices,
    build_assembly_conflict_matrix,
    partition_backbone_and_discordant,
)
from reassortment_detector.core.splits import (
    PairwiseSplitConflict,
    SplitConfirmationSummary,
)
from reassortment_detector.io.metadata import MetadataIndex


def _make_screening(
    assembly: str,
    seg_i: str,
    seg_j: str,
    knn: float = 1.0,
    rho: float = 1.0,
    div: float = 0.002,
    is_cand: bool = False,
) -> PairwiseScreeningResult:
    """Create a synthetic PairwiseScreeningResult record."""
    return PairwiseScreeningResult(
        assembly=assembly,
        segment_i=seg_i,
        segment_j=seg_j,
        knn_overlap=knn,
        spearman_rho=rho,
        patristic_divergence=div,
        knn_flagged=(knn < 0.5),
        spearman_flagged=(rho < 0.8),
        is_candidate=is_cand,
        shared_assemblies_count=20,
    )


def _make_split_conflict(
    assembly: str,
    seg_i: str,
    seg_j: str,
    ufboot: float,
    profile_min: float = 95.0,
) -> PairwiseSplitConflict:
    """Create a synthetic PairwiseSplitConflict record."""
    return PairwiseSplitConflict(
        assembly=assembly,
        segment_i=seg_i,
        segment_j=seg_j,
        ufboot_support=ufboot,
        split_freq_i=ufboot,
        split_freq_j=ufboot,
        conflict_set_size=1,
        conflict_split_size=4,
        incompatible_pair_count=2,
        is_supported_conflict=(ufboot >= profile_min),
        is_candidate_conflict=(ufboot >= 70.0),
    )


def test_single_discordant_segment_isolates_backbone_and_reassortant() -> None:
    """Verify HA conflicting with PB2, PB1, and NA isolates HA from the 3-segment backbone."""
    segments = ("HA", "NA", "PB1", "PB2")
    screening = [
        _make_screening("ASM_R", "HA", "NA", knn=0.0, rho=-0.4, div=0.25, is_cand=True),
        _make_screening("ASM_R", "HA", "PB1", knn=0.0, rho=-0.3, div=0.22, is_cand=True),
        _make_screening("ASM_R", "HA", "PB2", knn=0.0, rho=-0.5, div=0.28, is_cand=True),
        _make_screening("ASM_R", "NA", "PB1", knn=1.0, rho=0.98, div=0.003, is_cand=False),
        _make_screening("ASM_R", "NA", "PB2", knn=1.0, rho=0.97, div=0.004, is_cand=False),
        _make_screening("ASM_R", "PB1", "PB2", knn=1.0, rho=0.99, div=0.002, is_cand=False),
    ]
    splits = [
        _make_split_conflict("ASM_R", "HA", "NA", ufboot=99.0),
        _make_split_conflict("ASM_R", "HA", "PB1", ufboot=97.0),
        _make_split_conflict("ASM_R", "HA", "PB2", ufboot=98.0),
    ]
    cfg = PhylogenyConfig(
        active_profile="standard_95",
        profile=StringencyProfile(95.0, 95.0, 95.0),
        min_patristic_divergence=0.015,
        candidate_min_ufboot=70.0,
    )

    mat = build_assembly_conflict_matrix("ASM_R", segments, screening, splits, cfg)
    call = classify_assembly(mat, cfg, all_exact_match=False, has_ambiguous_segment=False)

    assert call.status == STATUS_REASSORTANT
    assert call.reason == "confirmed_ufboot_and_divergence"
    assert call.backbone_segments == ("NA", "PB1", "PB2")
    assert call.discordant_segments == ("HA",)
    assert call.confirmed_pair_count == 3
    assert call.max_ufboot_support == pytest.approx(99.0)
    assert call.max_patristic_divergence == pytest.approx(0.28)
    assert call.min_knn_overlap == pytest.approx(0.0)
    assert call.min_spearman_rho == pytest.approx(-0.5)


def test_tiered_profiles_99_95_90_change_classification() -> None:
    """Verify a 96% conflict is Candidate under strict_99 and Reassortant under 95/90."""
    segments = ("HA", "PB1", "PB2")
    screening = [
        _make_screening("ASM_T", "HA", "PB1", knn=0.1, rho=0.1, div=0.12, is_cand=True),
        _make_screening("ASM_T", "HA", "PB2", knn=0.1, rho=0.1, div=0.14, is_cand=True),
        _make_screening("ASM_T", "PB1", "PB2", knn=1.0, rho=0.99, div=0.002, is_cand=False),
    ]
    splits = [
        _make_split_conflict("ASM_T", "HA", "PB1", ufboot=96.0),
        _make_split_conflict("ASM_T", "HA", "PB2", ufboot=96.0),
    ]

    for profile_name, cutoff, expected_status, expected_reason in (
        ("strict_99", 99.0, STATUS_CANDIDATE, "ufboot_below_profile_threshold"),
        ("standard_95", 95.0, STATUS_REASSORTANT, "confirmed_ufboot_and_divergence"),
        ("permissive_90", 90.0, STATUS_REASSORTANT, "confirmed_ufboot_and_divergence"),
    ):
        cfg = PhylogenyConfig(
            active_profile=profile_name,
            profile=StringencyProfile(cutoff, cutoff, cutoff),
            min_patristic_divergence=0.015,
            candidate_min_ufboot=70.0,
        )
        mat = build_assembly_conflict_matrix("ASM_T", segments, screening, splits, cfg)
        call = classify_assembly(mat, cfg, all_exact_match=True, has_ambiguous_segment=False)

        assert call.status == expected_status
        assert call.reason == expected_reason
        assert call.discordant_segments == ("HA",)


def test_noise_floor_downgrades_high_ufboot_close_clade_swap() -> None:
    """Verify high UFBoot conflict below patristic noise floor becomes Candidate."""
    segments = ("HA", "PB1", "PB2")
    screening = [
        _make_screening("ASM_N", "HA", "PB1", knn=0.2, rho=0.85, div=0.005, is_cand=True),
        _make_screening("ASM_N", "HA", "PB2", knn=0.2, rho=0.85, div=0.006, is_cand=True),
        _make_screening("ASM_N", "PB1", "PB2", knn=1.0, rho=0.99, div=0.002, is_cand=False),
    ]
    splits = [
        _make_split_conflict("ASM_N", "HA", "PB1", ufboot=99.0),
        _make_split_conflict("ASM_N", "HA", "PB2", ufboot=99.0),
    ]
    cfg = PhylogenyConfig(
        active_profile="standard_95",
        profile=StringencyProfile(95.0, 95.0, 95.0),
        min_patristic_divergence=0.015,
        candidate_min_ufboot=70.0,
    )

    mat = build_assembly_conflict_matrix("ASM_N", segments, screening, splits, cfg)
    call = classify_assembly(mat, cfg, all_exact_match=False, has_ambiguous_segment=False)

    assert call.status == STATUS_CANDIDATE
    assert call.reason == "below_patristic_noise_floor"
    assert call.confirmed_pair_count == 0
    assert call.candidate_pair_count == 2


def test_two_segment_symmetric_tie_has_no_fabricated_backbone() -> None:
    """Verify a 2-segment conflict reports both segments as discordant without guessing backbone."""
    segments = ("HA", "PB2")
    screening = [
        _make_screening("ASM_2", "HA", "PB2", knn=0.0, rho=-0.3, div=0.20, is_cand=True),
    ]
    splits = [
        _make_split_conflict("ASM_2", "HA", "PB2", ufboot=98.0),
    ]
    cfg = PhylogenyConfig(
        active_profile="standard_95",
        profile=StringencyProfile(95.0, 95.0, 95.0),
        min_patristic_divergence=0.015,
        candidate_min_ufboot=70.0,
    )

    mat = build_assembly_conflict_matrix("ASM_2", segments, screening, splits, cfg)
    call = classify_assembly(mat, cfg, all_exact_match=True, has_ambiguous_segment=False)

    assert call.status == STATUS_REASSORTANT
    assert call.backbone_segments == ()
    assert call.discordant_segments == ("HA", "PB2")
    assert call.concordance_groups == (("HA",), ("PB2",))


def test_concordant_assembly_classified_as_non_reassortant() -> None:
    """Verify an assembly with no conflicts is classified as Non-Reassortant."""
    segments = ("HA", "NA", "PB2")
    screening = [
        _make_screening("ASM_OK", "HA", "NA", knn=1.0, rho=0.98, div=0.002, is_cand=False),
        _make_screening("ASM_OK", "HA", "PB2", knn=1.0, rho=0.97, div=0.003, is_cand=False),
        _make_screening("ASM_OK", "NA", "PB2", knn=1.0, rho=0.99, div=0.002, is_cand=False),
    ]
    cfg = PhylogenyConfig(
        active_profile="standard_95",
        profile=StringencyProfile(95.0, 95.0, 95.0),
    )

    mat = build_assembly_conflict_matrix("ASM_OK", segments, screening, [], cfg)
    call = classify_assembly(mat, cfg, all_exact_match=True, has_ambiguous_segment=False)

    assert call.status == STATUS_NON_REASSORTANT
    assert call.reason == "concordant"
    assert call.backbone_segments == ("HA", "NA", "PB2")
    assert call.discordant_segments == ()

def _metadata_index_for(assembly_to_tips: dict[str, dict[str, str]]) -> MetadataIndex:
    """Build a minimal MetadataIndex covering the given assembly-to-tip mapping."""
    rows = [
        {
            "assembly": asm,
            "segment": seg,
            "centroid": tip,
            "is_exact_match": True,
            "ambiguous_segment": False,
        }
        for asm, segs in assembly_to_tips.items()
        for seg, tip in segs.items()
    ]
    segments = tuple(sorted({seg for segs in assembly_to_tips.values() for seg in segs}))
    tip_to_assemblies: dict[str, dict[str, set[str]]] = {seg: {} for seg in segments}
    for asm, segs in assembly_to_tips.items():
        for seg, tip in segs.items():
            tip_to_assemblies[seg].setdefault(tip, set()).add(asm)
    return MetadataIndex(
        records=pd.DataFrame(rows),
        assembly_to_tips=assembly_to_tips,
        tip_to_assemblies=tip_to_assemblies,
        segments=segments,
        assemblies=tuple(sorted(assembly_to_tips)),
    )


def test_segment_without_tree_does_not_bridge_conflicting_segments() -> None:
    """Verify a metadata-only segment is excluded from the axes instead of joining every group.

    HA conflicts with both PB1 and PB2, which are concordant with each other.
    NA is present in the metadata but has no tree, so it is evaluated in no
    pair. Admitting it to the matrix would enter it as all-zeros, i.e.
    concordant with HA *and* with PB1/PB2, collapsing the two genuinely
    conflicting groups into one component and emptying discordant_segments.
    """
    assembly_to_tips = {"ASM_B": {"HA": "ha_1", "NA": "na_1", "PB1": "pb1_1", "PB2": "pb2_1"}}
    cfg = PhylogenyConfig(
        active_profile="standard_95",
        profile=StringencyProfile(95.0, 95.0, 95.0),
        min_patristic_divergence=0.015,
        candidate_min_ufboot=70.0,
    )
    screening = ScreeningSummary(
        pair_results=[
            _make_screening("ASM_B", "HA", "PB1", knn=0.0, rho=-0.3, div=0.22, is_cand=True),
            _make_screening("ASM_B", "HA", "PB2", knn=0.0, rho=-0.4, div=0.24, is_cand=True),
            _make_screening("ASM_B", "PB1", "PB2", knn=1.0, rho=0.99, div=0.002, is_cand=False),
        ],
        candidate_pairs=[],
        candidate_assemblies=(),
        segment_matrices={},
    )
    split_summary = SplitConfirmationSummary(
        pair_conflicts=[
            _make_split_conflict("ASM_B", "HA", "PB1", ufboot=98.0),
            _make_split_conflict("ASM_B", "HA", "PB2", ufboot=97.0),
        ],
        confirmed_pairs=[],
        candidate_pairs=[],
    )

    matrices = build_all_conflict_matrices(
        metadata_index=_metadata_index_for(assembly_to_tips),
        screening_summary=screening,
        split_summary=split_summary,
        phylogeny_config=cfg,
        analysed_segments=("HA", "PB1", "PB2"),
    )
    mat = matrices["ASM_B"]

    assert mat.segments == ("HA", "PB1", "PB2")
    assert mat.unanalysed_segments == ("NA",)

    call = classify_assembly(mat, cfg, all_exact_match=True, has_ambiguous_segment=False)

    assert call.status == STATUS_REASSORTANT
    assert call.backbone_segments == ("PB1", "PB2")
    assert call.discordant_segments == ("HA",)
    assert call.concordance_groups == (("PB1", "PB2"), ("HA",))
    assert call.mapped_segments == ("HA", "NA", "PB1", "PB2")
    assert call.analysed_segments == ("HA", "PB1", "PB2")
    assert call.unanalysed_segments == ("NA",)


def test_unanalysed_segment_admitted_to_axes_reproduces_the_bridge() -> None:
    """Pin the defect itself: an all-zeros axis segment merges both groups."""
    assembly_to_tips = {"ASM_B": {"HA": "ha_1", "NA": "na_1", "PB1": "pb1_1", "PB2": "pb2_1"}}
    cfg = PhylogenyConfig(
        active_profile="standard_95",
        profile=StringencyProfile(95.0, 95.0, 95.0),
        min_patristic_divergence=0.015,
        candidate_min_ufboot=70.0,
    )
    screening = [
        _make_screening("ASM_B", "HA", "PB1", knn=0.0, rho=-0.3, div=0.22, is_cand=True),
        _make_screening("ASM_B", "HA", "PB2", knn=0.0, rho=-0.4, div=0.24, is_cand=True),
    ]
    splits = [
        _make_split_conflict("ASM_B", "HA", "PB1", ufboot=98.0),
        _make_split_conflict("ASM_B", "HA", "PB2", ufboot=97.0),
    ]

    bridged = build_assembly_conflict_matrix(
        "ASM_B", ("HA", "NA", "PB1", "PB2"), screening, splits, cfg
    )
    call = classify_assembly(bridged, cfg, all_exact_match=True, has_ambiguous_segment=False)

    # NA is concordant with everything, so one component swallows the conflict.
    assert call.concordance_groups == (("HA", "NA", "PB1", "PB2"),)
    assert call.discordant_segments == ()
    assert call.status == STATUS_REASSORTANT


def test_two_group_tie_stays_ambiguous_under_both_rules() -> None:
    """Verify support_mass cannot break a 2-group tie and says so by falling back.

    Both groups share the same cross-group pairs, so their external conflict
    masses are equal by construction. Awarding a backbone here would be a coin
    flip dressed as evidence.
    """
    segments = ("HA", "PB2")
    conflict = np.array([[False, True], [True, False]])
    support = np.array([[0.0, 98.0], [98.0, 0.0]])

    for rule in ("ambiguous", "support_mass"):
        groups, backbone, discordant = partition_backbone_and_discordant(
            segments, conflict, tie_rule=rule, support_matrix=support
        )
        assert groups == (("HA",), ("PB2",))
        assert backbone == ()
        assert discordant == ("HA", "PB2")


def test_support_mass_breaks_three_group_tie_but_ambiguous_does_not() -> None:
    """Verify the rules diverge where the tied groups have different external pairs.

    Groups {HA,NA}, {PB1,PB2} and {MP} with HA/NA disputed at 99 and PB1/PB2
    disputed at 70: the latter pair carries the least external conflict support.
    """
    segments = ("HA", "MP", "NA", "PB1", "PB2")
    idx = {seg: i for i, seg in enumerate(segments)}
    conflict = np.zeros((5, 5), dtype=bool)
    support = np.zeros((5, 5), dtype=np.float64)

    def _set(seg_a: str, seg_b: str, value: float) -> None:
        i, j = idx[seg_a], idx[seg_b]
        conflict[i, j] = conflict[j, i] = True
        support[i, j] = support[j, i] = value

    # HA,NA conflict strongly with everything outside; PB1,PB2 only weakly.
    for outside in ("MP", "PB1", "PB2"):
        _set("HA", outside, 99.0)
        _set("NA", outside, 99.0)
    _set("PB1", "MP", 70.0)
    _set("PB2", "MP", 70.0)

    groups, backbone, discordant = partition_backbone_and_discordant(
        segments, conflict, tie_rule="ambiguous", support_matrix=support
    )
    assert groups == (("HA", "NA"), ("PB1", "PB2"), ("MP",))
    assert backbone == ()

    groups, backbone, discordant = partition_backbone_and_discordant(
        segments, conflict, tie_rule="support_mass", support_matrix=support
    )
    assert groups == (("HA", "NA"), ("PB1", "PB2"), ("MP",))
    assert backbone == ("PB1", "PB2")
    assert discordant == ("HA", "MP", "NA")


def test_ambiguous_partition_is_flagged_on_the_call() -> None:
    """Verify an unresolved tie is marked on the classification, not left implicit."""
    cfg = PhylogenyConfig(
        active_profile="standard_95",
        profile=StringencyProfile(95.0, 95.0, 95.0),
        min_patristic_divergence=0.015,
        candidate_min_ufboot=70.0,
    )
    mat = build_assembly_conflict_matrix(
        "ASM_2",
        ("HA", "PB2"),
        [_make_screening("ASM_2", "HA", "PB2", knn=0.0, rho=-0.3, div=0.20, is_cand=True)],
        [_make_split_conflict("ASM_2", "HA", "PB2", ufboot=98.0)],
        cfg,
    )
    call = classify_assembly(mat, cfg, all_exact_match=True, has_ambiguous_segment=False)

    assert call.partition_ambiguous is True
    assert call.backbone_segments == ()


def test_unanalysable_assembly_is_not_called_non_reassortant() -> None:
    """Verify an assembly with fewer than two analysed segments is Not Analysed."""
    cfg = PhylogenyConfig(
        active_profile="standard_95",
        profile=StringencyProfile(95.0, 95.0, 95.0),
    )
    mat = build_assembly_conflict_matrix(
        "ASM_1", ("HA",), [], [], cfg, unanalysed_segments=("NA", "PB2")
    )
    call = classify_assembly(mat, cfg, all_exact_match=True, has_ambiguous_segment=False)

    assert call.status == STATUS_NOT_ANALYSED
    assert call.reason == "insufficient_analysed_segments"
    assert call.analysed_segments == ("HA",)
    assert call.unanalysed_segments == ("NA", "PB2")
    assert call.partition_ambiguous is False


def test_target_window_narrows_calls_but_not_the_reference_population() -> None:
    """Verify a target restriction limits the call set only.

    Assemblies outside the window must still be present in the index, so they
    remain available as the earlier population a target is compared against.
    """
    assembly_to_tips = {
        "OLD": {"HA": "ha_1", "PB2": "pb2_1"},
        "NEW": {"HA": "ha_2", "PB2": "pb2_2"},
    }
    cfg = PhylogenyConfig(
        active_profile="standard_95",
        profile=StringencyProfile(95.0, 95.0, 95.0),
    )
    screening = ScreeningSummary(
        pair_results=[], candidate_pairs=[], candidate_assemblies=(), segment_matrices={}
    )
    splits = SplitConfirmationSummary(pair_conflicts=[], confirmed_pairs=[], candidate_pairs=[])
    index = _metadata_index_for(assembly_to_tips)

    calls, matrices = classify_all_assemblies(
        metadata_index=index,
        screening_summary=screening,
        split_summary=splits,
        phylogeny_config=cfg,
        analysed_segments=("HA", "PB2"),
        target_assemblies=("NEW",),
    )

    assert [c.assembly for c in calls] == ["NEW"]
    # The excluded assembly keeps its matrix, so it is still available as context.
    assert set(matrices) == {"OLD", "NEW"}


def _mixed_cfg(enabled: bool = True) -> PhylogenyConfig:
    """Profile with the mixed-subtype rule switched on or off."""
    return PhylogenyConfig(
        active_profile="standard_95",
        profile=StringencyProfile(95.0, 95.0, 95.0),
        min_patristic_divergence=0.015,
        candidate_min_ufboot=70.0,
        call_mixed_subtype_as_reassortant=enabled,
    )


def test_mixed_subtype_annotation_calls_reassortant_with_its_own_reason() -> None:
    """Verify a mixed-sample assembly is called on the annotation, and says so."""
    cfg = _mixed_cfg()
    mat = build_assembly_conflict_matrix(
        "ASM_MIX",
        ("HA", "NA", "PB2"),
        [_make_screening("ASM_MIX", "HA", "NA", knn=1.0, rho=0.99, div=0.002)],
        [],
        cfg,
    )
    call = classify_assembly(
        mat, cfg, all_exact_match=True, has_ambiguous_segment=False,
        mixed_subtype_sample=True,
    )

    assert call.status == STATUS_REASSORTANT
    assert call.reason == "mixed_subtype_annotation"
    assert call.mixed_subtype_sample is True


def test_confirmed_conflict_outranks_the_mixed_annotation() -> None:
    """Verify phylogenetic confirmation keeps its reason, with the flag retained.

    The reason field must record how a call was reached, so a measured call is
    never relabelled as an annotation-derived one.
    """
    cfg = _mixed_cfg()
    mat = build_assembly_conflict_matrix(
        "ASM_BOTH",
        ("HA", "PB2"),
        [_make_screening("ASM_BOTH", "HA", "PB2", knn=0.0, rho=-0.3, div=0.2, is_cand=True)],
        [_make_split_conflict("ASM_BOTH", "HA", "PB2", ufboot=98.0)],
        cfg,
    )
    call = classify_assembly(
        mat, cfg, all_exact_match=True, has_ambiguous_segment=False,
        mixed_subtype_sample=True,
    )

    assert call.status == STATUS_REASSORTANT
    assert call.reason == "confirmed_ufboot_and_divergence"
    assert call.mixed_subtype_sample is True


def test_mixed_rule_can_be_disabled_leaving_the_flag_visible() -> None:
    """Verify switching the rule off restores the measured call but keeps the flag."""
    cfg = _mixed_cfg(enabled=False)
    mat = build_assembly_conflict_matrix(
        "ASM_MIX",
        ("HA", "NA", "PB2"),
        [_make_screening("ASM_MIX", "HA", "NA", knn=1.0, rho=0.99, div=0.002)],
        [],
        cfg,
    )
    call = classify_assembly(
        mat, cfg, all_exact_match=True, has_ambiguous_segment=False,
        mixed_subtype_sample=True,
    )

    assert call.status == STATUS_NON_REASSORTANT
    assert call.reason == "concordant"
    assert call.mixed_subtype_sample is True
