"""Unit tests for KxK conflict matrices and assembly reassortment classification."""

from __future__ import annotations

import pytest

from reassortment_detector.config import PhylogenyConfig, StringencyProfile
from reassortment_detector.core.classifier import (
    STATUS_CANDIDATE,
    STATUS_NON_REASSORTANT,
    STATUS_REASSORTANT,
    classify_assembly,
)
from reassortment_detector.core.distances import PairwiseScreeningResult
from reassortment_detector.core.matrix import build_assembly_conflict_matrix
from reassortment_detector.core.splits import PairwiseSplitConflict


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