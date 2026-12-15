"""Assembly-level reassortment classification using tiered UFBoot profiles."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from reassortment_detector.config import PhylogenyConfig
from reassortment_detector.core.distances import ScreeningSummary
from reassortment_detector.core.matrix import (
    AssemblyConflictMatrix,
    build_all_conflict_matrices,
    partition_backbone_and_discordant,
)
from reassortment_detector.core.splits import SplitConfirmationSummary
from reassortment_detector.io.metadata import MetadataIndex
from reassortment_detector.progress import iter_with_progress

STATUS_REASSORTANT = "Reassortant (High Confidence)"
STATUS_CANDIDATE = "Candidate / Inconclusive"
STATUS_NON_REASSORTANT = "Non-Reassortant"


@dataclass(frozen=True)
class AssemblyClassification:
    """Final reassortment classification call for a single viral assembly.

    Parameters
    ----------
    assembly : str
        Assembly identifier.
    status : str
        Classification label: ``Reassortant (High Confidence)``,
        ``Candidate / Inconclusive``, or ``Non-Reassortant``.
    reason : str
        Machine-readable justification for the assigned status.
    profile_used : str
        Active phylogenetic stringency profile (e.g., ``strict_99``,
        ``standard_95``, ``permissive_90``).
    mapped_segments : tuple[str, ...]
        Sorted tuple of segments mapped to this assembly.
    backbone_segments : tuple[str, ...]
        Segments forming the unique majority concordant backbone.
    discordant_segments : tuple[str, ...]
        Segments identified as discordant with the backbone (or all conflicting
        segments in a symmetric tie).
    concordance_groups : tuple[tuple[str, ...], ...]
        Connected components of the concordance graph for this assembly.
    max_ufboot_support : float
        Maximum bootstrap conflict support observed across all segment pairs.
    max_patristic_divergence : float
        Maximum cross-segment patristic divergence observed across all pairs.
    min_knn_overlap : float
        Minimum k-NN Jaccard overlap observed across all evaluated pairs.
    min_spearman_rho : float
        Minimum Spearman rank correlation observed across all evaluated pairs.
    confirmed_pair_count : int
        Number of unordered segment pairs with confirmed conflicts.
    candidate_pair_count : int
        Number of unordered segment pairs with candidate-level conflicts.
    all_exact_match : bool
        ``True`` if every mapped segment matched its centroid at 100% identity.
    has_ambiguous_segment : bool
        ``True`` if any mapped segment required duplicate tie-breaking.
    """

    assembly: str
    status: str
    reason: str
    profile_used: str
    mapped_segments: tuple[str, ...]
    backbone_segments: tuple[str, ...]
    discordant_segments: tuple[str, ...]
    concordance_groups: tuple[tuple[str, ...], ...]
    max_ufboot_support: float
    max_patristic_divergence: float
    min_knn_overlap: float
    min_spearman_rho: float
    confirmed_pair_count: int
    candidate_pair_count: int
    all_exact_match: bool
    has_ambiguous_segment: bool


def classify_assembly(
    conflict_matrix: AssemblyConflictMatrix,
    phylogeny_config: PhylogenyConfig,
    all_exact_match: bool,
    has_ambiguous_segment: bool,
) -> AssemblyClassification:
    """Classify one assembly from its KxK conflict matrix and active profile.

    Parameters
    ----------
    conflict_matrix : AssemblyConflictMatrix
        Precomputed KxK conflict matrices and concordance partition.
    phylogeny_config : PhylogenyConfig
        Active stringency profile and noise floor parameters.
    all_exact_match : bool
        Whether all mapped segments of the assembly are exact centroid matches.
    has_ambiguous_segment : bool
        Whether any mapped segment had duplicate input records.

    Returns
    -------
    AssemblyClassification
        Final classification record for the assembly.
    """
    k_seg = len(conflict_matrix.segments)
    if k_seg >= 2:
        tri_i, tri_j = np.triu_indices(k_seg, k=1)
        upper_uf = conflict_matrix.ufboot_matrix[tri_i, tri_j]
        upper_div = conflict_matrix.divergence_matrix[tri_i, tri_j]
        upper_knn = conflict_matrix.knn_matrix[tri_i, tri_j]
        upper_rho = conflict_matrix.spearman_matrix[tri_i, tri_j]
        upper_conf = conflict_matrix.confirmed_conflict_mask[tri_i, tri_j]
        upper_cand = conflict_matrix.candidate_conflict_mask[tri_i, tri_j]

        max_uf = float(np.max(upper_uf))
        max_div = float(np.max(upper_div))
        min_knn = float(np.min(upper_knn))
        min_rho = float(np.min(upper_rho))
        confirmed_count = int(np.count_nonzero(upper_conf))
        candidate_count = int(np.count_nonzero(upper_cand))
    else:
        max_uf = 0.0
        max_div = 0.0
        min_knn = 1.0
        min_rho = 1.0
        confirmed_count = 0
        candidate_count = 0

    reassort_min_uf = phylogeny_config.profile.reassortant_min_ufboot
    candidate_min_uf = phylogeny_config.candidate_min_ufboot

    if confirmed_count > 0:
        status = STATUS_REASSORTANT
        reason = "confirmed_ufboot_and_divergence"
        groups = conflict_matrix.concordance_groups
        backbone = conflict_matrix.backbone_segments
        discordant = conflict_matrix.discordant_segments
    elif candidate_count > 0:
        status = STATUS_CANDIDATE
        if max_uf >= (reassort_min_uf - 1e-9):
            reason = "below_patristic_noise_floor"
        elif max_uf >= (candidate_min_uf - 1e-9):
            reason = "ufboot_below_profile_threshold"
        else:
            reason = "screening_only_unresolved_ufboot"

        # Partition using candidate mask so the report highlights putative segments
        groups, backbone, discordant = partition_backbone_and_discordant(
            segments=conflict_matrix.segments,
            conflict_mask=conflict_matrix.candidate_conflict_mask,
        )
    else:
        status = STATUS_NON_REASSORTANT
        reason = "concordant"
        groups = conflict_matrix.concordance_groups
        backbone = conflict_matrix.backbone_segments
        discordant = ()

    return AssemblyClassification(
        assembly=conflict_matrix.assembly,
        status=status,
        reason=reason,
        profile_used=phylogeny_config.active_profile,
        mapped_segments=conflict_matrix.segments,
        backbone_segments=backbone,
        discordant_segments=discordant,
        concordance_groups=groups,
        max_ufboot_support=max_uf,
        max_patristic_divergence=max_div,
        min_knn_overlap=min_knn,
        min_spearman_rho=min_rho,
        confirmed_pair_count=confirmed_count,
        candidate_pair_count=candidate_count,
        all_exact_match=all_exact_match,
        has_ambiguous_segment=has_ambiguous_segment,
    )


def classify_all_assemblies(
    metadata_index: MetadataIndex,
    screening_summary: ScreeningSummary,
    split_summary: SplitConfirmationSummary,
    phylogeny_config: PhylogenyConfig,
    progress: bool = False,
    stage_position: tuple[int, int] | None = None,
) -> tuple[list[AssemblyClassification], dict[str, AssemblyConflictMatrix]]:
    """Aggregate KxK conflict matrices and classify every retained assembly.

    Parameters
    ----------
    metadata_index : MetadataIndex
        Indexed sequence-to-assembly metadata.
    screening_summary : ScreeningSummary
        Dual-metric (k-NN and Spearman) screening summary.
    split_summary : SplitConfirmationSummary
        Bootstrap split confirmation summary.
    phylogeny_config : PhylogenyConfig
        Active stringency profile (99%, 95%, or 90%) and noise floor.
    progress : bool, optional
        Whether to render live progress bars (default is ``False``).
    stage_position : tuple[int, int] or None, optional
        ``(stage_index, stage_count)`` prefix for the progress bars.

    Returns
    -------
    tuple[list[AssemblyClassification], dict[str, AssemblyConflictMatrix]]
        Sorted list of assembly classifications and dictionary of KxK matrices.
    """
    matrices = build_all_conflict_matrices(
        metadata_index=metadata_index,
        screening_summary=screening_summary,
        split_summary=split_summary,
        phylogeny_config=phylogeny_config,
        progress=progress,
        stage_position=stage_position,
    )

    flags_by_asm = _extract_assembly_mapping_flags(metadata_index)
    classifications: list[AssemblyClassification] = []

    for assembly_id in iter_with_progress(
        metadata_index.assemblies,
        label="Classifying",
        enabled=progress,
        stage_position=stage_position,
    ):
        all_exact, has_ambig = flags_by_asm.get(assembly_id, (False, False))
        classifications.append(
            classify_assembly(
                conflict_matrix=matrices[assembly_id],
                phylogeny_config=phylogeny_config,
                all_exact_match=all_exact,
                has_ambiguous_segment=has_ambig,
            )
        )

    return classifications, matrices


def _extract_assembly_mapping_flags(
    metadata_index: MetadataIndex,
) -> dict[str, tuple[bool, bool]]:
    """Summarize exact-match and ambiguous-segment flags per assembly.

    Parameters
    ----------
    metadata_index : MetadataIndex
        Indexed metadata table containing ``is_exact_match`` and
        ``ambiguous_segment`` columns.

    Returns
    -------
    dict[str, tuple[bool, bool]]
        Mapping from ``assembly_id`` to ``(all_exact_match, has_ambiguous_segment)``.
    """
    records = metadata_index.records
    if records.empty:
        return {}

    grouped = records.groupby("assembly").agg(
        all_exact_match=("is_exact_match", "all"),
        has_ambiguous_segment=("ambiguous_segment", "any"),
    )
    return {
        str(asm): (bool(row["all_exact_match"]), bool(row["has_ambiguous_segment"]))
        for asm, row in grouped.iterrows()
    }