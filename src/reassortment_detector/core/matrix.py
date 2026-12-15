"""Per-assembly KxK segment conflict matrices and backbone partitioning."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np

from reassortment_detector.config import PhylogenyConfig
from reassortment_detector.core.distances import PairwiseScreeningResult, ScreeningSummary
from reassortment_detector.core.splits import PairwiseSplitConflict, SplitConfirmationSummary
from reassortment_detector.io.metadata import MetadataIndex
from reassortment_detector.progress import iter_with_progress


@dataclass(frozen=True)
class AssemblyConflictMatrix:
    """Symmetric KxK inter-segment conflict representation for a single assembly.

    Parameters
    ----------
    assembly : str
        Assembly identifier.
    segments : tuple[str, ...]
        Sorted tuple of mapped segments included in the matrix axes.
    ufboot_matrix : np.ndarray
        Symmetric float64 array of shape ``(K, K)`` holding bootstrap conflict
        support percentages (``0.0`` to ``100.0``) between segment pairs.
    divergence_matrix : np.ndarray
        Symmetric float64 array of shape ``(K, K)`` holding cross-segment
        patristic divergences from dual-metric screening.
    knn_matrix : np.ndarray
        Symmetric float64 array of shape ``(K, K)`` holding k-NN Jaccard
        overlaps (``1.0`` on the diagonal and for unevaluated pairs).
    spearman_matrix : np.ndarray
        Symmetric float64 array of shape ``(K, K)`` holding Spearman rank
        correlations (``1.0`` on the diagonal and for unevaluated pairs).
    confirmed_conflict_mask : np.ndarray
        Symmetric boolean array of shape ``(K, K)`` marking pairs that satisfy
        both the active UFBoot profile threshold and the minimum patristic
        divergence floor.
    candidate_conflict_mask : np.ndarray
        Symmetric boolean array of shape ``(K, K)`` marking pairs with
        candidate-level UFBoot support or unresolved screening divergence.
    concordance_groups : tuple[tuple[str, ...], ...]
        Connected components of the concordance graph (segments without
        confirmed conflicts), ordered by descending size then lexicographically.
    backbone_segments : tuple[str, ...]
        Segments forming the unique majority concordant group. Empty if there
        is a tie between largest concordant groups (e.g., 2-segment conflict).
    discordant_segments : tuple[str, ...]
        Segments conflicting with the backbone, or all segments participating in
        confirmed conflicts when no unique majority backbone exists.
    """

    assembly: str
    segments: tuple[str, ...]
    ufboot_matrix: np.ndarray
    divergence_matrix: np.ndarray
    knn_matrix: np.ndarray
    spearman_matrix: np.ndarray
    confirmed_conflict_mask: np.ndarray
    candidate_conflict_mask: np.ndarray
    concordance_groups: tuple[tuple[str, ...], ...]
    backbone_segments: tuple[str, ...]
    discordant_segments: tuple[str, ...]


def partition_backbone_and_discordant(
    segments: tuple[str, ...],
    conflict_mask: np.ndarray,
) -> tuple[tuple[tuple[str, ...], ...], tuple[str, ...], tuple[str, ...]]:
    """Partition segments into concordant groups, backbone, and discordant sets.

    Constructs the concordance graph over ``segments`` where an undirected edge
    connects two segments if ``conflict_mask[i, j]`` is ``False``. Connected
    components represent mutually concordant segment groups.

    Parameters
    ----------
    segments : tuple[str, ...]
        Ordered segment names corresponding to ``conflict_mask`` axes.
    conflict_mask : np.ndarray
        Symmetric boolean array of shape ``(K, K)`` where ``True`` indicates a
        confirmed conflict between two segments.

    Returns
    -------
    tuple[tuple[tuple[str, ...], ...], tuple[str, ...], tuple[str, ...]]
        ``(concordance_groups, backbone_segments, discordant_segments)``.
    """
    n_seg = len(segments)
    if n_seg == 0:
        return (), (), ()

    visited = [False] * n_seg
    groups: list[tuple[str, ...]] = []

    for start in range(n_seg):
        if visited[start]:
            continue
        comp_indices: list[int] = []
        queue: deque[int] = deque([start])
        visited[start] = True

        while queue:
            curr = queue.popleft()
            comp_indices.append(curr)
            for nxt in range(n_seg):
                if not visited[nxt] and curr != nxt and not bool(conflict_mask[curr, nxt]):
                    visited[nxt] = True
                    queue.append(nxt)

        groups.append(tuple(sorted(segments[i] for i in comp_indices)))

    groups.sort(key=lambda g: (-len(g), g))
    concordance_groups = tuple(groups)

    if len(concordance_groups) == 1:
        return concordance_groups, concordance_groups[0], ()

    if len(concordance_groups[0]) > len(concordance_groups[1]):
        backbone = concordance_groups[0]
        discordant = tuple(
            sorted(seg for group in concordance_groups[1:] for seg in group)
        )
        return concordance_groups, backbone, discordant

    # Tie between largest concordant groups (e.g., 2-segment or 2-vs-2 split)
    conflicting = tuple(
        sorted(
            segments[i]
            for i in range(n_seg)
            if bool(np.any(conflict_mask[i, :]))
        )
    )
    return concordance_groups, (), conflicting


def build_assembly_conflict_matrix(
    assembly: str,
    segments: tuple[str, ...],
    screening_pairs: list[PairwiseScreeningResult],
    split_conflicts: list[PairwiseSplitConflict],
    phylogeny_config: PhylogenyConfig,
) -> AssemblyConflictMatrix:
    """Build the symmetric KxK conflict matrix for a single assembly.

    Parameters
    ----------
    assembly : str
        Assembly identifier.
    segments : tuple[str, ...]
        Sorted tuple of segments mapped for this assembly.
    screening_pairs : list[PairwiseScreeningResult]
        Dual-metric screening evaluations belonging to ``assembly``.
    split_conflicts : list[PairwiseSplitConflict]
        Bootstrap split conflict evaluations belonging to ``assembly``.
    phylogeny_config : PhylogenyConfig
        Active phylogenetic stringency profile and divergence noise floor.

    Returns
    -------
    AssemblyConflictMatrix
        Populated KxK conflict matrices and backbone/discordant partitioning.
    """
    k_seg = len(segments)
    seg_to_idx = {seg: idx for idx, seg in enumerate(segments)}

    ufboot_mat = np.zeros((k_seg, k_seg), dtype=np.float64)
    div_mat = np.zeros((k_seg, k_seg), dtype=np.float64)
    knn_mat = np.ones((k_seg, k_seg), dtype=np.float64)
    spearman_mat = np.ones((k_seg, k_seg), dtype=np.float64)
    confirmed_mask = np.zeros((k_seg, k_seg), dtype=bool)
    candidate_mask = np.zeros((k_seg, k_seg), dtype=bool)

    screening_lookup: dict[tuple[int, int], PairwiseScreeningResult] = {}
    for res in screening_pairs:
        idx_i = seg_to_idx.get(res.segment_i)
        idx_j = seg_to_idx.get(res.segment_j)
        if idx_i is None or idx_j is None or idx_i == idx_j:
            continue

        div_mat[idx_i, idx_j] = res.patristic_divergence
        div_mat[idx_j, idx_i] = res.patristic_divergence
        knn_mat[idx_i, idx_j] = res.knn_overlap
        knn_mat[idx_j, idx_i] = res.knn_overlap
        spearman_mat[idx_i, idx_j] = res.spearman_rho
        spearman_mat[idx_j, idx_i] = res.spearman_rho

        key = (min(idx_i, idx_j), max(idx_i, idx_j))
        screening_lookup[key] = res

    reassort_min_uf = phylogeny_config.profile.reassortant_min_ufboot
    candidate_min_uf = phylogeny_config.candidate_min_ufboot
    min_div = phylogeny_config.min_patristic_divergence

    for conflict in split_conflicts:
        idx_i = seg_to_idx.get(conflict.segment_i)
        idx_j = seg_to_idx.get(conflict.segment_j)
        if idx_i is None or idx_j is None or idx_i == idx_j:
            continue

        ufboot_mat[idx_i, idx_j] = conflict.ufboot_support
        ufboot_mat[idx_j, idx_i] = conflict.ufboot_support

        pair_div = float(div_mat[idx_i, idx_j])
        passes_uf = conflict.ufboot_support >= (reassort_min_uf - 1e-9)
        passes_div = pair_div >= (min_div - 1e-12)

        if passes_uf and passes_div:
            confirmed_mask[idx_i, idx_j] = True
            confirmed_mask[idx_j, idx_i] = True
            candidate_mask[idx_i, idx_j] = True
            candidate_mask[idx_j, idx_i] = True
        elif conflict.ufboot_support >= (candidate_min_uf - 1e-9):
            candidate_mask[idx_i, idx_j] = True
            candidate_mask[idx_j, idx_i] = True

    # Flag screening-only candidates that exceed the patristic divergence floor
    for (idx_i, idx_j), res in screening_lookup.items():
        if res.is_candidate and res.patristic_divergence >= (min_div - 1e-12):
            candidate_mask[idx_i, idx_j] = True
            candidate_mask[idx_j, idx_i] = True

    concordance_groups, backbone, discordant = partition_backbone_and_discordant(
        segments=segments,
        conflict_mask=confirmed_mask,
    )

    return AssemblyConflictMatrix(
        assembly=assembly,
        segments=segments,
        ufboot_matrix=ufboot_mat,
        divergence_matrix=div_mat,
        knn_matrix=knn_mat,
        spearman_matrix=spearman_mat,
        confirmed_conflict_mask=confirmed_mask,
        candidate_conflict_mask=candidate_mask,
        concordance_groups=concordance_groups,
        backbone_segments=backbone,
        discordant_segments=discordant,
    )


def build_all_conflict_matrices(
    metadata_index: MetadataIndex,
    screening_summary: ScreeningSummary,
    split_summary: SplitConfirmationSummary,
    phylogeny_config: PhylogenyConfig,
    progress: bool = False,
    stage_position: tuple[int, int] | None = None,
) -> dict[str, AssemblyConflictMatrix]:
    """Build KxK conflict matrices for all retained assemblies in the dataset.

    Parameters
    ----------
    metadata_index : MetadataIndex
        Indexed sequence-to-assembly metadata.
    screening_summary : ScreeningSummary
        Dual-metric (k-NN and Spearman) screening results.
    split_summary : SplitConfirmationSummary
        Bootstrap split incompatibility results.
    phylogeny_config : PhylogenyConfig
        Active stringency profile and patristic divergence floor.
    progress : bool, optional
        Whether to render a live progress bar (default is ``False``).
    stage_position : tuple[int, int] or None, optional
        ``(stage_index, stage_count)`` prefix for the progress bar.

    Returns
    -------
    dict[str, AssemblyConflictMatrix]
        Mapping from ``assembly_id`` to its ``AssemblyConflictMatrix``.
    """
    screening_by_asm: dict[str, list[PairwiseScreeningResult]] = {}
    for res in screening_summary.pair_results:
        screening_by_asm.setdefault(res.assembly, []).append(res)

    splits_by_asm: dict[str, list[PairwiseSplitConflict]] = {}
    for conflict in split_summary.pair_conflicts:
        splits_by_asm.setdefault(conflict.assembly, []).append(conflict)

    matrices: dict[str, AssemblyConflictMatrix] = {}
    for assembly_id in iter_with_progress(
        metadata_index.assemblies,
        label="Conflict matrices",
        enabled=progress,
        stage_position=stage_position,
    ):
        mapped_segs = tuple(sorted(metadata_index.assembly_to_tips[assembly_id].keys()))
        matrices[assembly_id] = build_assembly_conflict_matrix(
            assembly=assembly_id,
            segments=mapped_segs,
            screening_pairs=screening_by_asm.get(assembly_id, []),
            split_conflicts=splits_by_asm.get(assembly_id, []),
            phylogeny_config=phylogeny_config,
        )

    return matrices