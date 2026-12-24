"""Patristic distance computation and dual-metric (k-NN + Spearman) screening."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations

import numpy as np
import treeswift
from scipy.stats import rankdata

from reassortment_detector.config import ScreeningConfig
from reassortment_detector.io.metadata import MetadataIndex
from reassortment_detector.io.trees import SegmentTrees
from reassortment_detector.parallel import (
    clear_worker_state,
    flatten,
    get_worker_state,
    map_tasks,
    set_worker_state,
)


@dataclass(frozen=True)
class SegmentDistanceMatrix:
    """Symmetric unrooted patristic distance matrix in tip (centroid) space.

    Parameters
    ----------
    segment : str
        Viral segment identifier.
    tip_labels : tuple[str, ...]
        Ordered tuple of reconciled tree tip labels corresponding to matrix axes.
    tip_to_index : dict[str, int]
        Lookup mapping each centroid tip label to its row/column index.
    matrix : np.ndarray
        Square symmetric float64 array of shape ``(n_tips, n_tips)`` containing
        pairwise patristic distances.
    """

    segment: str
    tip_labels: tuple[str, ...]
    tip_to_index: dict[str, int]
    matrix: np.ndarray


@dataclass(frozen=True)
class PairwiseScreeningResult:
    """Dual-metric screening outcome for one assembly across a pair of segments.

    Parameters
    ----------
    assembly : str
        Assembly identifier evaluated across ``segment_i`` and ``segment_j``.
    segment_i : str
        First segment in the comparison pair.
    segment_j : str
        Second segment in the comparison pair.
    knn_overlap : float
        Jaccard similarity between tie-inclusive k-nearest neighbor sets in
        ``segment_i`` and ``segment_j`` (range ``[0.0, 1.0]``).
    spearman_rho : float
        Spearman rank correlation between the assembly's patristic distance
        vectors in ``segment_i`` and ``segment_j`` (range ``[-1.0, 1.0]``).
    patristic_divergence : float
        Maximum cross-segment mean patristic distance to the opposite segment's
        k-nearest neighbors, capturing the evolutionary magnitude of any shift.
    knn_flagged : bool
        ``True`` if ``knn_overlap`` is strictly below ``knn_overlap_threshold``.
    spearman_flagged : bool
        ``True`` if ``spearman_rho`` is strictly below ``spearman_threshold``.
        Reported for every observation, but it only enters ``is_candidate``
        under the ``knn_or_spearman`` candidate rule.
    is_candidate : bool
        ``True`` if ``knn_flagged`` is ``True`` (candidate rule ``knn_only``),
        or if either flag is ``True`` (rule ``knn_or_spearman``).
    shared_assemblies_count : int
        Number of assemblies present in both segments for this comparison.
    """

    assembly: str
    segment_i: str
    segment_j: str
    knn_overlap: float
    spearman_rho: float
    patristic_divergence: float
    knn_flagged: bool
    spearman_flagged: bool
    is_candidate: bool
    shared_assemblies_count: int


@dataclass(frozen=True)
class ScreeningSummary:
    """Aggregated screening results across all segment pairs.

    Parameters
    ----------
    pair_results : list[PairwiseScreeningResult]
        All assembly-level pairwise segment evaluations.
    candidate_pairs : list[PairwiseScreeningResult]
        Subset of ``pair_results`` where ``is_candidate`` is ``True``.
    candidate_assemblies : tuple[str, ...]
        Sorted tuple of unique assembly IDs flagged in at least one segment pair.
    segment_matrices : dict[str, SegmentDistanceMatrix]
        Precomputed tip-space patristic distance matrices keyed by segment.
    """

    pair_results: list[PairwiseScreeningResult]
    candidate_pairs: list[PairwiseScreeningResult]
    candidate_assemblies: tuple[str, ...]
    segment_matrices: dict[str, SegmentDistanceMatrix]


def compute_patristic_matrix(segment_trees: SegmentTrees) -> SegmentDistanceMatrix:
    """Compute an unrooted pairwise patristic distance matrix from a consensus tree.

    Parameters
    ----------
    segment_trees : SegmentTrees
        Reconciled consensus and bootstrap trees for a single segment.

    Returns
    -------
    SegmentDistanceMatrix
        Dense symmetric patristic distance matrix indexed by reconciled tip labels.
    """
    tip_labels = segment_trees.tip_labels
    n_tips = len(tip_labels)
    tip_to_index = {label: idx for idx, label in enumerate(tip_labels)}
    matrix = np.zeros((n_tips, n_tips), dtype=np.float64)

    if n_tips <= 1:
        return SegmentDistanceMatrix(
            segment=segment_trees.segment,
            tip_labels=tip_labels,
            tip_to_index=tip_to_index,
            matrix=matrix,
        )

    _fill_patristic_matrix(
        tree=segment_trees.contree,
        tip_to_index=tip_to_index,
        matrix=matrix,
    )

    return SegmentDistanceMatrix(
        segment=segment_trees.segment,
        tip_labels=tip_labels,
        tip_to_index=tip_to_index,
        matrix=matrix,
    )


def _fill_patristic_matrix(
    tree: treeswift.Tree,
    tip_to_index: dict[str, int],
    matrix: np.ndarray,
) -> None:
    """Fill a dense patristic distance matrix from a tree, in place.

    Walks the tree once in postorder. At every internal node, the leaves below
    each child form disjoint blocks, and the distance between two leaves whose
    paths first meet at that node is the sum of their distances up to it; each
    cross-block product is written as one vectorized outer sum. This visits every
    leaf pair exactly once and is mathematically identical to summing branch
    lengths along each path.

    The previous implementation delegated to ``treeswift``'s ``distance_matrix``,
    which materializes an ``n``-squared dict of dicts: 74 million Python floats
    for an 8,600-tip segment, exhausting memory before the analysis begins.

    Parameters
    ----------
    tree : treeswift.Tree
        Tree with reconciled leaf labels. Polytomies are handled naturally.
    tip_to_index : dict[str, int]
        Mapping from leaf label to matrix row/column index.
    matrix : np.ndarray
        Pre-allocated ``(n_tips, n_tips)`` ``float64`` array, zero-filled.
    """
    # Per node: the matrix indices of the leaves below it, and each leaf's
    # accumulated distance up to that node.
    blocks: dict[int, tuple[np.ndarray, np.ndarray]] = {}

    for node in tree.traverse_postorder():
        if node.is_leaf():
            label = str(node.label or "").strip()
            index = tip_to_index.get(label)
            if index is None:
                # Tips absent from the metadata contribute no distances.
                blocks[id(node)] = (
                    np.zeros(0, dtype=np.intp),
                    np.zeros(0, dtype=np.float64),
                )
            else:
                blocks[id(node)] = (
                    np.array([index], dtype=np.intp),
                    np.zeros(1, dtype=np.float64),
                )
            continue

        child_blocks: list[tuple[np.ndarray, np.ndarray]] = []
        for child in node.children:
            child_indices, child_distances = blocks.pop(id(child))
            if child_indices.size == 0:
                continue
            edge_length = child.edge_length or 0.0
            child_blocks.append((child_indices, child_distances + edge_length))

        for first in range(len(child_blocks)):
            indices_a, distances_a = child_blocks[first]
            for second in range(first + 1, len(child_blocks)):
                indices_b, distances_b = child_blocks[second]
                pair_distances = distances_a[:, None] + distances_b[None, :]
                matrix[np.ix_(indices_a, indices_b)] = pair_distances
                matrix[np.ix_(indices_b, indices_a)] = pair_distances.T

        if child_blocks:
            blocks[id(node)] = (
                np.concatenate([block[0] for block in child_blocks]),
                np.concatenate([block[1] for block in child_blocks]),
            )
        else:
            blocks[id(node)] = (
                np.zeros(0, dtype=np.intp),
                np.zeros(0, dtype=np.float64),
            )


def compute_knn_overlap(
    dist_i: np.ndarray,
    dist_j: np.ndarray,
    k: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute tie-inclusive k-NN Jaccard overlap and cross-segment divergence.

    For each assembly ``a``, the neighborhood in a segment includes all other
    assemblies ``b != a`` with patristic distance less than or equal to the
    ``k``-th smallest distance. Including distance ties prevents arbitrary
    index-based truncation when multiple assemblies share the same >99% centroid
    (effective distance ``0.0``).

    Parameters
    ----------
    dist_i : np.ndarray
        Square assembly patristic distance matrix for segment ``i`` of shape
        ``(n_assemblies, n_assemblies)``.
    dist_j : np.ndarray
        Square assembly patristic distance matrix for segment ``j`` of shape
        ``(n_assemblies, n_assemblies)``.
    k : int
        Target number of nearest neighbors. Automatically capped at
        ``n_assemblies - 1``.

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        ``(knn_overlaps, patristic_divergences)``, each a 1D float64 array of
        shape ``(n_assemblies,)``.

    Raises
    ------
    ValueError
        If distance matrices have incompatible shapes or ``k < 1``.
    """
    if dist_i.shape != dist_j.shape or dist_i.ndim != 2 or dist_i.shape[0] != dist_i.shape[1]:
        raise ValueError("dist_i and dist_j must be square matrices of identical shape.")
    if k < 1:
        raise ValueError("k must be a positive integer.")

    n_asm = dist_i.shape[0]
    overlaps = np.ones(n_asm, dtype=np.float64)
    divergences = np.zeros(n_asm, dtype=np.float64)

    if n_asm <= 1:
        return overlaps, divergences

    k_eff = min(k, n_asm - 1)
    all_indices = np.arange(n_asm)

    for idx in range(n_asm):
        other_mask = all_indices != idx
        other_indices = all_indices[other_mask]

        row_i = dist_i[idx, other_mask]
        row_j = dist_j[idx, other_mask]

        # Find k-th smallest distance threshold in each segment (0-indexed: k_eff - 1)
        thresh_i = float(np.partition(row_i, k_eff - 1)[k_eff - 1])
        thresh_j = float(np.partition(row_j, k_eff - 1)[k_eff - 1])

        nn_mask_i = row_i <= (thresh_i + 1e-12)
        nn_mask_j = row_j <= (thresh_j + 1e-12)

        union_count = int(np.count_nonzero(nn_mask_i | nn_mask_j))
        if union_count > 0:
            inter_count = int(np.count_nonzero(nn_mask_i & nn_mask_j))
            overlaps[idx] = inter_count / union_count

        # Cross-segment patristic distance to the opposite segment's nearest neighbors
        # Median prevents a single jumping neighbor from inflating bystander divergence
        nn_indices_i = other_indices[nn_mask_i]
        nn_indices_j = other_indices[nn_mask_j]
        div_i_to_j = float(np.median(dist_j[idx, nn_indices_i])) if nn_indices_i.size > 0 else 0.0
        div_j_to_i = float(np.median(dist_i[idx, nn_indices_j])) if nn_indices_j.size > 0 else 0.0
        divergences[idx] = max(div_i_to_j, div_j_to_i)

    return overlaps, divergences


def compute_spearman_correlations(
    dist_i: np.ndarray,
    dist_j: np.ndarray,
) -> np.ndarray:
    """Compute row-wise Spearman rank correlations between two distance matrices.

    For each assembly ``a``, ranks the ``n_assemblies - 1`` patristic distances
    to all other assemblies using average tie-breaking and computes the Pearson
    correlation of the resulting rank vectors. Zero-variance distance vectors
    (e.g., all assemblies collapsed into a single cluster or star polytomy)
    return ``1.0`` because no topological conflict signal exists.

    Parameters
    ----------
    dist_i : np.ndarray
        Square assembly patristic distance matrix for segment ``i`` of shape
        ``(n_assemblies, n_assemblies)``.
    dist_j : np.ndarray
        Square assembly patristic distance matrix for segment ``j`` of shape
        ``(n_assemblies, n_assemblies)``.

    Returns
    -------
    np.ndarray
        1D float64 array of Spearman correlation coefficients of shape
        ``(n_assemblies,)``.

    Raises
    ------
    ValueError
        If distance matrices do not have identical square shapes.
    """
    if dist_i.shape != dist_j.shape or dist_i.ndim != 2 or dist_i.shape[0] != dist_i.shape[1]:
        raise ValueError("dist_i and dist_j must be square matrices of identical shape.")

    n_asm = dist_i.shape[0]
    rhos = np.ones(n_asm, dtype=np.float64)

    if n_asm <= 2:
        return rhos

    all_indices = np.arange(n_asm)

    for idx in range(n_asm):
        other_mask = all_indices != idx
        vec_i = dist_i[idx, other_mask]
        vec_j = dist_j[idx, other_mask]

        ranks_i = rankdata(vec_i, method="average")
        ranks_j = rankdata(vec_j, method="average")

        centered_i = ranks_i - np.mean(ranks_i)
        centered_j = ranks_j - np.mean(ranks_j)

        norm_i = float(np.linalg.norm(centered_i))
        norm_j = float(np.linalg.norm(centered_j))

        if norm_i == 0.0 or norm_j == 0.0:
            rhos[idx] = 1.0
        else:
            rho = float(np.dot(centered_i, centered_j) / (norm_i * norm_j))
            rhos[idx] = float(np.clip(rho, -1.0, 1.0))

    return rhos


@dataclass(frozen=True)
class ScreeningUnitClasses:
    """Assemblies shared by two segments, collapsed onto distinct tip pairs.

    Assemblies that map to the same tip in both segments have identical
    patristic distance vectors in both segments, so every screening metric is
    identical for all of them. Collapsing them onto one representative with a
    multiplicity weight turns an ``n_assemblies`` squared problem into an
    ``n_classes`` squared one (roughly 124,000 to 13,000 on influenza-scale
    input) while reproducing the per-assembly metrics exactly.

    Parameters
    ----------
    shared_assemblies : list[str]
        Assemblies present in both segments, in metadata index order.
    class_of_assembly : np.ndarray
        ``int64`` array mapping each position in ``shared_assemblies`` to its
        unit class index.
    weights : np.ndarray
        ``int64`` array of assembly counts per unit class.
    tip_positions_i : np.ndarray
        ``intp`` array of each class's tip row index in the first segment's
        patristic matrix.
    tip_positions_j : np.ndarray
        ``intp`` array of each class's tip row index in the second segment's
        patristic matrix.
    """

    shared_assemblies: list[str]
    class_of_assembly: np.ndarray
    weights: np.ndarray
    tip_positions_i: np.ndarray
    tip_positions_j: np.ndarray

    @property
    def n_classes(self) -> int:
        """Number of distinct unit classes.

        Returns
        -------
        int
            Class count.
        """
        return int(self.weights.size)

    @property
    def n_assemblies(self) -> int:
        """Number of shared assemblies represented by the classes.

        Returns
        -------
        int
            Assembly count.
        """
        return len(self.shared_assemblies)


def build_screening_classes(
    segment_i: str,
    segment_j: str,
    matrix_i: SegmentDistanceMatrix,
    matrix_j: SegmentDistanceMatrix,
    metadata_index: MetadataIndex,
) -> ScreeningUnitClasses | None:
    """Collapse the assemblies shared by two segments onto distinct tip pairs.

    Parameters
    ----------
    segment_i : str
        First segment name.
    segment_j : str
        Second segment name.
    matrix_i : SegmentDistanceMatrix
        Tip-space patristic distance matrix for ``segment_i``.
    matrix_j : SegmentDistanceMatrix
        Tip-space patristic distance matrix for ``segment_j``.
    metadata_index : MetadataIndex
        Indexed sequence-to-assembly metadata.

    Returns
    -------
    ScreeningUnitClasses or None
        Collapsed representation, or ``None`` if fewer than 3 assemblies are
        shared by the two segments.
    """
    shared_assemblies: list[str] = []
    class_of_assembly: list[int] = []
    key_to_class: dict[tuple[int, int], int] = {}
    weights: list[int] = []
    positions_i: list[int] = []
    positions_j: list[int] = []

    for assembly_id in metadata_index.assemblies:
        seg_map = metadata_index.assembly_to_tips.get(assembly_id, {})
        tip_i = seg_map.get(segment_i)
        tip_j = seg_map.get(segment_j)
        if tip_i is None or tip_j is None:
            continue

        mat_idx_i = matrix_i.tip_to_index.get(tip_i)
        mat_idx_j = matrix_j.tip_to_index.get(tip_j)
        if mat_idx_i is None or mat_idx_j is None:
            continue

        shared_assemblies.append(assembly_id)
        key = (mat_idx_i, mat_idx_j)
        class_idx = key_to_class.get(key)
        if class_idx is None:
            class_idx = len(weights)
            key_to_class[key] = class_idx
            weights.append(0)
            positions_i.append(mat_idx_i)
            positions_j.append(mat_idx_j)
        weights[class_idx] += 1
        class_of_assembly.append(class_idx)

    if len(shared_assemblies) < 3:
        return None

    return ScreeningUnitClasses(
        shared_assemblies=shared_assemblies,
        class_of_assembly=np.asarray(class_of_assembly, dtype=np.int64),
        weights=np.asarray(weights, dtype=np.int64),
        tip_positions_i=np.asarray(positions_i, dtype=np.intp),
        tip_positions_j=np.asarray(positions_j, dtype=np.intp),
    )


def _weighted_kth_smallest(
    values: np.ndarray,
    weights: np.ndarray,
    k: int,
) -> float:
    """Return the ``k``-th smallest value of a weighted multiset (1-based).

    Equivalent to ``np.partition(expanded, k - 1)[k - 1]`` where ``expanded``
    repeats each value ``weights`` times.

    Parameters
    ----------
    values : np.ndarray
        Distinct per-class values.
    weights : np.ndarray
        Multiplicity of each value; zero-weight entries are ignored.
    k : int
        One-based rank to select.

    Returns
    -------
    float
        The ``k``-th smallest value.
    """
    order = np.argsort(values, kind="stable")
    sorted_values = values[order]
    cumulative = np.cumsum(weights[order])
    position = int(np.searchsorted(cumulative, k, side="left"))
    position = min(position, sorted_values.size - 1)
    return float(sorted_values[position])


def _weighted_median(values: np.ndarray, weights: np.ndarray) -> float:
    """Return the median of a weighted multiset, matching ``numpy.median``.

    For an even total weight the result is the mean of the two central values,
    exactly as ``numpy.median`` averages the two central elements.

    Parameters
    ----------
    values : np.ndarray
        Per-class values.
    weights : np.ndarray
        Multiplicity of each value; zero-weight entries are ignored.

    Returns
    -------
    float
        Weighted median, or ``0.0`` when the total weight is zero.
    """
    total = int(weights.sum())
    if total <= 0:
        return 0.0

    order = np.argsort(values, kind="stable")
    sorted_values = values[order]
    cumulative = np.cumsum(weights[order])

    if total % 2 == 1:
        pos = int(np.searchsorted(cumulative, (total + 1) // 2, side="left"))
        return float(sorted_values[min(pos, sorted_values.size - 1)])

    lower_pos = int(np.searchsorted(cumulative, total // 2, side="left"))
    upper_pos = int(np.searchsorted(cumulative, total // 2 + 1, side="left"))
    lower = float(sorted_values[min(lower_pos, sorted_values.size - 1)])
    upper = float(sorted_values[min(upper_pos, sorted_values.size - 1)])
    return (lower + upper) / 2.0


def _weighted_average_ranks(
    values: np.ndarray,
    weights: np.ndarray,
) -> np.ndarray:
    """Compute tie-averaged ranks of a weighted multiset, per distinct value.

    Equivalent to ``scipy.stats.rankdata(expanded, method="average")`` evaluated
    at each class's value, where ``expanded`` repeats each value ``weights``
    times: every member of a tie group receives the group's mean rank.

    Parameters
    ----------
    values : np.ndarray
        Per-class values.
    weights : np.ndarray
        Multiplicity of each value.

    Returns
    -------
    np.ndarray
        ``float64`` array of the average rank assigned to each class.
    """
    unique_values, inverse = np.unique(values, return_inverse=True)
    group_weight = np.bincount(
        inverse, weights=weights.astype(np.float64), minlength=unique_values.size
    )
    cumulative = np.cumsum(group_weight)
    start_before = cumulative - group_weight
    group_rank = start_before + (group_weight + 1.0) / 2.0
    return group_rank[inverse]


def _ranks_from_sorted_order(
    values: np.ndarray,
    weights: np.ndarray,
    order: np.ndarray,
) -> np.ndarray:
    """Compute weighted tie-averaged ranks reusing a precomputed sort order.

    Identical in result to :func:`_weighted_average_ranks`, but takes the sorted
    order as an argument so that one ``argsort`` per distance row serves the
    neighbourhood threshold and the ranks instead of sorting the row twice.

    Parameters
    ----------
    values : np.ndarray
        Per-class values.
    weights : np.ndarray
        Multiplicity of each value.
    order : np.ndarray
        Indices that sort ``values`` ascending.

    Returns
    -------
    np.ndarray
        ``float64`` array of the average rank assigned to each class.
    """
    sorted_values = values[order]
    sorted_weights = weights[order].astype(np.float64)

    starts_group = np.empty(sorted_values.size, dtype=bool)
    starts_group[0] = True
    np.not_equal(sorted_values[1:], sorted_values[:-1], out=starts_group[1:])

    group_of = np.cumsum(starts_group) - 1
    group_weight = np.bincount(group_of, weights=sorted_weights)
    cumulative = np.cumsum(group_weight)
    group_rank = (cumulative - group_weight) + (group_weight + 1.0) / 2.0

    ranks = np.empty(sorted_values.size, dtype=np.float64)
    ranks[order] = group_rank[group_of]
    return ranks


def _kth_smallest_from_sorted_order(
    values: np.ndarray,
    weights: np.ndarray,
    order: np.ndarray,
    k: int,
) -> float:
    """Return the weighted ``k``-th smallest value given a precomputed sort order.

    Parameters
    ----------
    values : np.ndarray
        Per-class values.
    weights : np.ndarray
        Multiplicity of each value.
    order : np.ndarray
        Indices that sort ``values`` ascending.
    k : int
        One-based rank to select.

    Returns
    -------
    float
        The ``k``-th smallest value of the expanded multiset.
    """
    cumulative = np.cumsum(weights[order])
    position = int(np.searchsorted(cumulative, k, side="left"))
    position = min(position, order.size - 1)
    return float(values[order[position]])


def compute_class_screening_metrics(
    matrix_i: np.ndarray,
    matrix_j: np.ndarray,
    classes: ScreeningUnitClasses,
    k: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute k-NN overlap, divergence, and Spearman rho per unit class.

    Each class's distance vector is the full per-assembly vector with duplicates
    collapsed into weights, so neighbourhood thresholds, Jaccard counts, medians,
    and tie-averaged ranks are all evaluated on the original assembly multiset.

    Parameters
    ----------
    matrix_i : np.ndarray
        Tip-space patristic distance matrix of the first segment.
    matrix_j : np.ndarray
        Tip-space patristic distance matrix of the second segment.
    classes : ScreeningUnitClasses
        Collapsed shared-assembly representation.
    k : int
        Target number of nearest neighbours.

    Returns
    -------
    tuple[np.ndarray, np.ndarray, np.ndarray]
        ``(knn_overlaps, patristic_divergences, spearman_rhos)``, each a
        ``float64`` array with one entry per unit class.

    Raises
    ------
    ValueError
        If ``k`` is not a positive integer.
    """
    if k < 1:
        raise ValueError("k must be a positive integer.")

    n_classes = classes.n_classes
    n_asm = classes.n_assemblies
    overlaps = np.ones(n_classes, dtype=np.float64)
    divergences = np.zeros(n_classes, dtype=np.float64)
    rhos = np.ones(n_classes, dtype=np.float64)

    if n_asm <= 1:
        return overlaps, divergences, rhos

    k_eff = min(k, n_asm - 1)
    weights = classes.weights
    columns_i = classes.tip_positions_i
    columns_j = classes.tip_positions_j

    for class_idx in range(n_classes):
        # Gather this class's distance row on demand: materializing the full
        # class-by-class matrix would cost gigabytes on large segment pairs.
        row_i = matrix_i[columns_i[class_idx]][columns_i]
        row_j = matrix_j[columns_j[class_idx]][columns_j]

        # Exclude the assembly itself, but keep the other members of its class.
        effective = weights.copy()
        effective[class_idx] -= 1

        # One sort per row serves both the neighbourhood threshold and the ranks.
        order_i = np.argsort(row_i, kind="stable")
        order_j = np.argsort(row_j, kind="stable")

        thresh_i = _kth_smallest_from_sorted_order(row_i, effective, order_i, k_eff)
        thresh_j = _kth_smallest_from_sorted_order(row_j, effective, order_j, k_eff)

        nn_i = row_i <= (thresh_i + 1e-12)
        nn_j = row_j <= (thresh_j + 1e-12)

        union_weight = int(effective[nn_i | nn_j].sum())
        if union_weight > 0:
            inter_weight = int(effective[nn_i & nn_j].sum())
            overlaps[class_idx] = inter_weight / union_weight

        # The medians run over the k-nearest neighbourhoods only, which are small
        # enough that sorting them directly costs less than reusing a full order.
        div_i_to_j = _weighted_median(row_j[nn_i], effective[nn_i])
        div_j_to_i = _weighted_median(row_i[nn_j], effective[nn_j])
        divergences[class_idx] = max(div_i_to_j, div_j_to_i)

        if n_asm > 2:
            rhos[class_idx] = _weighted_spearman(
                row_i=row_i,
                row_j=row_j,
                weights=effective,
                order_i=order_i,
                order_j=order_j,
            )

    return overlaps, divergences, rhos


def _weighted_spearman(
    row_i: np.ndarray,
    row_j: np.ndarray,
    weights: np.ndarray,
    order_i: np.ndarray,
    order_j: np.ndarray,
) -> float:
    """Compute the Spearman rank correlation of two weighted distance vectors.

    Parameters
    ----------
    row_i : np.ndarray
        Per-class distances in the first segment.
    row_j : np.ndarray
        Per-class distances in the second segment.
    weights : np.ndarray
        Assembly multiplicity of each class, excluding the focal assembly.
    order_i : np.ndarray
        Indices that sort ``row_i`` ascending.
    order_j : np.ndarray
        Indices that sort ``row_j`` ascending.

    Returns
    -------
    float
        Spearman rho clipped to ``[-1.0, 1.0]``; ``1.0`` when either rank vector
        has zero variance.
    """
    total = float(weights.sum())
    if total <= 0.0:
        return 1.0

    weight_f = weights.astype(np.float64)
    ranks_i = _ranks_from_sorted_order(row_i, weights, order_i)
    ranks_j = _ranks_from_sorted_order(row_j, weights, order_j)

    # Reductions use np.sum rather than np.dot deliberately: np.dot dispatches to
    # BLAS, whose worker threads make fork() unsafe, and this stage runs inside
    # forked workers. np.sum is a plain ufunc reduction with no thread pool.
    centered_i = ranks_i - float(np.sum(weight_f * ranks_i) / total)
    centered_j = ranks_j - float(np.sum(weight_f * ranks_j) / total)

    norm_i = float(np.sqrt(np.sum(weight_f * centered_i * centered_i)))
    norm_j = float(np.sqrt(np.sum(weight_f * centered_j * centered_j)))

    if norm_i == 0.0 or norm_j == 0.0:
        return 1.0

    rho = float(np.sum(weight_f * centered_i * centered_j) / (norm_i * norm_j))
    return float(np.clip(rho, -1.0, 1.0))


def screen_segment_pair(
    segment_i: str,
    segment_j: str,
    matrix_i: SegmentDistanceMatrix,
    matrix_j: SegmentDistanceMatrix,
    metadata_index: MetadataIndex,
    screening_config: ScreeningConfig,
) -> list[PairwiseScreeningResult]:
    """Evaluate k-NN overlap and Spearman correlation for a pair of segments.

    Projects tip-space patristic distance matrices into the shared assembly
    space without duplicating tree tips. Assemblies sharing the same centroid
    in a segment automatically receive an effective distance of ``0.0``.

    Parameters
    ----------
    segment_i : str
        First segment name.
    segment_j : str
        Second segment name.
    matrix_i : SegmentDistanceMatrix
        Tip-space patristic distance matrix for ``segment_i``.
    matrix_j : SegmentDistanceMatrix
        Tip-space patristic distance matrix for ``segment_j``.
    metadata_index : MetadataIndex
        Bidirectional assembly-to-tip index.
    screening_config : ScreeningConfig
        Threshold configuration for k-NN and Spearman screening.

    Returns
    -------
    list[PairwiseScreeningResult]
        Screening metrics for every assembly present in both segments. Returns
        an empty list if fewer than 3 shared assemblies are available.
    """
    classes = build_screening_classes(
        segment_i=segment_i,
        segment_j=segment_j,
        matrix_i=matrix_i,
        matrix_j=matrix_j,
        metadata_index=metadata_index,
    )
    if classes is None:
        return []

    n_shared = classes.n_assemblies

    knn_overlaps, divergences, spearman_rhos = compute_class_screening_metrics(
        matrix_i=matrix_i.matrix,
        matrix_j=matrix_j.matrix,
        classes=classes,
        k=screening_config.knn_k,
    )

    results: list[PairwiseScreeningResult] = []
    for pos, assembly_id in enumerate(classes.shared_assemblies):
        class_idx = int(classes.class_of_assembly[pos])
        knn_val = float(knn_overlaps[class_idx])
        rho_val = float(spearman_rhos[class_idx])
        div_val = float(divergences[class_idx])

        knn_flag = knn_val < screening_config.knn_overlap_threshold
        spearman_flag = rho_val < screening_config.spearman_threshold
        if screening_config.candidate_rule == "knn_or_spearman":
            candidate = knn_flag or spearman_flag
        else:
            candidate = knn_flag

        results.append(
            PairwiseScreeningResult(
                assembly=assembly_id,
                segment_i=segment_i,
                segment_j=segment_j,
                knn_overlap=knn_val,
                spearman_rho=rho_val,
                patristic_divergence=div_val,
                knn_flagged=knn_flag,
                spearman_flagged=spearman_flag,
                is_candidate=candidate,
                shared_assemblies_count=n_shared,
            )
        )

    return results


def _screen_pair_task(task: tuple[str, str]) -> list[PairwiseScreeningResult]:
    """Screen one segment pair using state inherited by the worker process.

    Defined at module level so it can be dispatched to worker processes. The
    patristic matrices are shared copy-on-write at fork time, so only the pair
    names are pickled.

    Parameters
    ----------
    task : tuple[str, str]
        ``(segment_i, segment_j)``.

    Returns
    -------
    list[PairwiseScreeningResult]
        Screening evaluations for that segment pair.
    """
    segment_i, segment_j = task
    state = get_worker_state("screening")
    return screen_segment_pair(
        segment_i=segment_i,
        segment_j=segment_j,
        matrix_i=state["segment_matrices"][segment_i],
        matrix_j=state["segment_matrices"][segment_j],
        metadata_index=state["metadata_index"],
        screening_config=state["screening_config"],
    )


def _patristic_task(segment: str) -> SegmentDistanceMatrix:
    """Compute one segment's patristic matrix in a worker process.

    Parameters
    ----------
    segment : str
        Segment name.

    Returns
    -------
    SegmentDistanceMatrix
        Tip-space patristic distance matrix.
    """
    return compute_patristic_matrix(get_worker_state("segment_trees")[segment])


def run_dual_metric_screening(
    metadata_index: MetadataIndex,
    segment_trees: dict[str, SegmentTrees],
    screening_config: ScreeningConfig | None = None,
    jobs: int = 1,
    progress: bool = False,
    stage_position: tuple[int, int] | None = None,
) -> ScreeningSummary:
    """Run dual-metric (k-NN + Spearman) screening across all segment pairs.

    Parameters
    ----------
    metadata_index : MetadataIndex
        Indexed sequence-to-assembly metadata.
    segment_trees : dict[str, SegmentTrees]
        Reconciled consensus and bootstrap trees keyed by segment name.
    screening_config : ScreeningConfig, optional
        Screening threshold parameters. Uses default values if omitted.
    jobs : int, optional
        Number of worker processes used for patristic matrix construction and
        segment-pair screening, both of which are independent per unit of work
        (default is ``1``).
    progress : bool, optional
        Whether to render live progress bars (default is ``False``).
    stage_position : tuple[int, int] or None, optional
        ``(stage_index, stage_count)`` prefix for the progress bars.

    Returns
    -------
    ScreeningSummary
        Complete screening evaluations, flagged candidate pairs, unique candidate
        assemblies, and precomputed segment patristic matrices.
    """
    cfg = screening_config or ScreeningConfig()
    available_segments = sorted(
        seg for seg in segment_trees if seg in metadata_index.tip_to_assemblies
    )

    set_worker_state(segment_trees=segment_trees)
    segment_matrices = {
        matrix.segment: matrix
        for matrix in map_tasks(
            _patristic_task,
            available_segments,
            jobs=jobs,
            label="Patristic matrices",
            progress=progress,
            stage_position=stage_position,
            detail_fn=str,
        )
    }

    pair_tasks = list(combinations(available_segments, 2))
    set_worker_state(
        screening={
            "segment_matrices": segment_matrices,
            "metadata_index": metadata_index,
            "screening_config": cfg,
        }
    )

    try:
        all_results: list[PairwiseScreeningResult] = flatten(
            map_tasks(
                _screen_pair_task,
                pair_tasks,
                jobs=jobs,
                label="Dual-metric screening",
                progress=progress,
                stage_position=stage_position,
                detail_fn=lambda task: f"{task[0]}/{task[1]}",
            )
        )
    finally:
        clear_worker_state()

    candidate_pairs = [res for res in all_results if res.is_candidate]
    candidate_assemblies = tuple(sorted({res.assembly for res in candidate_pairs}))

    return ScreeningSummary(
        pair_results=all_results,
        candidate_pairs=candidate_pairs,
        candidate_assemblies=candidate_assemblies,
        segment_matrices=segment_matrices,
    )