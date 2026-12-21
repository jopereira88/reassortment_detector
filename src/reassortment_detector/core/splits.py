"""Bootstrap split extraction and topological incongruence detection."""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass
from itertools import combinations

import numpy as np
import treeswift

from reassortment_detector.config import PhylogenyConfig
from reassortment_detector.core.distances import ScreeningSummary
from reassortment_detector.io.forest import BootstrapForest, iter_replicate_splits
from reassortment_detector.io.metadata import MetadataIndex
from reassortment_detector.io.trees import SegmentTrees
from reassortment_detector.parallel import (
    clear_worker_state,
    flatten,
    get_worker_state,
    map_tasks,
    set_worker_state,
)

LOGGER = logging.getLogger("reassortment_detector.splits")


@dataclass(frozen=True)
class PairwiseSplitConflict:
    """Topological split conflict evaluation for one assembly across two segments.

    Parameters
    ----------
    assembly : str
        Assembly identifier evaluated across ``segment_i`` and ``segment_j``.
    segment_i : str
        First segment in the comparison pair.
    segment_j : str
        Second segment in the comparison pair.
    ufboot_support : float
        Maximum bottleneck UFBoot support (percentage in ``[0.0, 100.0]``) among
        supported incompatible split pairs attributed to this assembly.
    split_freq_i : float
        Bootstrap frequency (percentage) of the conflicting split in ``segment_i``.
    split_freq_j : float
        Bootstrap frequency (percentage) of the conflicting split in ``segment_j``.
    conflict_set_size : int
        Cardinality of the minimum taxon set resolving the split incompatibility
        (``1`` indicates a single-assembly jump; ``>1`` indicates a clade jump).
    conflict_split_size : int
        Assemblies in the smaller of the two half-splits containing that taxon
        set, taken from the same incompatible event that supplied
        ``ufboot_support``. This is the denominator ``conflict_set_size`` needs:
        the raw cardinality grows with how densely a clade was sequenced, so a
        fixed cut on it drifts between eras, whereas the share
        ``conflict_set_size / conflict_split_size`` does not, both numerator and
        denominator growing together. See
        :mod:`reassortment_detector.core.density`.
    incompatible_pair_count : int
        Number of distinct supported incompatible split pairs attributed to
        this assembly between ``segment_i`` and ``segment_j``.
    is_supported_conflict : bool
        ``True`` if ``ufboot_support`` meets or exceeds the active profile's
        ``reassortant_min_ufboot`` threshold (e.g., 99%, 95%, or 90%).
    is_candidate_conflict : bool
        ``True`` if ``ufboot_support`` meets or exceeds ``candidate_min_ufboot``.
    """

    assembly: str
    segment_i: str
    segment_j: str
    ufboot_support: float
    split_freq_i: float
    split_freq_j: float
    conflict_set_size: int
    conflict_split_size: int
    incompatible_pair_count: int
    is_supported_conflict: bool
    is_candidate_conflict: bool


@dataclass(frozen=True)
class SplitConfirmationSummary:
    """Aggregated bootstrap split conflict results across all segment pairs.

    Parameters
    ----------
    pair_conflicts : list[PairwiseSplitConflict]
        All evaluated assembly-level pairwise split conflict records.
    confirmed_pairs : list[PairwiseSplitConflict]
        Subset of ``pair_conflicts`` with ``is_supported_conflict == True``.
    candidate_pairs : list[PairwiseSplitConflict]
        Subset of ``pair_conflicts`` with ``is_candidate_conflict == True``.
    """

    pair_conflicts: list[PairwiseSplitConflict]
    confirmed_pairs: list[PairwiseSplitConflict]
    candidate_pairs: list[PairwiseSplitConflict]


@dataclass(frozen=True)
class UnitClassIndex:
    """Assemblies shared by two segments, grouped into inseparable unit classes.

    Parameters
    ----------
    shared_assemblies : list[str]
        Assemblies present in both segments, in metadata index order. Bit and
        record ordering follows this list, matching per-assembly evaluation.
    class_weights : list[int]
        Number of assemblies in each unit class.
    class_members : list[list[int]]
        Positions in ``shared_assemblies`` belonging to each unit class.
    total_weight : int
        Total number of shared assemblies.
    n_classes : int
        Number of unit classes, i.e. the bit width of every split mask.
    tip_masks_i : list[int]
        Unit-class bitmask per tip index of the first segment.
    tip_weights_i : list[int]
        Assembly count per tip index of the first segment.
    tip_masks_j : list[int]
        Unit-class bitmask per tip index of the second segment.
    tip_weights_j : list[int]
        Assembly count per tip index of the second segment.
    """

    shared_assemblies: list[str]
    class_weights: list[int]
    class_members: list[list[int]]
    total_weight: int
    n_classes: int
    tip_masks_i: list[int]
    tip_weights_i: list[int]
    tip_masks_j: list[int]
    tip_weights_j: list[int]

    def assembly_space_mask(self, class_mask: int) -> int:
        """Expand a unit-class bitmask into an assembly-space bitmask.

        Parameters
        ----------
        class_mask : int
            Bitmask over unit classes.

        Returns
        -------
        int
            Bitmask over positions in ``shared_assemblies``.
        """
        mask = 0
        for class_idx in _iter_set_bits(class_mask):
            for asm_idx in self.class_members[class_idx]:
                mask |= 1 << asm_idx
        return mask


def extract_induced_split_frequencies(
    trees: list[treeswift.Tree],
    tip_bitmasks: dict[str, int],
    n_shared_assemblies: int,
    min_frequency: float = 0.0,
) -> dict[int, float]:
    """Extract canonical unrooted split frequencies induced on shared assemblies.

    Each tree is traversed in postorder to project tip-level bitmasks onto
    internal edges without physically pruning leaves. Trivial splits (fewer than
    2 shared assemblies on either side) are discarded, and each canonical split
    is counted at most once per bootstrap replicate.

    Parameters
    ----------
    trees : list[treeswift.Tree]
        Bootstrap replicate trees (e.g., from an IQ-TREE 3 ``.ufboot`` file).
    tip_bitmasks : dict[str, int]
        Mapping from reconciled tree tip label to an integer bitmask of the
        shared assemblies mapped to that tip.
    n_shared_assemblies : int
        Total number of shared assemblies across the compared segments.
    min_frequency : float, optional
        Minimum bootstrap support percentage (``0.0`` to ``100.0``) required to
        retain a split (default is ``0.0``).

    Returns
    -------
    dict[int, float]
        Mapping from canonical split integer bitmask to its bootstrap support
        percentage in ``[0.0, 100.0]``.
    """
    if not trees or n_shared_assemblies < 4:
        return {}

    full_mask = (1 << n_shared_assemblies) - 1
    split_counts: dict[int, int] = {}

    for tree in trees:
        tree_splits = _extract_single_tree_splits(
            tree=tree,
            tip_bitmasks=tip_bitmasks,
            full_mask=full_mask,
            n_shared=n_shared_assemblies,
        )
        for canon_split in tree_splits:
            split_counts[canon_split] = split_counts.get(canon_split, 0) + 1

    n_trees = float(len(trees))
    return {
        split_mask: (count / n_trees) * 100.0
        for split_mask, count in split_counts.items()
        if (count / n_trees) * 100.0 >= (min_frequency - 1e-9)
    }


def find_incompatible_split_quadrants(
    split_i: int,
    split_j: int,
    full_mask: int,
) -> list[int]:
    """Test two canonical splits for incompatibility and return minimum conflict sets.

    By the four-gamete condition, two bipartitions ``(X, X')`` and ``(Y, Y')``
    are topologically incompatible if and only if all four pairwise intersections
    are non-empty. The minimum-cardinality taxon sets whose removal resolves
    the conflict correspond to the intersections of smallest popcount.

    Parameters
    ----------
    split_i : int
        Canonical bitmask for a split in the first segment.
    split_j : int
        Canonical bitmask for a split in the second segment.
    full_mask : int
        Bitmask with all ``n_shared_assemblies`` bits set to ``1``.

    Returns
    -------
    list[int]
        List of non-empty intersection bitmasks achieving the minimum popcount
        if the splits are incompatible; empty list if they are compatible.
    """
    comp_i = full_mask ^ split_i
    comp_j = full_mask ^ split_j

    q11 = split_i & split_j
    if q11 == 0:
        return []
    q10 = split_i & comp_j
    if q10 == 0:
        return []
    q01 = comp_i & split_j
    if q01 == 0:
        return []
    q00 = comp_i & comp_j
    if q00 == 0:
        return []

    quadrants = (q11, q10, q01, q00)
    counts = (q11.bit_count(), q10.bit_count(), q01.bit_count(), q00.bit_count())
    min_count = min(counts)

    return [quad for quad, cnt in zip(quadrants, counts, strict=True) if cnt == min_count]


def extract_forest_split_frequencies(
    forest: BootstrapForest,
    tip_masks: list[int],
    tip_weights: list[int],
    n_units: int,
    total_weight: int,
    min_frequency: float = 0.0,
) -> dict[int, float]:
    """Extract induced split frequencies from an encoded bootstrap forest.

    Equivalent to :func:`extract_induced_split_frequencies` but reads the
    compact postorder encoding and works in *unit-class* space: each bit indexes
    a group of assemblies that share the same tip in both compared segments and
    is therefore inseparable by any split of either tree. Triviality is tested on
    the accumulated assembly counts, so the resulting frequencies are identical
    to those computed over individual assemblies.

    Parameters
    ----------
    forest : BootstrapForest
        Encoded bootstrap replicates for one segment.
    tip_masks : list[int]
        Unit-class bitmask per tip index (``0`` for tips carrying no shared unit).
    tip_weights : list[int]
        Number of shared assemblies mapped to each tip index.
    n_units : int
        Number of unit classes.
    total_weight : int
        Total number of shared assemblies.
    min_frequency : float, optional
        Minimum bootstrap support percentage required to retain a split
        (default is ``0.0``).

    Returns
    -------
    dict[int, float]
        Mapping from canonical unit-class split bitmask to support percentage.
    """
    n_replicates = forest.n_replicates
    if n_replicates == 0 or total_weight < 4:
        return {}

    full_mask = (1 << n_units) - 1
    split_counts: dict[int, int] = {}

    for replicate_splits in iter_replicate_splits(
        forest=forest,
        tip_masks=tip_masks,
        tip_weights=tip_weights,
        full_mask=full_mask,
        total_weight=total_weight,
    ):
        for canon_split in replicate_splits:
            split_counts[canon_split] = split_counts.get(canon_split, 0) + 1

    n_trees = float(n_replicates)
    return {
        split_mask: (count / n_trees) * 100.0
        for split_mask, count in split_counts.items()
        if (count / n_trees) * 100.0 >= (min_frequency - 1e-9)
    }


def build_unit_classes(
    segment_i: str,
    segment_j: str,
    trees_i: SegmentTrees,
    trees_j: SegmentTrees,
    metadata_index: MetadataIndex,
) -> UnitClassIndex | None:
    """Group the assemblies shared by two segments into inseparable unit classes.

    Assemblies that map to the same tip in *both* segments cannot be separated by
    any split of either tree, so they are represented by a single bit carrying
    the group's assembly count as its weight. On influenza-scale datasets this
    collapses ~124,000 assemblies to ~13,000 classes, shrinking every split
    bitmask by an order of magnitude without changing any split frequency.

    Parameters
    ----------
    segment_i : str
        First segment name.
    segment_j : str
        Second segment name.
    trees_i : SegmentTrees
        Reconciled trees for ``segment_i``.
    trees_j : SegmentTrees
        Reconciled trees for ``segment_j``.
    metadata_index : MetadataIndex
        Bidirectional assembly-to-tip index.

    Returns
    -------
    UnitClassIndex or None
        Class index, or ``None`` if fewer than 4 assemblies are shared.
    """
    tips_i_set = set(trees_i.tip_labels)
    tips_j_set = set(trees_j.tip_labels)

    shared_assemblies: list[str] = []
    class_of_assembly: list[int] = []
    class_key_to_index: dict[tuple[str, str], int] = {}
    class_weights: list[int] = []
    class_members: list[list[int]] = []
    class_tips: list[tuple[str, str]] = []

    for assembly_id in metadata_index.assemblies:
        seg_map = metadata_index.assembly_to_tips.get(assembly_id, {})
        tip_i = seg_map.get(segment_i)
        tip_j = seg_map.get(segment_j)
        if tip_i not in tips_i_set or tip_j not in tips_j_set:
            continue

        asm_idx = len(shared_assemblies)
        shared_assemblies.append(assembly_id)

        key = (tip_i, tip_j)
        class_idx = class_key_to_index.get(key)
        if class_idx is None:
            class_idx = len(class_weights)
            class_key_to_index[key] = class_idx
            class_weights.append(0)
            class_members.append([])
            class_tips.append(key)

        class_weights[class_idx] += 1
        class_members[class_idx].append(asm_idx)
        class_of_assembly.append(class_idx)

    if len(shared_assemblies) < 4:
        return None

    n_classes = len(class_weights)
    tip_index_i = {label: idx for idx, label in enumerate(trees_i.tip_labels)}
    tip_index_j = {label: idx for idx, label in enumerate(trees_j.tip_labels)}

    masks_i = [0] * len(trees_i.tip_labels)
    weights_i = [0] * len(trees_i.tip_labels)
    masks_j = [0] * len(trees_j.tip_labels)
    weights_j = [0] * len(trees_j.tip_labels)

    for class_idx, (tip_i, tip_j) in enumerate(class_tips):
        bit = 1 << class_idx
        weight = class_weights[class_idx]
        pos_i = tip_index_i[tip_i]
        pos_j = tip_index_j[tip_j]
        masks_i[pos_i] |= bit
        weights_i[pos_i] += weight
        masks_j[pos_j] |= bit
        weights_j[pos_j] += weight

    return UnitClassIndex(
        shared_assemblies=shared_assemblies,
        class_weights=class_weights,
        class_members=class_members,
        total_weight=len(shared_assemblies),
        n_classes=n_classes,
        tip_masks_i=masks_i,
        tip_weights_i=weights_i,
        tip_masks_j=masks_j,
        tip_weights_j=weights_j,
    )


def evaluate_segment_pair_splits(
    segment_i: str,
    segment_j: str,
    trees_i: SegmentTrees,
    trees_j: SegmentTrees,
    metadata_index: MetadataIndex,
    phylogeny_config: PhylogenyConfig,
    candidate_assemblies: set[str] | frozenset[str] | None = None,
) -> list[PairwiseSplitConflict]:
    """Evaluate bootstrap split incompatibilities for one pair of segments.

    Parameters
    ----------
    segment_i : str
        First segment name.
    segment_j : str
        Second segment name.
    trees_i : SegmentTrees
        Reconciled trees for ``segment_i``.
    trees_j : SegmentTrees
        Reconciled trees for ``segment_j``.
    metadata_index : MetadataIndex
        Bidirectional assembly-to-tip index.
    phylogeny_config : PhylogenyConfig
        Phylogenetic thresholds specifying the active profile cutoffs.
    candidate_assemblies : set[str] or frozenset[str], optional
        If provided, restricts output conflict records to assemblies in this
        set while still using all shared assemblies for the four-gamete test.

    Returns
    -------
    list[PairwiseSplitConflict]
        Conflict evaluations for assemblies exhibiting supported or candidate
        split incompatibilities between ``segment_i`` and ``segment_j``.
    """
    units = build_unit_classes(
        segment_i=segment_i,
        segment_j=segment_j,
        trees_i=trees_i,
        trees_j=trees_j,
        metadata_index=metadata_index,
    )
    if units is None:
        return []

    min_extract_freq = min(
        phylogeny_config.candidate_min_ufboot,
        phylogeny_config.profile.ufboot_split_threshold,
    )

    splits_i = extract_forest_split_frequencies(
        forest=trees_i.forest,
        tip_masks=units.tip_masks_i,
        tip_weights=units.tip_weights_i,
        n_units=units.n_classes,
        total_weight=units.total_weight,
        min_frequency=min_extract_freq,
    )
    splits_j = extract_forest_split_frequencies(
        forest=trees_j.forest,
        tip_masks=units.tip_masks_j,
        tip_weights=units.tip_weights_j,
        n_units=units.n_classes,
        total_weight=units.total_weight,
        min_frequency=min_extract_freq,
    )

    LOGGER.debug(
        "Pair %s/%s: %d assemblies -> %d unit classes; %d/%d supported splits",
        segment_i,
        segment_j,
        units.total_weight,
        units.n_classes,
        len(splits_i),
        len(splits_j),
    )

    if not splits_i or not splits_j:
        return []

    full_mask = (1 << units.n_classes) - 1
    weight_cache: dict[int, int] = {}

    def weighted_count(mask: int) -> int:
        """Return the number of assemblies covered by a unit-class bitmask.

        Parameters
        ----------
        mask : int
            Unit-class bitmask.

        Returns
        -------
        int
            Sum of the class weights of the set bits.
        """
        cached = weight_cache.get(mask)
        if cached is not None:
            return cached
        total = 0
        for class_idx in _iter_set_bits(mask):
            total += units.class_weights[class_idx]
        weight_cache[mask] = total
        return total

    # The two parent split masks ride along with each event so the selected
    # quadrant's containing half-splits can be recovered without re-deriving
    # which pair produced it.
    incompatible_events: list[
        tuple[list[int], float, float, float, int, int]
    ] = []

    # Pre-filter with word-level bit operations, then resolve the surviving
    # partners exactly. Enumerating every pair in Python costs |splits_i| x
    # |splits_j| big-integer tests, which reaches tens of millions per pair.
    masks_j = list(splits_j.keys())
    freqs_j = list(splits_j.values())
    pre_filter = _IncompatibilityFilter(masks_j, units.n_classes)

    for split_i, freq_i in splits_i.items():
        for position in pre_filter.partners(split_i):
            split_j = masks_j[position]
            freq_j = freqs_j[position]
            min_quads = _minimum_conflict_quadrants(
                split_i=split_i,
                split_j=split_j,
                full_mask=full_mask,
                weighted_count=weighted_count,
            )
            if not min_quads:
                continue
            incompatible_events.append(
                (min_quads, min(freq_i, freq_j), freq_i, freq_j, split_i, split_j)
            )

    # Greedy minimum hitting-set attribution: iteratively select the quadrant
    # resolving the most remaining incompatible split pairs to eliminate
    # single-split bystander ties.
    unresolved = set(range(len(incompatible_events)))
    best_by_class: dict[int, list[float | int]] = {}

    while unresolved:
        quad_to_events: dict[int, list[int]] = {}
        for ev_idx in unresolved:
            for quad_mask in incompatible_events[ev_idx][0]:
                quad_to_events.setdefault(quad_mask, []).append(ev_idx)

        best_quad = _select_best_quadrant(
            quad_to_events=quad_to_events,
            incompatible_events=incompatible_events,
            weighted_count=weighted_count,
            units=units,
        )
        covered_events = quad_to_events[best_quad]
        quad_size = weighted_count(best_quad)

        best_ev = max(covered_events, key=lambda e: incompatible_events[e][1])
        _, bottleneck_support, freq_i, freq_j, ev_split_i, ev_split_j = (
            incompatible_events[best_ev]
        )
        # The quadrant lies inside one half of each parent split; whichever
        # half contains it is the clade the conflict was carved out of. The
        # smaller of the two is the tighter containing clade, and it is taken
        # from best_ev so the denominator matches the support and frequencies
        # reported beside it rather than coming from a different event.
        half_i = (
            ev_split_i
            if best_quad & ev_split_i == best_quad
            else full_mask ^ ev_split_i
        )
        half_j = (
            ev_split_j
            if best_quad & ev_split_j == best_quad
            else full_mask ^ ev_split_j
        )
        split_size = min(weighted_count(half_i), weighted_count(half_j))

        for class_idx in _iter_set_bits(best_quad):
            prev = best_by_class.get(class_idx)
            if prev is None:
                best_by_class[class_idx] = [
                    bottleneck_support,
                    freq_i,
                    freq_j,
                    quad_size,
                    len(covered_events),
                    split_size,
                ]
            else:
                prev[4] = int(prev[4]) + len(covered_events)
                if bottleneck_support > float(prev[0]) or (
                    bottleneck_support == float(prev[0])
                    and quad_size < int(prev[3])
                ):
                    prev[0] = bottleneck_support
                    prev[1] = freq_i
                    prev[2] = freq_j
                    prev[3] = quad_size
                    prev[5] = split_size

        unresolved.difference_update(covered_events)

    reassort_thresh = phylogeny_config.profile.reassortant_min_ufboot
    candidate_thresh = phylogeny_config.candidate_min_ufboot

    # Expand unit classes back to assemblies, preserving assembly ordering.
    per_assembly: list[tuple[int, list[float | int]]] = []
    for class_idx, record in best_by_class.items():
        for asm_idx in units.class_members[class_idx]:
            assembly_id = units.shared_assemblies[asm_idx]
            if candidate_assemblies is not None and assembly_id not in candidate_assemblies:
                continue
            per_assembly.append((asm_idx, record))

    results: list[PairwiseSplitConflict] = []
    for asm_idx, record in sorted(per_assembly, key=lambda item: item[0]):
        support_val, f_i, f_j, set_size, pair_cnt, split_size = record
        supp = float(support_val)
        results.append(
            PairwiseSplitConflict(
                assembly=units.shared_assemblies[asm_idx],
                segment_i=segment_i,
                segment_j=segment_j,
                ufboot_support=supp,
                split_freq_i=float(f_i),
                split_freq_j=float(f_j),
                conflict_set_size=int(set_size),
                conflict_split_size=int(split_size),
                incompatible_pair_count=int(pair_cnt),
                is_supported_conflict=(supp >= reassort_thresh - 1e-9),
                is_candidate_conflict=(supp >= candidate_thresh - 1e-9),
            )
        )

    return results


def _pack_split_masks(
    split_masks: list[int],
    n_words: int,
) -> np.ndarray:
    """Pack unit-class split bitmasks into a ``uint64`` word matrix.

    Parameters
    ----------
    split_masks : list[int]
        Canonical split bitmasks.
    n_words : int
        Number of 64-bit words needed to hold ``n_units`` bits.

    Returns
    -------
    np.ndarray
        ``uint64`` array of shape ``(len(split_masks), n_words)`` in
        little-endian word order.
    """
    if not split_masks:
        return np.zeros((0, n_words), dtype=np.uint64)

    byte_width = n_words * 8
    buffer = b"".join(mask.to_bytes(byte_width, "little") for mask in split_masks)
    return np.frombuffer(buffer, dtype="<u8").reshape(len(split_masks), n_words)


class _IncompatibilityFilter:
    """Vectorized four-gamete pre-filter over all splits of the second segment.

    The exact test is a cheap bitwise predicate, but running it in Python over
    every pair of supported splits costs millions of big-integer operations per
    segment pair. Evaluating the four quadrant-emptiness checks as word-level
    numpy reductions identifies the incompatible partners of a split in one pass;
    those partners are then processed with the exact integer code path, so the
    result is unchanged.

    Parameters
    ----------
    split_masks_j : list[int]
        Canonical split bitmasks of the second segment, in evaluation order.
    n_units : int
        Number of unit classes.
    """

    def __init__(self, split_masks_j: list[int], n_units: int) -> None:
        self.n_words = (n_units + 63) // 64
        self.bits_j = _pack_split_masks(split_masks_j, self.n_words)
        self.full_words = _pack_split_masks([(1 << n_units) - 1], self.n_words)[0]
        shape = self.bits_j.shape
        self._scratch = np.empty(shape, dtype=np.uint64)

    def partners(self, split_i: int) -> np.ndarray:
        """Return the indices of splits incompatible with ``split_i``.

        Parameters
        ----------
        split_i : int
            Canonical split bitmask from the first segment.

        Returns
        -------
        np.ndarray
            Ascending indices into the second segment's split list.
        """
        if self.bits_j.shape[0] == 0:
            return np.zeros(0, dtype=np.intp)

        words_i = _pack_split_masks([split_i], self.n_words)[0]
        scratch = self._scratch

        # q11 = i & j
        np.bitwise_and(self.bits_j, words_i, out=scratch)
        keep = scratch.any(axis=1)

        # q10 = i & ~j
        np.invert(self.bits_j, out=scratch)
        np.bitwise_and(scratch, words_i, out=scratch)
        keep &= scratch.any(axis=1)

        # q01 = ~i & j
        np.bitwise_and(self.bits_j, ~words_i, out=scratch)
        keep &= scratch.any(axis=1)

        # q00 = ~i & ~j, restricted to the defined unit-class bits
        np.bitwise_or(self.bits_j, words_i, out=scratch)
        np.invert(scratch, out=scratch)
        np.bitwise_and(scratch, self.full_words, out=scratch)
        keep &= scratch.any(axis=1)

        return np.flatnonzero(keep)


def _minimum_conflict_quadrants(
    split_i: int,
    split_j: int,
    full_mask: int,
    weighted_count: Callable[[int], int],
) -> list[int]:
    """Return the minimum-assembly conflict quadrants of two unit-class splits.

    Identical to :func:`find_incompatible_split_quadrants` except that quadrant
    cardinality is measured in assemblies (summed class weights) rather than in
    set bits, which is what the four-gamete attribution in assembly space uses.

    Parameters
    ----------
    split_i : int
        Canonical unit-class bitmask for a split in the first segment.
    split_j : int
        Canonical unit-class bitmask for a split in the second segment.
    full_mask : int
        Bitmask with all unit-class bits set.
    weighted_count : callable
        Maps a unit-class bitmask to the number of assemblies it covers.

    Returns
    -------
    list[int]
        Non-empty quadrant bitmasks of minimum assembly cardinality if the
        splits are incompatible; empty list if they are compatible.
    """
    comp_i = full_mask ^ split_i
    comp_j = full_mask ^ split_j

    q11 = split_i & split_j
    if q11 == 0:
        return []
    q10 = split_i & comp_j
    if q10 == 0:
        return []
    q01 = comp_i & split_j
    if q01 == 0:
        return []
    q00 = comp_i & comp_j
    if q00 == 0:
        return []

    quadrants = (q11, q10, q01, q00)
    counts = tuple(weighted_count(quad) for quad in quadrants)
    min_count = min(counts)

    return [quad for quad, cnt in zip(quadrants, counts, strict=True) if cnt == min_count]


def _select_best_quadrant(
    quad_to_events: dict[int, list[int]],
    incompatible_events: list[tuple[list[int], float, float, float, int, int]],
    weighted_count: Callable[[int], int],
    units: UnitClassIndex,
) -> int:
    """Select the quadrant resolving the most unresolved incompatible split pairs.

    Ranks candidates by (1) number of events resolved, (2) highest bottleneck
    support among them, (3) smallest assembly cardinality, and (4) the smallest
    assembly-space bitmask. The last key only breaks exact ties in the first
    three and is evaluated lazily, because materializing assembly-space masks is
    expensive on large datasets.

    Parameters
    ----------
    quad_to_events : dict[int, list[int]]
        Candidate quadrant bitmasks mapped to the events they resolve.
    incompatible_events : list[tuple]
        All incompatible split-pair events.
    weighted_count : callable
        Maps a unit-class bitmask to the number of assemblies it covers.
    units : UnitClassIndex
        Unit-class index used to expand masks to assembly space on ties.

    Returns
    -------
    int
        The selected quadrant bitmask.
    """
    best_key: tuple[int, float, int] | None = None
    tied: list[int] = []

    for quad_mask, event_indices in quad_to_events.items():
        key = (
            len(event_indices),
            max(incompatible_events[e][1] for e in event_indices),
            -weighted_count(quad_mask),
        )
        if best_key is None or key > best_key:
            best_key = key
            tied = [quad_mask]
        elif key == best_key:
            tied.append(quad_mask)

    if len(tied) == 1:
        return tied[0]

    return min(tied, key=lambda quad: units.assembly_space_mask(quad))


def _evaluate_pair_task(task: tuple[str, str]) -> list[PairwiseSplitConflict]:
    """Evaluate one segment pair using state inherited by the worker process.

    Defined at module level so it can be dispatched to worker processes. The
    encoded forests, metadata index, and configuration are read from state
    installed before the pool is forked, so only the pair names are pickled.

    Parameters
    ----------
    task : tuple[str, str]
        ``(segment_i, segment_j)``.

    Returns
    -------
    list[PairwiseSplitConflict]
        Conflict evaluations for that segment pair.
    """
    segment_i, segment_j = task
    state = get_worker_state("splits")
    return evaluate_segment_pair_splits(
        segment_i=segment_i,
        segment_j=segment_j,
        trees_i=state["segment_trees"][segment_i],
        trees_j=state["segment_trees"][segment_j],
        metadata_index=state["metadata_index"],
        phylogeny_config=state["phylogeny_config"],
        candidate_assemblies=state["candidate_assemblies"],
    )


def confirm_bootstrap_splits(
    metadata_index: MetadataIndex,
    segment_trees: dict[str, SegmentTrees],
    phylogeny_config: PhylogenyConfig,
    screening_summary: ScreeningSummary | None = None,
    jobs: int = 1,
    progress: bool = False,
    stage_position: tuple[int, int] | None = None,
) -> SplitConfirmationSummary:
    """Confirm topological incongruence across .ufboot replicates for all segment pairs.

    Parameters
    ----------
    metadata_index : MetadataIndex
        Bidirectional assembly-to-tip index.
    segment_trees : dict[str, SegmentTrees]
        Reconciled consensus and bootstrap trees keyed by segment name.
    phylogeny_config : PhylogenyConfig
        Active stringency profile and bootstrap support cutoffs.
    screening_summary : ScreeningSummary, optional
        If supplied, restricts split conflict attribution to assemblies flagged
        during dual-metric distance screening.
    jobs : int, optional
        Number of worker processes evaluating segment pairs concurrently
        (default is ``1``). Pairs are independent, and the encoded forests are
        shared copy-on-write, so this is the pipeline's main speed-up.
    progress : bool, optional
        Whether to render a live progress bar (default is ``False``).
    stage_position : tuple[int, int] or None, optional
        ``(stage_index, stage_count)`` prefix for the progress bar.

    Returns
    -------
    SplitConfirmationSummary
        All detected split conflicts, high-confidence confirmed pairs, and
        candidate pairs across all segment comparisons.
    """
    available_segments = sorted(
        seg for seg in segment_trees if seg in metadata_index.tip_to_assemblies
    )
    candidate_set = (
        set(screening_summary.candidate_assemblies)
        if screening_summary is not None
        else None
    )

    if candidate_set is not None and len(candidate_set) == 0:
        return SplitConfirmationSummary(
            pair_conflicts=[],
            confirmed_pairs=[],
            candidate_pairs=[],
        )

    pair_tasks = list(combinations(available_segments, 2))
    set_worker_state(
        splits={
            "segment_trees": segment_trees,
            "metadata_index": metadata_index,
            "phylogeny_config": phylogeny_config,
            "candidate_assemblies": candidate_set,
        }
    )

    try:
        all_conflicts: list[PairwiseSplitConflict] = flatten(
            map_tasks(
                _evaluate_pair_task,
                pair_tasks,
                jobs=jobs,
                label="Bootstrap conflicts",
                progress=progress,
                stage_position=stage_position,
                detail_fn=lambda task: f"{task[0]}/{task[1]}",
            )
        )
    finally:
        # Release the stage's references so the forests can be collected once
        # the caller drops them.
        clear_worker_state()

    confirmed = [c for c in all_conflicts if c.is_supported_conflict]
    candidates = [c for c in all_conflicts if c.is_candidate_conflict]

    return SplitConfirmationSummary(
        pair_conflicts=all_conflicts,
        confirmed_pairs=confirmed,
        candidate_pairs=candidates,
    )


def _extract_single_tree_splits(
    tree: treeswift.Tree,
    tip_bitmasks: dict[str, int],
    full_mask: int,
    n_shared: int,
) -> set[int]:
    """Extract all unique non-trivial canonical splits from a single tree.

    Parameters
    ----------
    tree : treeswift.Tree
        Single phylogenetic tree.
    tip_bitmasks : dict[str, int]
        Mapping from leaf label to shared-assembly bitmask.
    full_mask : int
        Bitmask with all ``n_shared`` bits set to ``1``.
    n_shared : int
        Total number of shared assemblies.

    Returns
    -------
    set[int]
        Set of canonical non-trivial bipartition bitmasks present in ``tree``.
    """
    node_masks: dict[int, int] = {}
    splits: set[int] = set()

    for node in tree.traverse_postorder():
        if node.is_leaf():
            label = str(node.label or "")
            mask = tip_bitmasks.get(label, 0)
        else:
            mask = 0
            for child in node.children:
                mask |= node_masks[id(child)]

        node_masks[id(node)] = mask

        if node.is_root() or node.is_leaf():
            continue

        ones = mask.bit_count()
        zeros = n_shared - ones
        if ones >= 2 and zeros >= 2:
            comp = full_mask ^ mask
            canon = mask if mask < comp else comp
            splits.add(canon)

    return splits


def _iter_set_bits(bitmask: int) -> list[int]:
    """Return the 0-based bit positions set to 1 in an integer bitmask.

    Parameters
    ----------
    bitmask : int
        Non-negative integer bitmask.

    Returns
    -------
    list[int]
        Sorted list of bit indices set to ``1``.
    """
    indices: list[int] = []
    remaining = bitmask
    while remaining:
        lowest_bit = remaining & -remaining
        indices.append(lowest_bit.bit_length() - 1)
        remaining ^= lowest_bit
    return indices