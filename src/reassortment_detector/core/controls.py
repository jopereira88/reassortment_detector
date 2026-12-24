"""Null controls for the reassortment call statistics.

Nothing in the pipeline can be judged without an error rate. These controls
construct inputs whose correct answer is known in advance, run the production
statistics over them, and report the rate at which conflicts are nevertheless
reported.

The self-against-self control splits one segment's bootstrap replicates into
two halves and treats those halves as two pseudo-segments. Both halves describe
the same evolutionary history, inferred from the same alignment, so **every
conflict reported between them is a false positive by construction**, and the
only thing separating them is bootstrap sampling noise.

The permutation control shuffles the assembly-to-tip mapping of one segment
while every other segment keeps its true mapping. Tree shape, cluster sizes and
the tip multiset are untouched; only the pairing between an assembly and the tip
it occupies in that segment is destroyed, so **any discordance the pipeline then
reports between that segment and another is a false positive by construction**.
Unlike the self-against-self control it leaves the two compared trees genuinely
different, which is the real case, and it is therefore the only control that can
test the screening metrics at all.

See ``docs/call_quality_plan.md`` sections 3 and 4.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
import pandas as pd

from reassortment_detector.config import PhylogenyConfig, ScreeningConfig
from reassortment_detector.core.distances import (
    PairwiseScreeningResult,
    SegmentDistanceMatrix,
    compute_patristic_matrix,
    screen_segment_pair,
)
from reassortment_detector.core.splits import (
    PairwiseSplitConflict,
    confirm_bootstrap_splits,
    evaluate_segment_pair_splits,
)
from reassortment_detector.io.forest import subset_forest
from reassortment_detector.io.metadata import MetadataIndex
from reassortment_detector.io.trees import SegmentTrees
from reassortment_detector.parallel import (
    clear_worker_state,
    get_worker_state,
    map_tasks,
    set_worker_state,
)

LOGGER = logging.getLogger("reassortment_detector")

#: Suffixes appended to the source segment name to label the two halves.
CONTROL_SUFFIX_A = "__half_a"
CONTROL_SUFFIX_B = "__half_b"

#: Year-window geometry of the permutation stratum, matching the windows the
#: year-window screen reports over (``scripts/year_window_screen.py``).
PERMUTATION_WINDOW_WIDTH = 5
PERMUTATION_NEWEST_WINDOW = 2020
PERMUTATION_OLDEST_WINDOW = 1995

#: Stratum label for assemblies whose collection date does not parse to a year.
UNDATED_STRATUM = "(undated)"


@dataclass(frozen=True)
class NullControlResult:
    """Outcome of a self-against-self null control for one segment.

    Parameters
    ----------
    segment : str
        Source segment the pseudo-segments were derived from.
    n_replicates : int
        Replicates in the source forest, before splitting.
    n_assemblies : int
        Assemblies evaluated, after any target-window restriction.
    conflicts : list[PairwiseSplitConflict]
        Every conflict reported between the two halves. All are false
        positives.
    fpr_table : pd.DataFrame
        Empirical false-positive rate as a function of the UFBoot support
        threshold, with columns ``ufboot_threshold``, ``false_positives`` and
        ``fpr``.
    """

    segment: str
    n_replicates: int
    n_assemblies: int
    conflicts: list[PairwiseSplitConflict]
    fpr_table: pd.DataFrame


def split_replicate_indices(
    n_replicates: int,
    interleave: bool = True,
) -> tuple[list[int], list[int]]:
    """Partition replicate indices into two halves of equal size.

    Parameters
    ----------
    n_replicates : int
        Number of replicates available.
    interleave : bool, optional
        When ``True`` (default), alternate replicates between halves. When
        ``False``, take the first and second contiguous blocks. Interleaving is
        the safer default: it is unaffected by any ordering structure in the
        way replicates were written.

    Returns
    -------
    tuple[list[int], list[int]]
        Indices for half A and half B. An odd final replicate is dropped so the
        halves carry equal weight.

    Raises
    ------
    ValueError
        If fewer than two replicates are available to split.
    """
    if n_replicates < 2:
        raise ValueError(
            f"Need at least 2 replicates to form two halves; got {n_replicates}."
        )

    usable = n_replicates - (n_replicates % 2)
    if interleave:
        return list(range(0, usable, 2)), list(range(1, usable, 2))
    half = usable // 2
    return list(range(half)), list(range(half, usable))


def build_pseudo_segments(
    source: SegmentTrees,
    interleave: bool = True,
) -> dict[str, SegmentTrees]:
    """Derive two pseudo-segments from one segment's bootstrap replicates.

    Both halves keep the source consensus tree, so their patristic distances
    are identical by construction; they differ only in which replicates
    inform their split frequencies.

    Parameters
    ----------
    source : SegmentTrees
        Loaded trees for the segment being used as its own control.
    interleave : bool, optional
        Passed to :func:`split_replicate_indices` (default is ``True``).

    Returns
    -------
    dict[str, SegmentTrees]
        The two pseudo-segments, keyed by their synthesised segment names.
    """
    idx_a, idx_b = split_replicate_indices(
        source.forest.n_replicates, interleave=interleave
    )
    pseudo: dict[str, SegmentTrees] = {}
    for suffix, indices in ((CONTROL_SUFFIX_A, idx_a), (CONTROL_SUFFIX_B, idx_b)):
        name = f"{source.segment}{suffix}"
        pseudo[name] = SegmentTrees(
            segment=name,
            contree=source.contree,
            forest=subset_forest(source.forest, indices, segment=name),
            ufboot_trees=[],
            tip_labels=source.tip_labels,
            tip_name_map=dict(source.tip_name_map),
            unmatched_metadata_tips=source.unmatched_metadata_tips,
        )
    return pseudo


def build_pseudo_metadata(
    metadata_index: MetadataIndex,
    segment: str,
    assemblies: tuple[str, ...] | None = None,
) -> MetadataIndex:
    """Re-key a metadata index onto the two pseudo-segments.

    Each assembly that maps ``segment`` is given the same centroid under both
    pseudo-segment names, so the pair is comparable for every assembly that the
    real segment covered.

    Parameters
    ----------
    metadata_index : MetadataIndex
        Source index.
    segment : str
        Segment being used as its own control.
    assemblies : tuple[str, ...] or None, optional
        Restrict to these assemblies, e.g. a target date window. ``None`` keeps
        every assembly mapping ``segment``.

    Returns
    -------
    MetadataIndex
        Index whose only segments are the two pseudo-segments.
    """
    keep = set(assemblies) if assemblies is not None else None
    names = (f"{segment}{CONTROL_SUFFIX_A}", f"{segment}{CONTROL_SUFFIX_B}")

    assembly_to_tips: dict[str, dict[str, str]] = {}
    for assembly, segs in metadata_index.assembly_to_tips.items():
        centroid = segs.get(segment)
        if centroid is None or (keep is not None and assembly not in keep):
            continue
        assembly_to_tips[assembly] = {name: centroid for name in names}

    tip_to_assemblies: dict[str, dict[str, set[str]]] = {name: {} for name in names}
    for assembly, segs in assembly_to_tips.items():
        for name, centroid in segs.items():
            tip_to_assemblies[name].setdefault(centroid, set()).add(assembly)

    records = metadata_index.records
    if not records.empty:
        records = records[records["segment"] == segment]
        if keep is not None:
            records = records[records["assembly"].isin(keep)]

    return MetadataIndex(
        records=records.reset_index(drop=True),
        assembly_to_tips=assembly_to_tips,
        tip_to_assemblies=tip_to_assemblies,
        segments=names,
        assemblies=tuple(sorted(assembly_to_tips)),
    )


def build_fpr_table(
    conflicts: list[PairwiseSplitConflict],
    n_assemblies: int,
    thresholds: tuple[float, ...] = (70.0, 80.0, 90.0, 95.0, 99.0, 100.0),
) -> pd.DataFrame:
    """Tabulate the empirical false-positive rate against support thresholds.

    Every conflict in a self-against-self control is a false positive, so the
    rate is simply the share of evaluated assemblies reporting a conflict at or
    above each threshold.

    Parameters
    ----------
    conflicts : list[PairwiseSplitConflict]
        Conflicts reported between the two halves.
    n_assemblies : int
        Assemblies evaluated, the denominator of the rate.
    thresholds : tuple[float, ...], optional
        UFBoot support thresholds to report.

    Returns
    -------
    pd.DataFrame
        Columns ``ufboot_threshold``, ``false_positives`` and ``fpr``.
    """
    support = np.array([c.ufboot_support for c in conflicts], dtype=np.float64)
    assemblies = np.array([c.assembly for c in conflicts], dtype=object)

    rows: list[dict[str, float]] = []
    for threshold in thresholds:
        if support.size:
            flagged = {a for a, s in zip(assemblies, support) if s >= threshold - 1e-9}
        else:
            flagged = set()
        rows.append(
            {
                "ufboot_threshold": threshold,
                "false_positives": len(flagged),
                "fpr": (len(flagged) / n_assemblies) if n_assemblies else 0.0,
            }
        )
    return pd.DataFrame(rows)


def run_self_against_self_control(
    source: SegmentTrees,
    metadata_index: MetadataIndex,
    phylogeny_config: PhylogenyConfig,
    assemblies: tuple[str, ...] | None = None,
    interleave: bool = True,
    jobs: int = 1,
    progress: bool = False,
    stage_position: tuple[int, int] | None = None,
) -> NullControlResult:
    """Run one segment against itself and measure the resulting error rate.

    Screening is deliberately bypassed. Both halves share a consensus tree, so
    their patristic distances are identical and dual-metric screening would
    admit nothing, leaving the split statistic untested. Passing no screening
    summary sends every assembly to bootstrap confirmation, which is the
    quantity this control exists to measure. Screening has its own null, the
    permutation control.

    Parameters
    ----------
    source : SegmentTrees
        Loaded trees for the segment used as its own control.
    metadata_index : MetadataIndex
        Source metadata index.
    phylogeny_config : PhylogenyConfig
        Active stringency profile.
    assemblies : tuple[str, ...] or None, optional
        Restrict the measurement to these assemblies, e.g. a target date
        window.
    interleave : bool, optional
        Replicate split strategy (default is ``True``).
    jobs : int, optional
        Worker processes for the split stage.
    progress : bool, optional
        Whether to render a progress bar.
    stage_position : tuple[int, int] or None, optional
        Progress bar stage prefix.

    Returns
    -------
    NullControlResult
        Conflicts reported and the empirical false-positive rate by threshold.
    """
    pseudo_trees = build_pseudo_segments(source, interleave=interleave)
    pseudo_meta = build_pseudo_metadata(
        metadata_index, source.segment, assemblies=assemblies
    )

    summary = confirm_bootstrap_splits(
        metadata_index=pseudo_meta,
        segment_trees=pseudo_trees,
        phylogeny_config=phylogeny_config,
        screening_summary=None,
        jobs=jobs,
        progress=progress,
        stage_position=stage_position,
    )

    return NullControlResult(
        segment=source.segment,
        n_replicates=source.forest.n_replicates,
        n_assemblies=len(pseudo_meta.assemblies),
        conflicts=summary.pair_conflicts,
        fpr_table=build_fpr_table(summary.pair_conflicts, len(pseudo_meta.assemblies)),
    )


@dataclass(frozen=True)
class PermutationDiagnostics:
    """Evidence that a permutation actually permuted something.

    A null that returns zero is indistinguishable from a control that measures
    nothing (section 3, "Validate the control before trusting a zero"). A
    within-stratum shuffle is the case where that matters most: a stratum
    holding one assembly, or several assemblies on one centroid, cannot move,
    so a run can be arithmetically correct and still leave most of the data
    at its true pairing. These counts make that visible.

    Parameters
    ----------
    segment : str
        Segment whose mapping was shuffled.
    seed : int
        Seed of the shuffle.
    n_assemblies : int
        Assemblies mapping ``segment``, the denominator of ``displaced_fraction``.
    n_strata : int
        Strata the assemblies fall into.
    n_movable_strata : int
        Strata holding at least two distinct centroids, i.e. those a shuffle can
        change at all.
    n_displaced : int
        Assemblies whose centroid after the shuffle differs from their true one.
    displaced_fraction : float
        ``n_displaced / n_assemblies``.
    tip_multiset_preserved : bool
        Whether the multiset of centroids is unchanged, globally and within
        every stratum. ``False`` means the shuffle is not a permutation and the
        run must be discarded.
    """

    segment: str
    seed: int
    n_assemblies: int
    n_strata: int
    n_movable_strata: int
    n_displaced: int
    displaced_fraction: float
    tip_multiset_preserved: bool


@dataclass(frozen=True)
class PermutationControlResult:
    """Outcome of one permutation control run for one segment and seed.

    Parameters
    ----------
    segment : str
        Segment whose mapping was shuffled.
    seed : int
        Seed of the shuffle.
    pairs : tuple[tuple[str, str], ...]
        Segment pairs evaluated: every pair containing ``segment``. Pairs
        without it are untouched real data, not null observations.
    n_assemblies : int
        Assemblies mapping ``segment``.
    screening_results : list[PairwiseScreeningResult]
        Every screening evaluation under the null, flagged or not. This is the
        null distribution section 4 step 2c calibrates thresholds from.
    conflicts : list[PairwiseSplitConflict]
        Every split conflict reported under the null. All are false positives.
    n_candidates : int
        Assemblies the screening stage flagged under the null.
    fpr_table : pd.DataFrame
        Empirical false-positive rate by UFBoot support threshold.
    diagnostics : PermutationDiagnostics
        Evidence that the shuffle moved the data.
    """

    segment: str
    seed: int
    pairs: tuple[tuple[str, str], ...]
    n_assemblies: int
    screening_results: list[PairwiseScreeningResult]
    conflicts: list[PairwiseSplitConflict]
    n_candidates: int
    fpr_table: pd.DataFrame
    diagnostics: PermutationDiagnostics


def assembly_strata(
    metadata_index: MetadataIndex,
    width: int = PERMUTATION_WINDOW_WIDTH,
    newest: int = PERMUTATION_NEWEST_WINDOW,
    oldest: int = PERMUTATION_OLDEST_WINDOW,
) -> dict[str, str]:
    """Label each assembly with its collection window and HA subtype.

    The shuffle is confined to these strata so that the null contains only
    pairings that could plausibly have been observed. A shuffle across the whole
    set would pair a 1934 genome's segment with a 2020 tip, and the resulting
    discordance would say more about the sampling era than about reassortment,
    loosening any threshold calibrated from the null.

    Conventions follow ``scripts/year_window_screen.py``: an assembly's year is
    the earliest over its segment records, an assembly whose segments disagree
    on HA subtype is a mixed-subtype co-infection and goes to ``MIXED``, and a
    blank HA becomes ``(unknown)``. Years outside ``[oldest, newest + width)``
    are clamped into the end windows, so no assembly is left unstratified on a
    date alone.

    Parameters
    ----------
    metadata_index : MetadataIndex
        Index whose ``records`` carry ``collection_date`` and ``ha_subtype``.
    width : int, optional
        Window width in years (default: 5).
    newest : int, optional
        First year of the most recent window (default: 2020).
    oldest : int, optional
        First year of the oldest window (default: 1995).

    Returns
    -------
    dict[str, str]
        Stratum label per assembly, e.g. ``'2010-2014 / H3'``.
    """
    records = metadata_index.records
    if records.empty:
        return {}

    year = pd.to_numeric(
        records["collection_date"].astype(str).str[:4], errors="coerce"
    )
    frame = pd.DataFrame(
        {
            "assembly": records["assembly"].astype(str),
            "year": year,
            "ha": records["ha_subtype"].astype(str).str.strip(),
        }
    )
    per_assembly = frame.groupby("assembly").agg(
        year=("year", "min"),
        ha=("ha", "first"),
        n_ha=("ha", "nunique"),
    )

    ha = per_assembly["ha"].mask(per_assembly["ha"] == "", "(unknown)")
    ha = ha.mask(per_assembly["n_ha"] > 1, "MIXED")

    start = ((per_assembly["year"] - oldest) // width) * width + oldest
    start = start.clip(lower=oldest, upper=newest)
    window = start.map(
        lambda s: UNDATED_STRATUM if pd.isna(s) else f"{int(s)}-{int(s) + width - 1}"
    )

    return {
        assembly: f"{w} / {h}"
        for assembly, w, h in zip(per_assembly.index, window, ha, strict=True)
    }


def permute_assembly_tips(
    metadata_index: MetadataIndex,
    segment: str,
    seed: int,
    strata: dict[str, str] | None = None,
) -> tuple[MetadataIndex, PermutationDiagnostics]:
    """Shuffle one segment's assembly-to-tip mapping within strata.

    Every other segment keeps its true mapping, so each evaluated pair holds one
    permuted segment against one real one. The centroids present in a stratum
    are redistributed among exactly the assemblies that held them, which leaves
    the tip multiset — and therefore every tree, cluster size and unit-class
    structure — unchanged.

    Parameters
    ----------
    metadata_index : MetadataIndex
        Source index, left unmodified.
    segment : str
        Segment whose mapping is shuffled.
    seed : int
        Seed for the shuffle. The same seed gives the same permutation.
    strata : dict[str, str] or None, optional
        Stratum label per assembly. Computed with :func:`assembly_strata` when
        omitted. Pass a single label for every assembly to shuffle globally.

    Returns
    -------
    tuple[MetadataIndex, PermutationDiagnostics]
        The permuted index and evidence that the shuffle moved the data.

    Raises
    ------
    ValueError
        If ``segment`` is not mapped by any assembly in the index.
    """
    if segment not in metadata_index.tip_to_assemblies:
        available = ", ".join(sorted(metadata_index.tip_to_assemblies))
        raise ValueError(
            f"Segment '{segment}' is not mapped by this metadata index. "
            f"Available: {available}"
        )

    labels = assembly_strata(metadata_index) if strata is None else strata
    rng = np.random.default_rng(seed)

    # Sorted, so the permutation depends on the seed alone and not on dict order.
    mapped = sorted(
        assembly
        for assembly, segs in metadata_index.assembly_to_tips.items()
        if segment in segs
    )
    by_stratum: dict[str, list[str]] = {}
    for assembly in mapped:
        by_stratum.setdefault(labels.get(assembly, UNDATED_STRATUM), []).append(assembly)

    assembly_to_tips = {
        assembly: dict(segs)
        for assembly, segs in metadata_index.assembly_to_tips.items()
    }
    n_displaced = 0
    n_movable = 0
    preserved = True

    for members in by_stratum.values():
        original = [metadata_index.assembly_to_tips[a][segment] for a in members]
        if len(set(original)) > 1:
            n_movable += 1
        shuffled = [original[i] for i in rng.permutation(len(original))]
        if sorted(shuffled) != sorted(original):
            preserved = False
        for assembly, centroid in zip(members, shuffled, strict=True):
            assembly_to_tips[assembly][segment] = centroid
            if centroid != metadata_index.assembly_to_tips[assembly][segment]:
                n_displaced += 1

    tip_to_assemblies = {
        seg: {tip: set(ids) for tip, ids in tips.items()}
        for seg, tips in metadata_index.tip_to_assemblies.items()
    }
    rebuilt: dict[str, set[str]] = {}
    for assembly in mapped:
        rebuilt.setdefault(assembly_to_tips[assembly][segment], set()).add(assembly)
    if sorted(rebuilt) != sorted(tip_to_assemblies[segment]):
        preserved = False
    tip_to_assemblies[segment] = rebuilt

    permuted = MetadataIndex(
        records=metadata_index.records,
        assembly_to_tips=assembly_to_tips,
        tip_to_assemblies=tip_to_assemblies,
        segments=metadata_index.segments,
        assemblies=metadata_index.assemblies,
    )
    diagnostics = PermutationDiagnostics(
        segment=segment,
        seed=seed,
        n_assemblies=len(mapped),
        n_strata=len(by_stratum),
        n_movable_strata=n_movable,
        n_displaced=n_displaced,
        displaced_fraction=(n_displaced / len(mapped)) if mapped else 0.0,
        tip_multiset_preserved=preserved,
    )
    return permuted, diagnostics


def restrict_to_pair(
    metadata_index: MetadataIndex,
    segment_i: str,
    segment_j: str,
) -> MetadataIndex:
    """Reduce an index to two segments and the assemblies mapping both.

    The pipeline derives its segment pairs from the segments present in the
    index, so handing it a two-segment index is how one pair is evaluated on
    its own. This is what keeps the control to the pairs that contain the
    permuted segment: the other pairs are untouched real data and would
    contribute observations that are not null.

    Parameters
    ----------
    metadata_index : MetadataIndex
        Source index.
    segment_i, segment_j : str
        The pair to keep.

    Returns
    -------
    MetadataIndex
        Index over the two segments alone.
    """
    names = (segment_i, segment_j)
    assembly_to_tips = {
        assembly: {name: segs[name] for name in names}
        for assembly, segs in metadata_index.assembly_to_tips.items()
        if all(name in segs for name in names)
    }
    tip_to_assemblies: dict[str, dict[str, set[str]]] = {name: {} for name in names}
    for assembly, segs in assembly_to_tips.items():
        for name, centroid in segs.items():
            tip_to_assemblies[name].setdefault(centroid, set()).add(assembly)

    records = metadata_index.records
    if not records.empty:
        records = records[records["segment"].isin(names)].reset_index(drop=True)

    return MetadataIndex(
        records=records,
        assembly_to_tips=assembly_to_tips,
        tip_to_assemblies=tip_to_assemblies,
        segments=tuple(sorted(names)),
        assemblies=tuple(sorted(assembly_to_tips)),
    )


def _permutation_pair_task(
    task: tuple[str, str],
) -> tuple[list[PairwiseScreeningResult], list[PairwiseSplitConflict]]:
    """Screen and confirm one segment pair from inherited worker state.

    Defined at module level so it can be dispatched to worker processes. The
    permuted index, the trees and the patristic matrices are read from state
    installed before the pool is forked, so only the pair names are pickled.

    Split confirmation is restricted to the assemblies screening flagged,
    exactly as the production path restricts it, so the conflicts returned are
    the pipeline's own false positives rather than those of a variant of it.

    Parameters
    ----------
    task : tuple[str, str]
        ``(segment_i, segment_j)``.

    Returns
    -------
    tuple[list[PairwiseScreeningResult], list[PairwiseSplitConflict]]
        Every screening observation for the pair, and the conflicts reported.
    """
    segment_i, segment_j = task
    state = get_worker_state("permutation")
    pair_meta = restrict_to_pair(state["metadata_index"], segment_i, segment_j)

    screening = screen_segment_pair(
        segment_i=segment_i,
        segment_j=segment_j,
        matrix_i=state["segment_matrices"][segment_i],
        matrix_j=state["segment_matrices"][segment_j],
        metadata_index=pair_meta,
        screening_config=state["screening_config"],
    )
    candidates = {result.assembly for result in screening if result.is_candidate}
    if not candidates:
        return screening, []

    conflicts = evaluate_segment_pair_splits(
        segment_i=segment_i,
        segment_j=segment_j,
        trees_i=state["segment_trees"][segment_i],
        trees_j=state["segment_trees"][segment_j],
        metadata_index=pair_meta,
        phylogeny_config=state["phylogeny_config"],
        candidate_assemblies=candidates,
    )
    return screening, conflicts


def run_permutation_control(
    segment: str,
    segment_trees: dict[str, SegmentTrees],
    metadata_index: MetadataIndex,
    phylogeny_config: PhylogenyConfig,
    screening_config: ScreeningConfig | None = None,
    seed: int = 20251215,
    strata: dict[str, str] | None = None,
    segment_matrices: dict[str, SegmentDistanceMatrix] | None = None,
    jobs: int = 1,
    progress: bool = False,
) -> PermutationControlResult:
    """Shuffle one segment's mapping and measure what the pipeline then reports.

    Screening is **not** bypassed here, which is the point of this control: the
    two compared trees stay genuinely different, so the distances differ and the
    screening metrics have something to measure. Split confirmation is then
    restricted to the assemblies screening flagged, exactly as in production, so
    the reported conflicts are the false-positive rate of the pipeline as it
    actually runs, while ``screening_results`` carries the unfiltered null
    distribution of the screening metrics themselves.

    Parameters
    ----------
    segment : str
        Segment whose assembly-to-tip mapping is shuffled.
    segment_trees : dict[str, SegmentTrees]
        Loaded trees for every segment. Left unmodified; the shuffle touches the
        mapping, never a tree.
    metadata_index : MetadataIndex
        Source index, left unmodified.
    phylogeny_config : PhylogenyConfig
        Active stringency profile.
    screening_config : ScreeningConfig, optional
        Screening thresholds. Defaults to the production settings.
    seed : int, optional
        Seed for the shuffle (default: 20251215).
    strata : dict[str, str] or None, optional
        Stratum label per assembly, as for :func:`permute_assembly_tips`.
    segment_matrices : dict[str, SegmentDistanceMatrix] or None, optional
        Precomputed tip-space patristic matrices. They depend on the trees
        alone, never on the mapping, so one set serves every segment and seed;
        any that are missing are computed here.
    jobs : int, optional
        Worker processes, one pair per task.
    progress : bool, optional
        Whether to render a progress bar over the pairs.

    Returns
    -------
    PermutationControlResult
        The null observations, the false-positive rate by threshold, and the
        diagnostics that say whether the shuffle moved anything.

    Raises
    ------
    ValueError
        If ``segment`` has no loaded trees.
    """
    if segment not in segment_trees:
        available = ", ".join(sorted(segment_trees))
        raise ValueError(
            f"Segment '{segment}' has no loaded trees. Available: {available}"
        )

    permuted, diagnostics = permute_assembly_tips(
        metadata_index, segment, seed=seed, strata=strata
    )
    if not diagnostics.tip_multiset_preserved:
        raise ValueError(
            f"Permutation of '{segment}' did not preserve the tip multiset; "
            "the run would not be a null."
        )
    LOGGER.info(
        "Permuted %s (seed %d): %d/%d assemblies displaced (%.1f%%) across "
        "%d strata, %d of them movable",
        segment,
        seed,
        diagnostics.n_displaced,
        diagnostics.n_assemblies,
        100.0 * diagnostics.displaced_fraction,
        diagnostics.n_strata,
        diagnostics.n_movable_strata,
    )

    others = sorted(
        seg
        for seg in segment_trees
        if seg != segment and seg in metadata_index.tip_to_assemblies
    )
    # Sorted within the pair, as the production stages label them, so these
    # records join against pairwise_metrics.tsv without re-keying.
    pairs: tuple[tuple[str, str], ...] = tuple(
        (min(segment, other), max(segment, other)) for other in others
    )

    matrices = segment_matrices if segment_matrices is not None else {}
    missing = [seg for pair in pairs for seg in pair if seg not in matrices]
    if missing:
        matrices = dict(matrices)
        for seg in sorted(set(missing)):
            matrices[seg] = compute_patristic_matrix(segment_trees[seg])

    # One task per pair, rather than one stage call per pair: the stage
    # functions parallelise over pairs, and a star of pairs around one segment
    # gives them a single task each, which leaves every worker but one idle.
    # Dispatching here is what puts the cores to work.
    set_worker_state(
        permutation={
            "metadata_index": permuted,
            "segment_trees": segment_trees,
            "segment_matrices": matrices,
            "screening_config": screening_config or ScreeningConfig(),
            "phylogeny_config": phylogeny_config,
        }
    )
    try:
        pair_outcomes = list(
            map_tasks(
                _permutation_pair_task,
                list(pairs),
                jobs=jobs,
                label=f"Permutation control {segment}/{seed}",
                progress=progress,
                detail_fn=lambda task: f"{task[0]}/{task[1]}",
            )
        )
    finally:
        clear_worker_state()

    screening_results: list[PairwiseScreeningResult] = []
    conflicts: list[PairwiseSplitConflict] = []
    candidates: set[str] = set()
    for (seg_i, seg_j), (pair_screening, pair_conflicts) in zip(
        pairs, pair_outcomes, strict=True
    ):
        screening_results.extend(pair_screening)
        conflicts.extend(pair_conflicts)
        flagged = {r.assembly for r in pair_screening if r.is_candidate}
        candidates.update(flagged)
        LOGGER.info(
            "  %s/%s: %d screened, %d flagged, %d conflicts",
            seg_i,
            seg_j,
            len(pair_screening),
            len(flagged),
            len(pair_conflicts),
        )

    return PermutationControlResult(
        segment=segment,
        seed=seed,
        pairs=pairs,
        n_assemblies=diagnostics.n_assemblies,
        screening_results=screening_results,
        conflicts=conflicts,
        n_candidates=len(candidates),
        fpr_table=build_fpr_table(conflicts, diagnostics.n_assemblies),
        diagnostics=diagnostics,
    )


def permutation_null_quantiles(
    result: PermutationControlResult,
    quantiles: tuple[float, ...] = (
        0.001,
        0.01,
        0.05,
        0.10,
        0.25,
        0.50,
        0.75,
        0.90,
        0.95,
        0.99,
    ),
) -> pd.DataFrame:
    """Quantiles of the screening metrics under the null.

    Section 4 step 2c asks for thresholds calibrated from the permutation null
    rather than the fixed 0.50 and 0.80. These are the numbers that calibration
    reads: the lower tail for the metrics a call sits *below* (k-NN overlap,
    Spearman rho) and the upper tail for the one it sits *above* (patristic
    divergence), reported together with the share of null observations the
    production thresholds flag.

    Parameters
    ----------
    result : PermutationControlResult
        A finished permutation run.
    quantiles : tuple[float, ...], optional
        Lower-tail quantiles to report. The complement is reported for
        ``patristic_divergence``. The tuple runs past the median because the
        production ``knn_overlap_threshold`` is set from the 95th percentile of
        this distribution (see ``config/default_config.yaml``), so that
        percentile has to appear in the table the threshold cites.

    Returns
    -------
    pd.DataFrame
        One row per metric and quantile, with columns ``segment``, ``seed``,
        ``metric``, ``quantile``, ``value`` and ``n``.
    """
    frame = pd.DataFrame(
        {
            "knn_overlap": [r.knn_overlap for r in result.screening_results],
            "spearman_rho": [r.spearman_rho for r in result.screening_results],
            "patristic_divergence": [
                r.patristic_divergence for r in result.screening_results
            ],
        }
    )
    rows: list[dict[str, object]] = []
    for metric in frame.columns:
        values = frame[metric].to_numpy(dtype=np.float64)
        values = values[~np.isnan(values)]
        for q in quantiles:
            # Divergence is read from above: a call needs a large one, so the
            # null's upper tail is what a threshold has to clear.
            probe = 1.0 - q if metric == "patristic_divergence" else q
            rows.append(
                {
                    "segment": result.segment,
                    "seed": result.seed,
                    "metric": metric,
                    "quantile": probe,
                    "value": float(np.quantile(values, probe)) if values.size else float("nan"),
                    "n": int(values.size),
                }
            )
    return pd.DataFrame(rows)
