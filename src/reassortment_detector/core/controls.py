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

See ``docs/call_quality_plan.md`` section 3.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from reassortment_detector.config import PhylogenyConfig
from reassortment_detector.core.splits import (
    PairwiseSplitConflict,
    confirm_bootstrap_splits,
)
from reassortment_detector.io.forest import subset_forest
from reassortment_detector.io.metadata import MetadataIndex
from reassortment_detector.io.trees import SegmentTrees

#: Suffixes appended to the source segment name to label the two halves.
CONTROL_SUFFIX_A = "__half_a"
CONTROL_SUFFIX_B = "__half_b"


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
