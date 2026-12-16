"""Temporal windows over assemblies.

The classification baseline is chronological (``docs/call_quality_plan.md``
section 2): novelty is judged against what existed *before* a genome, never
against the dataset as a whole. That makes two windows necessary, and keeping
them distinct is the whole point of this module.

target window
    The assemblies being classified or measured.
reference window
    The assemblies a target is compared against. Always strictly earlier than
    the target genome, and **never** narrowed to the target window: filtering
    the input to a recent period would delete the very genomes that make an
    early target's constellation familiar, manufacturing novelty at the left
    edge of the window.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from reassortment_detector.io.metadata import MetadataIndex


@dataclass(frozen=True)
class AssemblyDates:
    """Collection dates resolved to one value per assembly.

    Parameters
    ----------
    dates : pd.Series
        Parsed ``datetime64`` collection date indexed by assembly id. Assemblies
        whose date could not be parsed are absent.
    years : pd.Series
        Integer collection year indexed by assembly id.
    imputed : pd.Series
        Boolean, ``True`` where the date was imputed from sibling segment rows
        rather than observed.
    undated : tuple[str, ...]
        Assemblies with no usable date; these cannot be placed in time and must
        not be silently treated as either recent or old.
    """

    dates: pd.Series
    years: pd.Series
    imputed: pd.Series
    undated: tuple[str, ...]


def resolve_assembly_dates(metadata_index: MetadataIndex) -> AssemblyDates:
    """Resolve one collection date per assembly from the metadata records.

    A date belongs to the isolate, so the assembly's rows are expected to
    agree; where they do not, the earliest is taken, which is the conservative
    choice for a window whose left edge decides what counts as prior.

    Parameters
    ----------
    metadata_index : MetadataIndex
        Indexed metadata carrying ``assembly`` and ``collection_date``.

    Returns
    -------
    AssemblyDates
        Per-assembly dates, years, imputation flags and the undated remainder.
    """
    records = metadata_index.records
    if records.empty:
        empty = pd.Series(dtype="datetime64[ns]")
        return AssemblyDates(empty, pd.Series(dtype="Int64"), pd.Series(dtype=bool), ())

    frame = records[["assembly", "collection_date"]].copy()
    frame["parsed"] = pd.to_datetime(
        frame["collection_date"], errors="coerce", format="mixed"
    )
    # Earliest row wins when an assembly's segments disagree.
    dates = frame.groupby("assembly")["parsed"].min()

    if "collection_date_imputed" in records.columns:
        imputed = records.groupby("assembly")["collection_date_imputed"].any()
    else:
        imputed = pd.Series(False, index=dates.index)

    undated = tuple(sorted(dates[dates.isna()].index.astype(str)))
    dated = dates.dropna()
    return AssemblyDates(
        dates=dated,
        years=dated.dt.year.astype("Int64"),
        imputed=imputed.reindex(dates.index).fillna(False),
        undated=undated,
    )


def select_target_assemblies(
    metadata_index: MetadataIndex,
    since: int | None = None,
    until: int | None = None,
) -> tuple[str, ...]:
    """Select the assemblies to classify, by collection year.

    This selects *targets only*. It does not and must not restrict the
    reference population: see the module docstring.

    Parameters
    ----------
    metadata_index : MetadataIndex
        Indexed metadata.
    since : int or None, optional
        Earliest collection year to classify, inclusive.
    until : int or None, optional
        Latest collection year to classify, inclusive.

    Returns
    -------
    tuple[str, ...]
        Sorted assembly ids inside the window. Undated assemblies are excluded,
        since they cannot be placed in time.
    """
    resolved = resolve_assembly_dates(metadata_index)
    years = resolved.years
    mask = pd.Series(True, index=years.index)
    if since is not None:
        mask &= years >= since
    if until is not None:
        mask &= years <= until
    return tuple(sorted(years[mask.fillna(False)].index.astype(str)))


def sliding_windows(
    start: int,
    end: int,
    width: int,
    step: int = 1,
) -> tuple[tuple[int, int], ...]:
    """Generate inclusive ``(since, until)`` year windows narrowing to the present.

    Parameters
    ----------
    start : int
        Earliest year to cover.
    end : int
        Latest year to cover, inclusive.
    width : int
        Window width in years.
    step : int, optional
        Years advanced between consecutive windows (default is ``1``).

    Returns
    -------
    tuple[tuple[int, int], ...]
        Windows ordered from earliest to latest.

    Raises
    ------
    ValueError
        If ``width`` or ``step`` is not positive, or ``end`` precedes ``start``.
    """
    if width <= 0:
        raise ValueError(f"width must be positive; got {width}")
    if step <= 0:
        raise ValueError(f"step must be positive; got {step}")
    if end < start:
        raise ValueError(f"end ({end}) precedes start ({start})")

    windows: list[tuple[int, int]] = []
    since = start
    while since + width - 1 <= end:
        windows.append((since, since + width - 1))
        since += step
    return tuple(windows)


def expanding_windows(
    start: int,
    end: int,
    step: int = 1,
) -> tuple[tuple[int, int], ...]:
    """Generate windows that share a fixed left edge and advance to the present.

    Useful for asking how calls change as more recent data is added while the
    historical reference stays fixed.

    Parameters
    ----------
    start : int
        Fixed earliest year.
    end : int
        Latest year to cover, inclusive.
    step : int, optional
        Years added per window (default is ``1``).

    Returns
    -------
    tuple[tuple[int, int], ...]
        Windows ordered from narrowest to widest.

    Raises
    ------
    ValueError
        If ``step`` is not positive or ``end`` precedes ``start``.
    """
    if step <= 0:
        raise ValueError(f"step must be positive; got {step}")
    if end < start:
        raise ValueError(f"end ({end}) precedes start ({start})")

    windows: list[tuple[int, int]] = []
    until = start
    while until <= end:
        windows.append((start, until))
        until += step
    if windows and windows[-1][1] != end:
        windows.append((start, end))
    return tuple(windows)
