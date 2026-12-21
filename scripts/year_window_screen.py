#!/usr/bin/env python3
"""Screen reassortment call rates by HA subtype across fixed year windows.

Replaces the single pre/post-2009 contrast with a trajectory. A floor estimated
from one side of a known event cannot be read as a background rate for the
other: 2009 is a pandemic year, pdm09 was itself a quadruple reassortant, and
the post-2009 swine H1N1 population is largely its reintroductions, so a split
at 2009 partly measures the pandemic with the pandemic as the divider
(``docs/call_quality_plan.md``, "one stratum clears its floor"). Windows show
the whole profile instead, and a rise that spans several windows is not an
artefact of where one line was drawn.

Stratification is by **HA subtype alone**. Genotype-by-host strata fragmented
the data to the point where 4 of 658 were estimable; HA subtype keeps the axis
that drives cross-lineage distance while leaving cells large enough to carry a
rate. The cost is that host is no longer held constant, so a subtype whose host
mix shifts across windows will move for that reason too — which is why
``--by-host`` can split any one subtype back out to check.

Windows are the six five-year bins from 1995 to 2024, counted back from 2020 as
requested. Genomes outside that span are not silently dropped: the excluded
counts are printed.

Examples
--------
::

    python scripts/year_window_screen.py \\
        --pairwise data/results/out_allyears/pairwise_metrics.tsv \\
        --metadata data/subsets/members_10pct.tsv \\
        --output data/results/year_window_screen.tsv
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import pandas as pd

from _intervals import normal_quantile, wilson_interval

ALL_SUBTYPES = "ALL (any HA)"


def build_parser() -> argparse.ArgumentParser:
    """Construct the command-line argument parser.

    Returns
    -------
    argparse.ArgumentParser
        Configured argument parser.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pairwise", type=Path, required=True)
    parser.add_argument("--metadata", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument(
        "--depth-table",
        type=Path,
        default=None,
        help="Table from scripts/compare_depth_measures.py, required when "
        "--depth-column names a topological measure.",
    )
    parser.add_argument("--depth-column", type=str, default="patristic_divergence")
    parser.add_argument(
        "--breadth-column",
        type=str,
        default="conflict_set_size",
        help="Breadth axis to threshold on. Use relative_breadth, from\n"
        "scripts/relative_metrics.py, for a density-relative cut.",
    )
    parser.add_argument("--support", type=float, default=95.0)
    parser.add_argument(
        "--breadth",
        type=float,
        default=5,
        help="Maximum conflict_set_size counted as a call (default: 5).",
    )
    parser.add_argument(
        "--depth",
        type=float,
        default=0.5,
        help="Minimum depth counted as a call (default: 0.5).",
    )
    parser.add_argument(
        "--window-width",
        type=int,
        default=5,
        help="Window width in years (default: 5).",
    )
    parser.add_argument(
        "--newest-start",
        type=int,
        default=2020,
        help="First year of the most recent window (default: 2020).",
    )
    parser.add_argument(
        "--oldest-start",
        type=int,
        default=1995,
        help="First year of the oldest window (default: 1995).",
    )
    parser.add_argument(
        "--min-n",
        type=int,
        default=30,
        help="Smallest cell that carries a reported rate (default: 30).",
    )
    parser.add_argument(
        "--confidence", type=float, default=0.95, help="Interval coverage."
    )
    parser.add_argument(
        "--by-host",
        type=str,
        default=None,
        help="Split one HA subtype by host as a confounding check, e.g. H1.",
    )
    return parser


def window_starts(newest: int, oldest: int, width: int) -> list[int]:
    """Enumerate window start years, counted back from the newest.

    Parameters
    ----------
    newest : int
        First year of the most recent window.
    oldest : int
        First year of the oldest window.
    width : int
        Window width in years.

    Returns
    -------
    list[int]
        Start years in ascending order.
    """
    starts = list(range(newest, oldest - 1, -width))
    return sorted(starts)


def load_subtypes(path: Path) -> pd.DataFrame:
    """Reduce the membership table to one row per assembly, keyed on HA subtype.

    An assembly whose segments disagree on HA subtype is a mixed-subtype
    co-infection with no single HA, so it goes to ``MIXED`` rather than being
    assigned the first segment's value by row order. A blank HA becomes
    ``(unknown)`` rather than vanishing.

    Parameters
    ----------
    path : Path
        Subset membership table.

    Returns
    -------
    pd.DataFrame
        Indexed by assembly, with ``year``, ``ha`` and ``host``.
    """
    frame = pd.read_csv(path, sep="\t", keep_default_na=False)
    frame["year"] = pd.to_numeric(
        frame["collection_date"].astype(str).str[:4], errors="coerce"
    )
    per_assembly = frame.groupby("assembly").agg(
        year=("year", "min"),
        ha=("ha_subtype", "first"),
        host=("host", "first"),
        n_ha=("ha_subtype", "nunique"),
    )
    per_assembly = per_assembly[per_assembly["year"].notna()].copy()
    ha = per_assembly["ha"].astype(str).str.strip()
    ha = ha.mask(ha == "", "(unknown)")
    per_assembly["ha"] = ha.mask(per_assembly["n_ha"] > 1, "MIXED")
    return per_assembly


def load_called_assemblies(
    pairwise: Path,
    support: float,
    breadth: float,
    depth: float,
    depth_column: str,
    depth_table: Path | None,
    breadth_column: str = "conflict_set_size",
) -> tuple[set[str], int]:
    """Return the assemblies a given threshold calls, and the conflict count.

    Parameters
    ----------
    pairwise : Path
        ``pairwise_metrics.tsv``.
    support : float
        UFBoot support threshold.
    breadth : float
        Maximum value of ``breadth_column``.
    depth : float
        Minimum depth.
    depth_column : str
        Depth axis.
    depth_table : Path | None
        Table carrying the axis, when it is not in the pairwise table.
    breadth_column : str, optional
        Breadth axis, read from ``depth_table`` when absent from the pairwise
        table.

    Returns
    -------
    tuple[set[str], int]
        Called assembly ids, and how many conflicts were considered.

    Raises
    ------
    SystemExit
        If the depth column is absent from both tables.
    """
    # keep_default_na=False matters: the NA segment would otherwise parse as a
    # missing value.
    frame = pd.read_csv(pairwise, sep="\t", keep_default_na=False)
    for col in ("ufboot_support", "patristic_divergence", "conflict_set_size"):
        frame[col] = pd.to_numeric(frame[col], errors="coerce")
    conflicts = frame[frame["ufboot_support"] >= support - 1e-9].copy()

    wanted = [c for c in (depth_column, breadth_column) if c not in conflicts.columns]
    if wanted:
        if depth_table is None:
            raise SystemExit(
                f"{wanted} not in {pairwise}; pass --depth-table from "
                "scripts/relative_metrics.py or compare_depth_measures.py"
            )
        extra = pd.read_csv(depth_table, sep="\t", keep_default_na=False)
        missing = [c for c in wanted if c not in extra.columns]
        if missing:
            raise SystemExit(f"{missing} not in {depth_table}")
        for col in wanted:
            extra[col] = pd.to_numeric(extra[col], errors="coerce")
        keys = ["assembly_id", "segment_i", "segment_j"]
        conflicts = conflicts.merge(extra[keys + wanted], on=keys, how="inner")

    kept = conflicts[
        (conflicts[breadth_column] <= breadth)
        & (conflicts[depth_column] >= depth - 1e-12)
    ]
    return set(kept["assembly_id"]), len(conflicts)


def screen(
    assemblies: pd.DataFrame,
    called: set[str],
    starts: list[int],
    width: int,
    min_n: int,
    z: float,
    group_column: str = "ha",
) -> pd.DataFrame:
    """Call rate per group and window, with Wilson intervals.

    Parameters
    ----------
    assemblies : pd.DataFrame
        Per-assembly table from :func:`load_subtypes`.
    called : set[str]
        Assemblies the threshold calls.
    starts : list[int]
        Window start years.
    width : int
        Window width in years.
    min_n : int
        Smallest cell that carries a reported rate.
    z : float
        Two-sided normal quantile.
    group_column : str, optional
        Column to stratify on (default ``"ha"``).

    Returns
    -------
    pd.DataFrame
        One row per group and window.
    """
    rows: list[dict[str, object]] = []
    groups = sorted(assemblies[group_column].unique())
    for start in starts:
        end = start + width - 1
        in_window = assemblies[
            (assemblies["year"] >= start) & (assemblies["year"] <= end)
        ]
        for group in [ALL_SUBTYPES, *groups]:
            cell = (
                in_window
                if group == ALL_SUBTYPES
                else in_window[in_window[group_column] == group]
            )
            n = len(cell)
            hits = len(set(cell.index) & called)
            lo, hi = wilson_interval(hits, n, z)
            rows.append(
                {
                    "group": group,
                    "window": f"{start}-{end}",
                    "window_start": start,
                    "n": n,
                    "called": hits,
                    "rate_pct": round(100 * hits / n, 3) if n else float("nan"),
                    "ci_lo": round(lo, 3),
                    "ci_hi": round(hi, 3),
                    "reportable": bool(n >= min_n),
                }
            )
    return pd.DataFrame(rows)


def pivot_rates(table: pd.DataFrame, min_n: int) -> pd.DataFrame:
    """Lay the screen out as groups by windows for reading.

    Cells below ``min_n`` print as ``n=<count>`` rather than a rate, so a
    thin cell is never mistaken for a measurement.

    Parameters
    ----------
    table : pd.DataFrame
        Output of :func:`screen`.
    min_n : int
        Smallest cell that carries a reported rate.

    Returns
    -------
    pd.DataFrame
        Groups as rows, windows as columns.
    """

    def cell(row: pd.Series) -> str:
        if row["n"] == 0:
            return "-"
        if not row["reportable"]:
            return f"(n={int(row['n'])})"
        return f"{row['rate_pct']:.1f}% [{int(row['n'])}]"

    shaped = table.assign(text=table.apply(cell, axis=1))
    wide = shaped.pivot(index="group", columns="window", values="text").fillna("-")
    order = [ALL_SUBTYPES] + sorted(g for g in wide.index if g != ALL_SUBTYPES)
    return wide.loc[order]


def main() -> int:
    """Entry point for the year-window screen.

    Returns
    -------
    int
        Process exit code.
    """
    args = build_parser().parse_args()
    z = normal_quantile(args.confidence)
    starts = window_starts(args.newest_start, args.oldest_start, args.window_width)
    span_lo, span_hi = starts[0], starts[-1] + args.window_width - 1

    assemblies = load_subtypes(args.metadata)
    called, n_conflicts = load_called_assemblies(
        args.pairwise,
        args.support,
        args.breadth,
        args.depth,
        args.depth_column,
        args.depth_table,
        args.breadth_column,
    )

    outside_old = int((assemblies["year"] < span_lo).sum())
    outside_new = int((assemblies["year"] > span_hi).sum())
    print(
        f"{n_conflicts:,} conflicts at UFBoot >= {args.support:g}; "
        f"call = {args.breadth_column} <= {args.breadth:g} and "
        f"{args.depth_column} >= {args.depth:g}, "
        f"which calls {len(called):,} assemblies overall"
    )
    print(
        f"windows: {len(starts)} x {args.window_width}y covering {span_lo}-{span_hi}; "
        f"outside the span and therefore not shown: {outside_old:,} before "
        f"{span_lo}, {outside_new:,} after {span_hi}"
    )
    print(f"cells below n = {args.min_n} print as (n=count), not as a rate\n")

    table = screen(
        assemblies, called, starts, args.window_width, args.min_n, z, "ha"
    )
    print("call rate by HA subtype and window  —  rate [n]\n")
    print(pivot_rates(table, args.min_n).to_string())

    reportable = table[table.reportable & (table.group != ALL_SUBTYPES)]
    print(
        f"\n{len(reportable)} of {len(table) - len(starts)} subtype-window cells "
        f"carry n >= {args.min_n}."
    )
    print(trend_note(table, args.min_n))

    if args.by_host is not None:
        subset = assemblies[assemblies["ha"] == args.by_host]
        if subset.empty:
            print(f"\nno assemblies with HA subtype {args.by_host!r}")
        else:
            print(
                f"\n--- {args.by_host} split by host, as a confounding check "
                "(the subtype rows above hold host mixed) ---\n"
            )
            by_host = screen(
                subset, called, starts, args.window_width, args.min_n, z, "host"
            )
            print(pivot_rates(by_host, args.min_n).to_string())

    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        table.to_csv(args.output, sep="\t", index=False)
        print(f"\nwrote {args.output} ({len(table):,} rows)")
    return 0


def trend_note(table: pd.DataFrame, min_n: int) -> str:
    """Report, per subtype, whether the oldest and newest usable windows differ.

    Deliberately compares only the two end windows and only where both are
    usable: with six windows and no model, any stronger claim about shape would
    be reading noise.

    Parameters
    ----------
    table : pd.DataFrame
        Output of :func:`screen`.
    min_n : int
        Smallest cell that carries a reported rate.

    Returns
    -------
    str
        A printable block.
    """
    usable = table[table.reportable]
    lines = ["", "end-to-end change, where both end windows carry n >= "
             f"{min_n} (non-overlapping intervals only):"]
    found = False
    for group, rows in usable.groupby("group"):
        rows = rows.sort_values("window_start")
        if len(rows) < 2:
            continue
        first, last = rows.iloc[0], rows.iloc[-1]
        overlap = not (first.ci_hi < last.ci_lo or last.ci_hi < first.ci_lo)
        if overlap:
            continue
        found = True
        direction = "up" if last.rate_pct > first.rate_pct else "down"
        lines.append(
            f"  {group:<12} {first.window} {first.rate_pct:5.1f}%  ->  "
            f"{last.window} {last.rate_pct:5.1f}%   {direction}"
        )
    if not found:
        lines.append("  none: no subtype's end windows have separated intervals.")
    return "\n".join(lines)


if __name__ == "__main__":
    raise SystemExit(main())
