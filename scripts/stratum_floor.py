#!/usr/bin/env python3
"""Calibrate each subtype-by-host stratum's pre-pandemic detection floor.

Treating every pre-2009 genome as a negative gives a 97.4% apparent
false-positive rate, but that measures population composition rather than the
method: the pre-2009 set is rich in diverse avian subtypes while the post-2009
set is H3N2-human heavy, and cross-lineage distance is what drives the signal
(``docs/call_quality_plan.md``, "The detection floor is a stratum property, not
a date"). The floor is also not a clean label set — it contains mixed-subtype
co-infections and reference genomes of pandemic reassortant lineages — so it is
a *blank*, not a negative control.

This script turns that blank into a per-stratum threshold. Within each
genotype-by-host stratum it estimates

floor
    the share of pre-split assemblies carrying at least one conflict that
    passes ``(breadth <= B, depth >= D)``;
post
    the same share among post-split assemblies;
excess
    post minus floor, in percentage points — what a call in that stratum is
    worth over its own background.

Each rate carries a Wilson score interval and each excess a Newcombe
hybrid-score interval, because the swine strata rest on 33-63 pre-split
genomes and a bare percentage hides that. Strata holding fewer than
``--min-n`` assemblies on either side are reported as ``unclassifiable``
rather than given a floor: the honest default is to refuse an estimate, not to
borrow a neighbouring stratum's.

Two depth axes are selectable. ``patristic_divergence`` is what the pipeline
reports; the topological measures from :mod:`reassortment_detector.core.depth`
are markedly less confounded with breadth and are read from the table that
``scripts/compare_depth_measures.py`` writes. The two disagree on about a
quarter of comparisons, so the axis changes which genomes are called and the
floor must be calibrated on whichever axis classification will use.

Examples
--------
::

    python scripts/stratum_floor.py \\
        --pairwise data/results/out_allyears/pairwise_metrics.tsv \\
        --metadata data/subsets/members_10pct.tsv \\
        --output data/results/stratum_floor.tsv

    python scripts/stratum_floor.py \\
        --pairwise data/results/out_allyears/pairwise_metrics.tsv \\
        --metadata data/subsets/members_10pct.tsv \\
        --depth-table data/results/depth_cmp_full.tsv \\
        --depth-column mrca_clade_fraction --depth 0.0 0.01 0.1 \\
        --output data/results/stratum_floor_mrca.tsv
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import pandas as pd

UNSTRATIFIED = "ALL (unstratified)"

#: ``(breadth_max, depth_min)`` pairs reported when none are given. The first
#: is the unfiltered rate, the second the plan's working quadrant boundary, the
#: third the tightened threshold under which the strata separate further.
DEFAULT_GRID: tuple[tuple[int, float], ...] = ((500, 0.0), (5, 0.5), (1, 5.0))


def build_parser() -> argparse.ArgumentParser:
    """Construct the command-line argument parser.

    Returns
    -------
    argparse.ArgumentParser
        Configured argument parser.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--pairwise",
        type=Path,
        required=True,
        help="pairwise_metrics.tsv from a run with no window, so the floor is "
        "classified too.",
    )
    parser.add_argument(
        "--metadata",
        type=Path,
        required=True,
        help="Subset membership table, for genotype, host and collection date.",
    )
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument(
        "--depth-table",
        type=Path,
        default=None,
        help="Table from scripts/compare_depth_measures.py, required when "
        "--depth-column names a topological measure.",
    )
    parser.add_argument(
        "--depth-column",
        type=str,
        default="patristic_divergence",
        help="Depth axis to threshold on (default: patristic_divergence).",
    )
    parser.add_argument(
        "--support",
        type=float,
        default=95.0,
        help="UFBoot support at or above which a comparison is a conflict.",
    )
    parser.add_argument(
        "--split-year",
        type=int,
        default=2009,
        help="Assemblies collected before this year form the floor.",
    )
    parser.add_argument(
        "--breadth",
        type=int,
        nargs="+",
        default=None,
        help="Maximum conflict_set_size values. Paired with --depth position "
        "by position; both default to the plan's three thresholds.",
    )
    parser.add_argument(
        "--depth",
        type=float,
        nargs="+",
        default=None,
        help="Minimum depth values, paired with --breadth.",
    )
    parser.add_argument(
        "--min-n",
        type=int,
        default=30,
        help="Smallest assembly count on either side of the split that still "
        "yields a floor estimate (default: 30).",
    )
    parser.add_argument(
        "--confidence",
        type=float,
        default=0.95,
        help="Interval coverage (default: 0.95).",
    )
    parser.add_argument(
        "--all-strata",
        action="store_true",
        help="Report every stratum, including those below --min-n, marked "
        "unclassifiable. Default reports those as a single summary line.",
    )
    return parser


def normal_quantile(coverage: float) -> float:
    """Return the two-sided normal quantile for a coverage level.

    Parameters
    ----------
    coverage : float
        Interval coverage, e.g. ``0.95``.

    Returns
    -------
    float
        The ``z`` such that a standard normal lies within ``+/-z`` with the
        given probability.
    """
    # Acklam's inverse-normal approximation, accurate to ~1e-9 over the range
    # of coverages this script is ever given; avoids a SciPy dependency.
    p = (1.0 + coverage) / 2.0
    a = (
        -3.969683028665376e01,
        2.209460984245205e02,
        -2.759285104469687e02,
        1.383577518672690e02,
        -3.066479806614716e01,
        2.506628277459239e00,
    )
    b = (
        -5.447609879822406e01,
        1.615858368580409e02,
        -1.556989798598866e02,
        6.680131188771972e01,
        -1.328068155288572e01,
    )
    c = (
        -7.784894002430293e-03,
        -3.223964580411365e-01,
        -2.400758277161838e00,
        -2.549732539343734e00,
        4.374664141464968e00,
        2.938163982698783e00,
    )
    d = (
        7.784695709041462e-03,
        3.224671290700398e-01,
        2.445134137142996e00,
        3.754408661907416e00,
    )
    low, high = 0.02425, 1 - 0.02425
    if p < low:
        q = math.sqrt(-2 * math.log(p))
        return (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / (
            (((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1
        )
    if p > high:
        q = math.sqrt(-2 * math.log(1 - p))
        return -(
            ((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]
        ) / ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1)
    q = p - 0.5
    r = q * q
    return (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q / (
        ((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1
    )


def wilson_interval(hits: int, total: int, z: float) -> tuple[float, float]:
    """Wilson score interval for a proportion, as percentages.

    Chosen over the Wald interval because several strata sit near 0% on
    33-111 genomes, where Wald gives intervals that cross zero or collapse to
    a point.

    Parameters
    ----------
    hits : int
        Successes.
    total : int
        Trials.
    z : float
        Two-sided normal quantile.

    Returns
    -------
    tuple[float, float]
        Lower and upper bound, in percent. ``(nan, nan)`` if ``total`` is 0.
    """
    if total == 0:
        return (float("nan"), float("nan"))
    phat = hits / total
    denom = 1.0 + z * z / total
    centre = (phat + z * z / (2 * total)) / denom
    halfwidth = (
        z * math.sqrt(phat * (1 - phat) / total + z * z / (4 * total * total)) / denom
    )
    return (100 * max(0.0, centre - halfwidth), 100 * min(1.0, centre + halfwidth))


def newcombe_interval(
    hits_a: int, total_a: int, hits_b: int, total_b: int, z: float
) -> tuple[float, float]:
    """Newcombe hybrid-score interval for a difference of proportions.

    Parameters
    ----------
    hits_a, total_a : int
        Successes and trials in the first group (here: post-split).
    hits_b, total_b : int
        Successes and trials in the second group (here: the floor).
    z : float
        Two-sided normal quantile.

    Returns
    -------
    tuple[float, float]
        Lower and upper bound on ``a - b``, in percentage points.
    """
    if total_a == 0 or total_b == 0:
        return (float("nan"), float("nan"))
    a_lo, a_hi = (v / 100 for v in wilson_interval(hits_a, total_a, z))
    b_lo, b_hi = (v / 100 for v in wilson_interval(hits_b, total_b, z))
    pa, pb = hits_a / total_a, hits_b / total_b
    lower = (pa - pb) - z * math.sqrt(
        a_lo * (1 - a_lo) / total_a + b_hi * (1 - b_hi) / total_b
    )
    upper = (pa - pb) + z * math.sqrt(
        a_hi * (1 - a_hi) / total_a + b_lo * (1 - b_lo) / total_b
    )
    return (100 * max(-1.0, lower), 100 * min(1.0, upper))


def load_strata(path: Path, split_year: int) -> pd.DataFrame:
    """Reduce the membership table to one row per assembly.

    An assembly's year is the earliest collection date over its segments, so a
    genome is never pushed above the split by one late-dated segment record.

    An assembly whose segments disagree on genotype or on HA/NA subtype is a
    mixed-subtype co-infection and has no single genotype. Taking the first
    segment's value would deal it into a clean stratum by row order, putting a
    known co-infection into the blank it is supposed to contaminate, so those
    assemblies go to a ``MIXED / <host>`` stratum of their own.

    Parameters
    ----------
    path : Path
        Subset membership table.
    split_year : int
        Assemblies collected before this year form the floor.

    Returns
    -------
    pd.DataFrame
        Indexed by assembly, with ``stratum`` and ``era`` columns. Assemblies
        with no parseable date are dropped.
    """
    frame = pd.read_csv(path, sep="\t", keep_default_na=False)
    frame["year"] = pd.to_numeric(
        frame["collection_date"].astype(str).str[:4], errors="coerce"
    )
    per_assembly = frame.groupby("assembly").agg(
        year=("year", "min"),
        genotype=("genotype", "first"),
        host=("host", "first"),
        n_genotype=("genotype", "nunique"),
        n_ha=("ha_subtype", "nunique"),
        n_na=("na_subtype", "nunique"),
    )
    per_assembly = per_assembly[per_assembly["year"].notna()].copy()
    mixed = (
        (per_assembly["n_genotype"] > 1)
        | (per_assembly["n_ha"] > 1)
        | (per_assembly["n_na"] > 1)
    )
    label = per_assembly["genotype"].astype(str).mask(mixed, "MIXED")
    per_assembly["stratum"] = label + " / " + per_assembly["host"].astype(str)
    per_assembly["era"] = (per_assembly["year"] >= split_year).map(
        {True: "post", False: "pre"}
    )
    return per_assembly


def load_conflicts(
    pairwise: Path,
    support: float,
    depth_column: str,
    depth_table: Path | None,
) -> pd.DataFrame:
    """Load conflicting comparisons carrying the requested depth axis.

    Parameters
    ----------
    pairwise : Path
        ``pairwise_metrics.tsv``.
    support : float
        UFBoot support threshold.
    depth_column : str
        Depth axis to carry.
    depth_table : Path | None
        Table from ``compare_depth_measures.py``, when the axis is topological.

    Returns
    -------
    pd.DataFrame
        Conflicts with ``assembly_id``, ``conflict_set_size`` and the depth
        column.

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

    if depth_column in conflicts.columns:
        return conflicts

    if depth_table is None:
        raise SystemExit(
            f"--depth-column {depth_column!r} is not in {pairwise}; pass "
            "--depth-table from scripts/compare_depth_measures.py"
        )
    depth = pd.read_csv(depth_table, sep="\t", keep_default_na=False)
    if depth_column not in depth.columns:
        raise SystemExit(f"--depth-column {depth_column!r} is not in {depth_table}")
    depth[depth_column] = pd.to_numeric(depth[depth_column], errors="coerce")
    keys = ["assembly_id", "segment_i", "segment_j"]
    merged = conflicts.merge(depth[keys + [depth_column]], on=keys, how="inner")
    missing = len(conflicts) - len(merged)
    if missing:
        print(
            f"note: {missing:,} of {len(conflicts):,} conflicts have no "
            f"{depth_column} and are dropped"
        )
    return merged


def floor_table(
    conflicts: pd.DataFrame,
    strata: pd.DataFrame,
    grid: list[tuple[int, float]],
    depth_column: str,
    min_n: int,
    z: float,
) -> pd.DataFrame:
    """Estimate each stratum's floor, post-split rate and excess.

    Parameters
    ----------
    conflicts : pd.DataFrame
        Conflicting comparisons.
    strata : pd.DataFrame
        Per-assembly stratum and era.
    grid : list[tuple[int, float]]
        ``(breadth_max, depth_min)`` thresholds.
    depth_column : str
        Depth axis being thresholded.
    min_n : int
        Smallest per-side count that still yields an estimate.
    z : float
        Two-sided normal quantile.

    Returns
    -------
    pd.DataFrame
        One row per stratum and threshold.
    """
    pre = {k: set(v) for k, v in strata[strata.era == "pre"].groupby("stratum").groups.items()}
    post = {k: set(v) for k, v in strata[strata.era == "post"].groupby("stratum").groups.items()}
    pre[UNSTRATIFIED] = set(strata.index[strata.era == "pre"])
    post[UNSTRATIFIED] = set(strata.index[strata.era == "post"])

    rows: list[dict[str, object]] = []
    for breadth, depth in grid:
        kept = conflicts[
            (conflicts["conflict_set_size"] <= breadth)
            & (conflicts[depth_column] >= depth - 1e-12)
        ]
        called = set(kept["assembly_id"])
        for stratum in sorted(set(pre) | set(post)):
            pre_ids, post_ids = pre.get(stratum, set()), post.get(stratum, set())
            n_pre, n_post = len(pre_ids), len(post_ids)
            hits_pre = len(pre_ids & called)
            hits_post = len(post_ids & called)
            estimable = n_pre >= min_n and n_post >= min_n
            floor_lo, floor_hi = wilson_interval(hits_pre, n_pre, z)
            excess_lo, excess_hi = newcombe_interval(
                hits_post, n_post, hits_pre, n_pre, z
            )
            rows.append(
                {
                    "stratum": stratum,
                    "breadth_max": breadth,
                    "depth_min": depth,
                    "n_pre": n_pre,
                    "n_post": n_post,
                    "floor_pct": round(100 * hits_pre / n_pre, 3) if n_pre else float("nan"),
                    "floor_lo": round(floor_lo, 3),
                    "floor_hi": round(floor_hi, 3),
                    "post_pct": round(100 * hits_post / n_post, 3) if n_post else float("nan"),
                    "excess_pp": (
                        round(100 * hits_post / n_post - 100 * hits_pre / n_pre, 3)
                        if n_pre and n_post
                        else float("nan")
                    ),
                    "excess_lo": round(excess_lo, 3),
                    "excess_hi": round(excess_hi, 3),
                    "verdict": verdict(estimable, excess_lo, excess_hi),
                }
            )
    return pd.DataFrame(rows)


def verdict(estimable: bool, excess_lo: float, excess_hi: float) -> str:
    """Name what a stratum's excess interval supports.

    Parameters
    ----------
    estimable : bool
        Whether both sides met ``--min-n``.
    excess_lo, excess_hi : float
        Bounds on the excess, in percentage points.

    Returns
    -------
    str
        ``unclassifiable`` when the stratum is too small to estimate a floor;
        ``excess`` or ``deficit`` when the interval excludes zero;
        ``indistinguishable`` when it spans zero.
    """
    if not estimable:
        return "unclassifiable"
    if math.isnan(excess_lo) or math.isnan(excess_hi):
        return "unclassifiable"
    if excess_lo > 0:
        return "excess"
    if excess_hi < 0:
        return "deficit"
    return "indistinguishable"


def coverage_report(table: pd.DataFrame, min_n: int) -> str:
    """Summarise how much of the dataset the floor gate can classify at all.

    The gate's reach is a result in its own right: a stratum that did not exist
    before the split can never have a floor, however much post-split data it
    holds, so the pre-split blank cannot reach emerging host jumps — which are
    the cases of most interest.

    Parameters
    ----------
    table : pd.DataFrame
        Output of :func:`floor_table`.
    min_n : int
        The gate that produced the verdicts.

    Returns
    -------
    str
        A printable paragraph.
    """
    one = table[table["breadth_max"] == table["breadth_max"].iloc[0]]
    strata = one[one["stratum"] != UNSTRATIFIED]
    estimable = strata[strata["verdict"] != "unclassifiable"]
    total_n = int(strata["n_pre"].sum() + strata["n_post"].sum())
    covered = int(estimable["n_pre"].sum() + estimable["n_post"].sum())
    no_blank = strata[strata["n_pre"] == 0]
    lines = [
        "",
        f"coverage of the n >= {min_n} gate: {len(estimable)} of {len(strata)} "
        f"strata estimable, holding {covered:,} of {total_n:,} assemblies "
        f"({100 * covered / total_n:.1f}%).",
        f"{len(no_blank)} strata have no pre-split genome at all "
        f"({int(no_blank['n_post'].sum()):,} assemblies): for those the floor "
        "does not exist rather than being imprecise.",
    ]
    if len(no_blank):
        biggest = no_blank.nlargest(3, "n_post")
        named = ", ".join(
            f"{r.stratum} (n={int(r.n_post)})" for r in biggest.itertuples()
        )
        lines.append(f"  largest: {named}")
    return "\n".join(lines)


def main() -> int:
    """Entry point for the floor calibration.

    Returns
    -------
    int
        Process exit code.
    """
    args = build_parser().parse_args()

    if (args.breadth is None) != (args.depth is None):
        raise SystemExit("--breadth and --depth must be given together")
    if args.breadth is None:
        grid = list(DEFAULT_GRID)
    else:
        if len(args.breadth) != len(args.depth):
            raise SystemExit(
                f"--breadth has {len(args.breadth)} values and --depth "
                f"{len(args.depth)}; they are paired position by position"
            )
        grid = list(zip(args.breadth, args.depth))

    z = normal_quantile(args.confidence)
    strata = load_strata(args.metadata, args.split_year)
    conflicts = load_conflicts(
        args.pairwise, args.support, args.depth_column, args.depth_table
    )
    print(
        f"{len(conflicts):,} conflicts at UFBoot >= {args.support:g}; "
        f"{len(strata):,} dated assemblies, "
        f"{int((strata.era == 'pre').sum()):,} before {args.split_year}"
    )
    print(f"depth axis: {args.depth_column}; floor gate: n >= {args.min_n} per side\n")

    table = floor_table(
        conflicts, strata, grid, args.depth_column, args.min_n, z
    )

    shown = table if args.all_strata else table[table.verdict != "unclassifiable"]
    cols = [
        "stratum",
        "breadth_max",
        "depth_min",
        "n_pre",
        "n_post",
        "floor_pct",
        "floor_lo",
        "floor_hi",
        "post_pct",
        "excess_pp",
        "excess_lo",
        "excess_hi",
        "verdict",
    ]
    print(shown[cols].to_string(index=False))

    print(coverage_report(table, args.min_n))
    if not args.all_strata:
        print("Pass --all-strata to list the unclassifiable strata.")

    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        table.to_csv(args.output, sep="\t", index=False)
        print(f"\nwrote {args.output} ({len(table):,} rows, all strata)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
