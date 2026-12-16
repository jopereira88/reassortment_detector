#!/usr/bin/env python3
"""Summarise ``pairwise_metrics.tsv`` into one row per segment pair.

The per-assembly, per-pair table is the rawest form of the evidence: every
reassortment call is built from it. Collapsing it to one row per segment pair
shows which pairs drive the calls and how the metrics are distributed, before
any choice of statistic is made.

Reported per pair: how many assemblies were compared, how many conflict at the
profile threshold, and the distribution of each metric. Quantiles are given
rather than means because the k-NN and divergence distributions are strongly
skewed by tie groups.

Examples
--------
::

    python scripts/pair_summary.py --pairwise out/pairwise_metrics.tsv \\
        --output out/segment_pair_summary.tsv --threshold 95
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

#: Metric columns summarised by quantile, in report order.
METRIC_COLUMNS: tuple[str, ...] = (
    "ufboot_support",
    "patristic_divergence",
    "knn_overlap",
    "spearman_rho",
    "conflict_set_size",
)


def build_parser() -> argparse.ArgumentParser:
    """Construct the command-line argument parser.

    Returns
    -------
    argparse.ArgumentParser
        Configured argument parser.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--pairwise", type=Path, required=True, help="Path to pairwise_metrics.tsv."
    )
    parser.add_argument(
        "--output", type=Path, default=None, help="Write the summary table here."
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=95.0,
        help="UFBoot support threshold counted as a conflict (default: 95).",
    )
    parser.add_argument(
        "--matrix",
        action="store_true",
        help="Also print a segment-by-segment matrix of conflict rates.",
    )
    return parser


def summarise_pairs(pairwise: pd.DataFrame, threshold: float) -> pd.DataFrame:
    """Collapse the per-assembly table to one row per segment pair.

    Parameters
    ----------
    pairwise : pd.DataFrame
        Per-assembly, per-segment-pair metrics.
    threshold : float
        UFBoot support at or above which a row counts as a conflict.

    Returns
    -------
    pd.DataFrame
        One row per segment pair, sorted by descending conflict rate.
    """
    frame = pairwise.copy()
    for col in METRIC_COLUMNS:
        if col in frame.columns:
            frame[col] = pd.to_numeric(frame[col], errors="coerce")

    frame["pair"] = frame["segment_i"] + "/" + frame["segment_j"]
    frame["is_conflict"] = frame["ufboot_support"].fillna(0.0) >= threshold - 1e-9

    rows: list[dict[str, object]] = []
    for pair, group in frame.groupby("pair", sort=False):
        compared = len(group)
        conflicts = int(group["is_conflict"].sum())
        row: dict[str, object] = {
            "pair": pair,
            "segment_i": group["segment_i"].iloc[0],
            "segment_j": group["segment_j"].iloc[0],
            "assemblies_compared": compared,
            "conflicts": conflicts,
            "conflict_rate": round(conflicts / compared, 4) if compared else 0.0,
        }
        if "screening_candidate" in group.columns:
            flagged = group["screening_candidate"].astype(str).str.lower().eq("true")
            row["screening_flagged"] = int(flagged.sum())
            row["screening_flag_rate"] = (
                round(flagged.mean(), 4) if compared else 0.0
            )
        for col in METRIC_COLUMNS:
            if col not in group.columns:
                continue
            values = group[col].dropna()
            if values.empty:
                continue
            row[f"{col}_median"] = round(float(values.median()), 4)
            row[f"{col}_p95"] = round(float(values.quantile(0.95)), 4)
        rows.append(row)

    table = pd.DataFrame(rows)
    if not table.empty:
        table = table.sort_values("conflict_rate", ascending=False).reset_index(drop=True)
    return table


def conflict_matrix(summary: pd.DataFrame) -> pd.DataFrame:
    """Lay the pairwise conflict rates out as a symmetric segment matrix.

    Parameters
    ----------
    summary : pd.DataFrame
        Output of :func:`summarise_pairs`.

    Returns
    -------
    pd.DataFrame
        Segment-by-segment conflict rates, with an empty diagonal.
    """
    segments = sorted(set(summary["segment_i"]) | set(summary["segment_j"]))
    matrix = pd.DataFrame("", index=segments, columns=segments, dtype=object)
    for row in summary.itertuples(index=False):
        value = f"{row.conflict_rate:.3f}"
        matrix.loc[row.segment_i, row.segment_j] = value
        matrix.loc[row.segment_j, row.segment_i] = value
    return matrix


def main() -> int:
    """Entry point for the pair summary.

    Returns
    -------
    int
        Process exit code.
    """
    args = build_parser().parse_args()
    pairwise = pd.read_csv(args.pairwise, sep="\t", dtype=str, keep_default_na=False)
    summary = summarise_pairs(pairwise, args.threshold)

    print(f"{len(pairwise):,} comparisons over {len(summary)} segment pairs")
    print(f"conflict counted at UFBoot >= {args.threshold:g}\n")
    print(summary.to_string(index=False))

    if args.matrix:
        print("\nconflict rate by segment pair:\n")
        print(conflict_matrix(summary).to_string())

    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        summary.to_csv(args.output, sep="\t", index=False)
        print(f"\nwrote {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
