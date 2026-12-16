#!/usr/bin/env python3
"""Diff two ``reassortment_calls.tsv`` files per assembly, not only by count.

Section 7 of ``docs/call_quality_plan.md`` requires that call sets be diffed
rather than counted, since equal totals can hide offsetting movements.

Examples
--------
::

    python scripts/compare_calls.py --before out_a/reassortment_calls.tsv \\
        --after out_b/reassortment_calls.tsv
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


def build_parser() -> argparse.ArgumentParser:
    """Construct the command-line argument parser.

    Returns
    -------
    argparse.ArgumentParser
        Configured argument parser.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--before", type=Path, required=True, help="Baseline calls table.")
    parser.add_argument("--after", type=Path, required=True, help="Comparison calls table.")
    parser.add_argument(
        "--key", type=str, default="assembly_id", help="Join key (default: assembly_id)."
    )
    return parser


def compare(before: pd.DataFrame, after: pd.DataFrame, key: str) -> str:
    """Render a per-assembly comparison of two call tables.

    Parameters
    ----------
    before : pd.DataFrame
        Baseline calls.
    after : pd.DataFrame
        Comparison calls.
    key : str
        Column joining the two tables.

    Returns
    -------
    str
        Human-readable report of status totals and per-assembly transitions.
    """
    lines: list[str] = []
    lines.append(f"assemblies: before={len(before):,} after={len(after):,}")

    for name, frame in (("before", before), ("after", after)):
        counts = frame["status"].value_counts()
        total = len(frame)
        lines.append(f"\n{name} status totals:")
        for status, count in counts.items():
            lines.append(f"  {status:<30} {count:>8,}  {count / total:6.2%}")

    merged = before[[key, "status", "reason"]].merge(
        after[[key, "status", "reason"]], on=key, how="outer", suffixes=("_before", "_after")
    )
    moved = merged[merged["status_before"] != merged["status_after"]]
    lines.append(f"\nassemblies whose status moved: {len(moved):,} of {len(merged):,}")

    if not moved.empty:
        transitions = (
            moved.groupby(["status_before", "status_after"]).size().sort_values(ascending=False)
        )
        lines.append("\ntransitions:")
        for (src, dst), count in transitions.items():
            lines.append(f"  {src} -> {dst}: {count:,}")

    if "partition_ambiguous" in after.columns:
        ambiguous = int(after["partition_ambiguous"].astype(str).str.lower().eq("true").sum())
        lines.append(f"\nafter: partition_ambiguous on {ambiguous:,} assemblies")

    for col in ("unanalysed_segments", "discordant_segments"):
        if col in after.columns:
            non_empty = int(after[col].fillna("").astype(str).str.len().gt(0).sum())
            lines.append(f"after: non-empty {col} on {non_empty:,} assemblies")

    reassortant = after[after["status"].str.startswith("Reassortant")]
    if not reassortant.empty and "discordant_segments" in reassortant.columns:
        empty_discordant = int(
            reassortant["discordant_segments"].fillna("").astype(str).str.len().eq(0).sum()
        )
        lines.append(
            f"after: Reassortant calls with an empty discordant set: {empty_discordant:,} "
            f"of {len(reassortant):,}"
        )

    return "\n".join(lines)


def main() -> int:
    """Entry point for the call comparison.

    Returns
    -------
    int
        Process exit code.
    """
    args = build_parser().parse_args()
    before = pd.read_csv(args.before, sep="\t", dtype=str, keep_default_na=False)
    after = pd.read_csv(args.after, sep="\t", dtype=str, keep_default_na=False)
    print(compare(before, after, args.key))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
