#!/usr/bin/env python3
"""Draw a seeded assembly-level subset of the metadata table.

Sampling is at the *assembly* level: every sampled assembly keeps all of its
segment rows, so no assembly is left partially represented. Pass
``--segments`` to additionally restrict the rows to the segments being
analysed; this is a separate decision from sampling and is no longer required
for a correct partition (see ``docs/call_quality_plan.md`` section 6, defect
5a), but it is kept available for reproducing earlier runs.

Examples
--------
Reproduce the 10% subset behind section 0 of the plan::

    python scripts/make_subset.py \\
        --metadata data/raw/members.tsv \\
        --output data/subsets/members_10pct.tsv \\
        --fraction 0.10 --seed 20251215
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def build_parser() -> argparse.ArgumentParser:
    """Construct the command-line argument parser.

    Returns
    -------
    argparse.ArgumentParser
        Configured argument parser.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metadata", type=Path, required=True, help="Input metadata table.")
    parser.add_argument("--output", type=Path, required=True, help="Destination table.")
    parser.add_argument(
        "--fraction",
        type=float,
        default=0.10,
        help="Fraction of assemblies to retain, in (0, 1] (default: 0.10).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=20251215,
        help="Seed for the assembly sample (default: 20251215).",
    )
    parser.add_argument(
        "--segments",
        type=str,
        default=None,
        help=(
            "Optional comma-separated segments to retain, e.g. 'MP,NS,NP'. "
            "Omit to keep every segment of each sampled assembly."
        ),
    )
    parser.add_argument(
        "--delimiter", type=str, default="\t", help="Column delimiter (default: tab)."
    )
    return parser


def draw_subset(
    records: pd.DataFrame,
    fraction: float,
    seed: int,
    segments: tuple[str, ...] | None = None,
) -> pd.DataFrame:
    """Sample whole assemblies and optionally restrict to given segments.

    Parameters
    ----------
    records : pd.DataFrame
        Metadata rows carrying ``assembly`` and ``segment`` columns.
    fraction : float
        Fraction of distinct assemblies to retain, in ``(0, 1]``.
    seed : int
        Seed for the assembly draw.
    segments : tuple[str, ...] or None, optional
        Segments to retain. ``None`` keeps all of them.

    Returns
    -------
    pd.DataFrame
        Subset rows, ordered as in the input.

    Raises
    ------
    ValueError
        If ``fraction`` is outside ``(0, 1]`` or a requested segment is absent.
    """
    if not 0.0 < fraction <= 1.0:
        raise ValueError(f"--fraction must lie in (0, 1]; got {fraction}")

    if segments is not None:
        missing = sorted(set(segments) - set(records["segment"].unique()))
        if missing:
            raise ValueError(f"Segments absent from the metadata: {', '.join(missing)}")

    assemblies = np.sort(records["assembly"].dropna().unique())
    n_keep = max(1, int(round(len(assemblies) * fraction)))
    rng = np.random.default_rng(seed)
    kept = set(rng.choice(assemblies, size=n_keep, replace=False).tolist())

    subset = records[records["assembly"].isin(kept)]
    if segments is not None:
        subset = subset[subset["segment"].isin(set(segments))]
    return subset


def main() -> int:
    """Entry point for the subset sampler.

    Returns
    -------
    int
        Process exit code.
    """
    args = build_parser().parse_args()
    segments = (
        tuple(seg.strip() for seg in args.segments.split(",") if seg.strip())
        if args.segments
        else None
    )

    records = pd.read_csv(args.metadata, sep=args.delimiter, dtype=str, keep_default_na=False)
    subset = draw_subset(records, args.fraction, args.seed, segments)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    subset.to_csv(args.output, sep=args.delimiter, index=False)

    print(
        f"{args.output}: {len(subset):,} rows, "
        f"{subset['assembly'].nunique():,} assemblies, "
        f"{subset['segment'].nunique()} segments (seed {args.seed})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
