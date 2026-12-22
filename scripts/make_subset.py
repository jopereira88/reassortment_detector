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
        "--include",
        type=Path,
        default=None,
        help=(
            "Table (tab-delimited, with an 'assembly' column) or plain list of "
            "assemblies to add to the seeded draw, so the validation panel is "
            "always present. The draw itself is unchanged: the same seed gives "
            "the same sample, plus these. Fails if any is absent from the metadata."
        ),
    )
    parser.add_argument(
        "--delimiter", type=str, default="\t", help="Column delimiter (default: tab)."
    )
    return parser


def read_include(path: Path) -> set[str]:
    """Read assembly ids to force into the subset.

    Parameters
    ----------
    path : Path
        A tab-delimited table with an ``assembly`` column, or a plain list with
        one assembly per line. Blank lines and lines starting with ``#`` are
        ignored in the list form.

    Returns
    -------
    set[str]
        Assembly ids.

    Raises
    ------
    ValueError
        If the file holds no assemblies.
    """
    lines = [
        line.rstrip("\n")
        for line in path.read_text().splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    ]
    if lines and "assembly" in lines[0].split("\t"):
        column = lines[0].split("\t").index("assembly")
        ids = {row.split("\t")[column].strip() for row in lines[1:]}
    else:
        ids = {line.split("\t")[0].strip() for line in lines}
    ids.discard("")
    if not ids:
        raise ValueError(f"No assemblies found in {path}")
    return ids


def draw_subset(
    records: pd.DataFrame,
    fraction: float,
    seed: int,
    segments: tuple[str, ...] | None = None,
    include: set[str] | None = None,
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
    include : set[str] or None, optional
        Assemblies added to the draw whether or not it picked them. The draw
        is made first and independently of this set, so the sample for a given
        seed is the same with or without it.

    Returns
    -------
    pd.DataFrame
        Subset rows, ordered as in the input.

    Raises
    ------
    ValueError
        If ``fraction`` is outside ``(0, 1]``, a requested segment is absent, or
        an ``include`` assembly is not in ``records``.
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

    if include:
        absent = sorted(include - set(assemblies.tolist()))
        if absent:
            shown = ", ".join(absent[:5]) + (" ..." if len(absent) > 5 else "")
            raise ValueError(f"{len(absent)} --include assemblies not in the metadata: {shown}")
        kept |= include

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
    include = read_include(args.include) if args.include else None
    subset = draw_subset(records, args.fraction, args.seed, segments, include)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    subset.to_csv(args.output, sep=args.delimiter, index=False)

    print(
        f"{args.output}: {len(subset):,} rows, "
        f"{subset['assembly'].nunique():,} assemblies, "
        f"{subset['segment'].nunique()} segments (seed {args.seed})"
        + (f", {len(include):,} forced in" if include else "")
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
