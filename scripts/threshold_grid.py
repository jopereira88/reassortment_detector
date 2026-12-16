#!/usr/bin/env python3
"""Explore depth and breadth thresholds over the per-pair comparison table.

Two axes, both already computed by the pipeline and neither currently used in
classification:

breadth
    ``conflict_set_size`` — how many assemblies the minimal conflict set
    implicates. A conflict covering one assembly is specific to that genome; one
    covering hundreds is a property of a clade.
depth
    ``patristic_divergence`` — how far apart the assembly sits in the two
    segment trees. Large values mean the genome is placed in a genuinely
    different part of one tree; small values mean a boundary wobble.

The two are *negatively* correlated in this dataset, so they separate different
phenomena rather than restating one. Four quadrants follow, and they line up
with the chronological baseline's event-versus-inheritance distinction:

===============  =============================================================
narrow + deep    one genome displaced a long way — a candidate reassortment
                 event
broad + deep     a whole clade displaced — an established reassortant lineage,
                 inherited rather than a new event
broad + shallow  many genomes barely displaced — clade boundary noise
narrow + shallow one genome barely displaced — sampling noise
===============  =============================================================

Caveat on depth: ``patristic_divergence`` is a cross-segment distance taken over
k-nearest-neighbour sets, and those neighbourhoods are inflated by tie groups
(see ``docs/call_quality_plan.md`` section 0). It is the best depth proxy
currently available, not a node depth, and a true depth measure would come from
the node at which the two placements diverge.

Examples
--------
::

    python scripts/threshold_grid.py --pairwise out/pairwise_metrics.tsv --quadrants
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

DEFAULT_BREADTH: tuple[int, ...] = (1, 2, 5, 10, 50, 100, 500)
DEFAULT_DEPTH: tuple[float, ...] = (0.0, 0.015, 0.05, 0.1, 0.5, 1.0, 2.0)


def build_parser() -> argparse.ArgumentParser:
    """Construct the command-line argument parser.

    Returns
    -------
    argparse.ArgumentParser
        Configured argument parser.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pairwise", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument(
        "--support",
        type=float,
        default=95.0,
        help="UFBoot support threshold defining a conflict (default: 95).",
    )
    parser.add_argument(
        "--breadth",
        type=int,
        nargs="+",
        default=list(DEFAULT_BREADTH),
        help="Maximum conflict_set_size values to test.",
    )
    parser.add_argument(
        "--depth",
        type=float,
        nargs="+",
        default=list(DEFAULT_DEPTH),
        help="Minimum patristic_divergence values to test.",
    )
    parser.add_argument(
        "--per-assembly",
        action="store_true",
        help="Count distinct assemblies retained rather than comparisons.",
    )
    parser.add_argument(
        "--quadrants",
        action="store_true",
        help="Also print the four-quadrant breakdown.",
    )
    parser.add_argument(
        "--by-pair",
        action="store_true",
        help="Break the surviving calls down by segment pair.",
    )
    return parser


def load_conflicts(path: Path, support: float) -> pd.DataFrame:
    """Load the pairwise table and keep rows that count as conflicts.

    Parameters
    ----------
    path : Path
        Path to ``pairwise_metrics.tsv``.
    support : float
        UFBoot support threshold at or above which a row is a conflict.

    Returns
    -------
    pd.DataFrame
        Conflicting comparisons with numeric metric columns.
    """
    # keep_default_na=False matters: the NA segment would otherwise parse as a
    # missing value.
    frame = pd.read_csv(path, sep="\t", keep_default_na=False)
    for col in ("ufboot_support", "patristic_divergence", "conflict_set_size"):
        frame[col] = pd.to_numeric(frame[col], errors="coerce")
    return frame[frame["ufboot_support"] >= support - 1e-9].copy()


def threshold_grid(
    conflicts: pd.DataFrame,
    breadths: list[int],
    depths: list[float],
    per_assembly: bool = False,
) -> pd.DataFrame:
    """Count calls surviving each ``(breadth <= B, depth >= D)`` combination.

    Parameters
    ----------
    conflicts : pd.DataFrame
        Conflicting comparisons.
    breadths : list[int]
        Maximum ``conflict_set_size`` values, as rows.
    depths : list[float]
        Minimum ``patristic_divergence`` values, as columns.
    per_assembly : bool, optional
        Count distinct assemblies instead of comparisons.

    Returns
    -------
    pd.DataFrame
        Counts indexed by breadth, with one column per depth threshold.
    """
    rows: dict[str, dict[str, int]] = {}
    for breadth in breadths:
        row: dict[str, int] = {}
        narrow = conflicts[conflicts["conflict_set_size"] <= breadth]
        for depth in depths:
            kept = narrow[narrow["patristic_divergence"] >= depth - 1e-12]
            row[f">={depth:g}"] = (
                kept["assembly_id"].nunique() if per_assembly else len(kept)
            )
        rows[f"<={breadth}"] = row
    return pd.DataFrame(rows).T


def quadrants(
    conflicts: pd.DataFrame,
    breadth_split: int = 5,
    depth_split: float = 0.5,
) -> pd.DataFrame:
    """Split conflicts into the four depth-by-breadth quadrants.

    Parameters
    ----------
    conflicts : pd.DataFrame
        Conflicting comparisons.
    breadth_split : int, optional
        Conflict sets of this size or smaller count as narrow (default ``5``).
    depth_split : float, optional
        Divergence at or above this counts as deep (default ``0.5``).

    Returns
    -------
    pd.DataFrame
        Counts, shares and the reading of each quadrant.
    """
    narrow = conflicts["conflict_set_size"] <= breadth_split
    deep = conflicts["patristic_divergence"] >= depth_split
    total = len(conflicts)

    spec = (
        ("narrow + deep", narrow & deep, "candidate reassortment event"),
        ("broad + deep", ~narrow & deep, "established reassortant lineage (inherited)"),
        ("broad + shallow", ~narrow & ~deep, "clade boundary noise"),
        ("narrow + shallow", narrow & ~deep, "sampling noise"),
    )
    return pd.DataFrame(
        [
            {
                "quadrant": name,
                "comparisons": int(mask.sum()),
                "share": round(float(mask.mean()), 4) if total else 0.0,
                "assemblies": conflicts.loc[mask, "assembly_id"].nunique(),
                "reading": reading,
            }
            for name, mask, reading in spec
        ]
    )


def main() -> int:
    """Entry point for the threshold exploration.

    Returns
    -------
    int
        Process exit code.
    """
    args = build_parser().parse_args()
    conflicts = load_conflicts(args.pairwise, args.support)

    unit = "assemblies" if args.per_assembly else "comparisons"
    print(f"{len(conflicts):,} conflicts at UFBoot >= {args.support:g}")
    print(f"\nretained {unit}: rows are breadth (conflict_set_size <=), "
          f"columns are depth (patristic_divergence >=)\n")
    grid = threshold_grid(conflicts, args.breadth, args.depth, args.per_assembly)
    print(grid.to_string())

    if args.quadrants:
        print("\nquadrants (narrow <= 5, deep >= 0.5):\n")
        print(quadrants(conflicts).to_string(index=False))

    if args.by_pair:
        narrow_deep = conflicts[
            (conflicts["conflict_set_size"] <= 5)
            & (conflicts["patristic_divergence"] >= 0.5)
        ]
        print("\nnarrow+deep calls by segment pair:\n")
        counts = (
            narrow_deep.groupby(["segment_i", "segment_j"]).size().sort_values(ascending=False)
        )
        print(counts.to_string())

    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        grid.to_csv(args.output, sep="\t")
        print(f"\nwrote {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
