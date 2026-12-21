#!/usr/bin/env python3
"""Recompute each conflict's breadth and depth relative to its local scale.

Absolute thresholds drift with sampling effort: over five-year windows of this
dataset the median conflict breadth rises from 4-8 to 81 while the median
patristic divergence falls from 0.9 to 0.04, so ``breadth <= 5 and divergence
>= 0.5`` calls a 2005 genome and refuses its 2022 counterpart for reasons about
sequencing rather than biology.

This script writes the density-relative counterparts defined in
:mod:`reassortment_detector.core.density`:

relative_depth
    ``patristic_divergence`` over the height of the smallest clade around the
    assembly holding ``--neighbours`` tips — a displacement in units of the
    local neighbourhood's own diversity.
relative_breadth
    ``conflict_set_size`` over ``conflict_split_size``, the containing
    half-split emitted by the splits stage — the share of the clade the
    conflict was carved from, rather than a count that grows with how many
    relatives were sequenced. A local neighbourhood was tried as the
    denominator first and failed: the conflict set is counted over the whole
    tree while a neighbourhood is not, so the share saturated at its cap.

Local diversity is measured in segment *i*'s tree, the tree in which the
assembly's placement is being questioned. Local density is still reported, as a
descriptor of sampling effort, but no longer feeds breadth. The output joins
on
``(assembly_id, segment_i, segment_j)``, so it feeds
``scripts/year_window_screen.py`` through ``--depth-table`` and
``--breadth-column``.

Examples
--------
::

    python scripts/relative_metrics.py \\
        --pairwise data/results/out_allyears/pairwise_metrics.tsv \\
        --metadata data/subsets/members_10pct.tsv \\
        --trees-dir data/raw/trees \\
        --output data/results/relative_metrics.tsv
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
import treeswift

from reassortment_detector.config import MetadataConfig
from reassortment_detector.core.density import (
    build_scale_index,
    local_density,
    local_diversity,
    relative_breadth,
    relative_depth,
)
from reassortment_detector.core.depth import build_tree_index
from reassortment_detector.io.metadata import load_metadata

TREE_SUFFIXES = (".contree", ".treefile")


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
    parser.add_argument("--trees-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--delimiter", type=str, default="\t")
    parser.add_argument("--support", type=float, default=95.0)
    parser.add_argument(
        "--neighbours",
        type=int,
        default=10,
        help="Neighbourhood size for local diversity, in tips (default: 10). "
        "Matches scripts/compare_depth_measures.py.",
    )
    parser.add_argument(
        "--radius",
        type=float,
        default=0.01,
        help="Diversity radius for local density, in substitutions per site "
        "(default: 0.01).",
    )
    parser.add_argument(
        "--diversity-floor",
        type=float,
        default=1e-4,
        help="Smallest local diversity used as a divisor, so an identical "
        "neighbourhood gives a large finite ratio rather than an infinity "
        "(default: 1e-4).",
    )
    return parser


def load_consensus_trees(
    trees_dir: Path, segments: set[str]
) -> dict[str, treeswift.Tree]:
    """Read one consensus tree per segment.

    Parameters
    ----------
    trees_dir : Path
        Directory holding ``<segment>.contree`` or ``<segment>.treefile``.
    segments : set[str]
        Segments to load.

    Returns
    -------
    dict[str, treeswift.Tree]
        Loaded trees, keyed by segment. Segments with no file are omitted.
    """
    trees: dict[str, treeswift.Tree] = {}
    for segment in sorted(segments):
        for suffix in TREE_SUFFIXES:
            path = trees_dir / f"{segment}{suffix}"
            if path.exists():
                print(f"  {path.name}", flush=True)
                trees[segment] = treeswift.read_tree_newick(str(path))
                break
    return trees


def main() -> int:
    """Entry point for the relative-metric recomputation.

    Returns
    -------
    int
        Process exit code.
    """
    args = build_parser().parse_args()

    # keep_default_na=False matters: the NA segment would otherwise parse as a
    # missing value.
    frame = pd.read_csv(args.pairwise, sep="\t", keep_default_na=False)
    numeric = [
        "ufboot_support",
        "patristic_divergence",
        "conflict_set_size",
        "conflict_split_size",
    ]
    missing = [c for c in numeric if c not in frame.columns]
    if missing:
        raise SystemExit(
            f"{missing} not in {args.pairwise}. conflict_split_size is "
            "emitted by the splits stage, so a table written before that "
            "change needs the pipeline rerunning."
        )
    for col in numeric:
        frame[col] = pd.to_numeric(frame[col], errors="coerce")
    conflicts = frame[frame["ufboot_support"] >= args.support - 1e-9].copy()
    print(f"{len(conflicts):,} conflicts at UFBoot >= {args.support:g}")

    index_meta = load_metadata(
        args.metadata, config=MetadataConfig(delimiter=args.delimiter)
    )
    segments = set(conflicts["segment_i"]) | set(conflicts["segment_j"])
    print("loading consensus trees:")
    trees = load_consensus_trees(args.trees_dir, segments)
    print("indexing trees ...", flush=True)
    indices = {seg: build_tree_index(t) for seg, t in trees.items()}
    scales = {seg: build_scale_index(t) for seg, t in trees.items()}

    # Both local quantities depend only on (segment, tip), not on the segment
    # pair, so each is computed once per tip and reused across its comparisons.
    diversity_cache: dict[tuple[str, str], float] = {}
    density_cache: dict[tuple[str, str], int] = {}

    rows: list[dict[str, object]] = []
    for n_done, row in enumerate(conflicts.itertuples(index=False), start=1):
        seg_i = row.segment_i
        if seg_i not in indices:
            continue
        tip_i = index_meta.assembly_to_tips.get(row.assembly_id, {}).get(seg_i)
        if tip_i is None:
            continue

        key = (seg_i, tip_i)
        if key not in diversity_cache:
            diversity_cache[key] = local_diversity(
                indices[seg_i], scales[seg_i], tip_i, args.neighbours
            )
            density_cache[key] = local_density(
                indices[seg_i], scales[seg_i], tip_i, args.radius
            )
        diversity, density = diversity_cache[key], density_cache[key]

        rows.append(
            {
                "assembly_id": row.assembly_id,
                "segment_i": seg_i,
                "segment_j": row.segment_j,
                "conflict_set_size": row.conflict_set_size,
                "patristic_divergence": row.patristic_divergence,
                "local_diversity": round(diversity, 6),
                "local_density": density,
                "relative_depth": round(
                    relative_depth(
                        row.patristic_divergence, diversity, args.diversity_floor
                    ),
                    6,
                ),
                "conflict_split_size": row.conflict_split_size,
                "relative_breadth": round(
                    relative_breadth(row.conflict_set_size, row.conflict_split_size),
                    6,
                ),
            }
        )
        if n_done % 25000 == 0:
            print(f"  {n_done:,} comparisons processed", flush=True)

    table = pd.DataFrame(rows)
    print(f"\ncomputed relative metrics for {len(table):,} comparisons")
    print(
        f"distinct tips measured: {len(diversity_cache):,}; "
        f"neighbourhood = {args.neighbours} tips, radius = {args.radius:g}, "
        f"diversity floor = {args.diversity_floor:g}"
    )
    print("\n--- distributions ---")
    print(
        table[
            [
                "conflict_set_size",
                "conflict_split_size",
                "relative_breadth",
                "patristic_divergence",
                "relative_depth",
                "local_diversity",
                "local_density",
            ]
        ]
        .describe(percentiles=[0.25, 0.5, 0.75, 0.95])
        .round(4)
        .to_string()
    )

    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        table.to_csv(args.output, sep="\t", index=False)
        print(f"\nwrote {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
