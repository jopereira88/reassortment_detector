#!/usr/bin/env python3
"""Compare the topological depth measure against patristic divergence.

Recomputes, for every conflicting comparison in ``pairwise_metrics.tsv``, how
far up segment *i*'s tree an assembly must climb to rejoin the relatives it has
in segment *j* (see :mod:`reassortment_detector.core.depth`), then sets that
beside the ``patristic_divergence`` the pipeline already reports.

Neither measure has ground truth here, so this compares *behaviour*, not
accuracy: how independent each is of breadth, how far they disagree on which
comparisons are deep, and whether the biologically expected segment-pair
ordering emerges more cleanly under one than the other.

Examples
--------
::

    python scripts/compare_depth_measures.py --pairwise out/pairwise_metrics.tsv \\
        --metadata data/subsets/members_10pct.tsv --trees-dir data/raw/trees \\
        --output out/depth_comparison.tsv
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

import treeswift

from reassortment_detector.config import MetadataConfig
from reassortment_detector.core.depth import (
    build_tree_index,
    discordance_depth,
    topological_neighbours,
)
from reassortment_detector.io.metadata import load_metadata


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
        help="Neighbours drawn from the other segment's tree (default: 10).",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Sample at most this many conflicts per segment pair.",
    )
    parser.add_argument("--seed", type=int, default=20251215)
    return parser


def load_consensus_trees(trees_dir: Path, segments: set[str]) -> dict:
    """Load only the consensus tree for each segment.

    Depth is a property of the consensus topology, so the bootstrap replicates
    are not needed here. Skipping them turns a minute of parsing per segment
    into a second.

    Parameters
    ----------
    trees_dir : Path
        Directory holding the IQ-TREE outputs.
    segments : set[str]
        Segments to load.

    Returns
    -------
    dict
        Segment name to its parsed consensus tree.
    """
    loaded = {}
    for segment in sorted(segments):
        contree = trees_dir / f"{segment}.contree"
        primary = contree if contree.is_file() else trees_dir / f"{segment}.treefile"
        if not primary.is_file():
            continue
        print(f"  {segment} ...", flush=True)
        loaded[segment] = treeswift.read_tree_newick(str(primary))
    return loaded


def main() -> int:
    """Entry point for the depth comparison.

    Returns
    -------
    int
        Process exit code.
    """
    args = build_parser().parse_args()
    rng = np.random.default_rng(args.seed)

    pairwise = pd.read_csv(args.pairwise, sep="\t", keep_default_na=False)
    for col in ("ufboot_support", "patristic_divergence", "conflict_set_size"):
        pairwise[col] = pd.to_numeric(pairwise[col], errors="coerce")
    conflicts = pairwise[pairwise["ufboot_support"] >= args.support - 1e-9].copy()
    print(f"{len(conflicts):,} conflicts at UFBoot >= {args.support:g}")

    if args.limit is not None:
        conflicts = (
            conflicts.groupby(["segment_i", "segment_j"], group_keys=False)[
                list(conflicts.columns)
            ]
            .apply(lambda g: g.sample(min(len(g), args.limit), random_state=args.seed))
            .reset_index(drop=True)
        )
        print(f"sampled down to {len(conflicts):,} comparisons")

    index_meta = load_metadata(
        args.metadata, config=MetadataConfig(delimiter=args.delimiter)
    )
    segments = set(conflicts["segment_i"]) | set(conflicts["segment_j"])
    print("loading consensus trees:")
    trees = load_consensus_trees(args.trees_dir, segments)
    print("indexing trees ...", flush=True)
    indices = {seg: build_tree_index(t) for seg, t in trees.items()}

    rows: list[dict[str, object]] = []
    neighbour_cache: dict[tuple[str, str], list[str]] = {}

    for n_done, row in enumerate(conflicts.itertuples(index=False), start=1):
        seg_i, seg_j = row.segment_i, row.segment_j
        if seg_i not in indices or seg_j not in indices:
            continue
        tips = index_meta.assembly_to_tips.get(row.assembly_id, {})
        tip_i, tip_j = tips.get(seg_i), tips.get(seg_j)
        if tip_i is None or tip_j is None:
            continue

        cache_key = (seg_j, tip_j)
        if cache_key not in neighbour_cache:
            neighbour_cache[cache_key] = topological_neighbours(
                indices[seg_j], tip_j, args.neighbours
            )
        neighbour_tips_j = neighbour_cache[cache_key]

        # Map segment j's neighbouring tips back to their assemblies, then into
        # segment i's tip labelling.
        mapped: list[str] = []
        for neighbour in neighbour_tips_j:
            # Sorted: the first assembly with a segment-i tip wins, and set
            # order varies with the process hash seed.
            sharing = index_meta.tip_to_assemblies.get(seg_j, {}).get(neighbour, ())
            for other in sorted(sharing):
                mapped_tip = index_meta.assembly_to_tips.get(other, {}).get(seg_i)
                if mapped_tip is not None:
                    mapped.append(mapped_tip)
                    break

        fraction, size, root_distance = discordance_depth(indices[seg_i], tip_i, mapped)
        rows.append(
            {
                "assembly_id": row.assembly_id,
                "segment_i": seg_i,
                "segment_j": seg_j,
                "ufboot_support": row.ufboot_support,
                "conflict_set_size": row.conflict_set_size,
                "patristic_divergence": row.patristic_divergence,
                "mrca_clade_fraction": round(fraction, 6),
                "mrca_clade_size": size,
                "mrca_root_distance": root_distance,
            }
        )
        if n_done % 20000 == 0:
            print(f"  {n_done:,} comparisons processed", flush=True)

    table = pd.DataFrame(rows)
    usable = table[table["mrca_root_distance"] >= 0]
    print(f"\ncomputed depth for {len(usable):,} of {len(table):,} comparisons")

    print("\n--- agreement between the two depth measures ---")
    print(
        "Spearman(patristic, mrca_clade_fraction): "
        f"{usable[['patristic_divergence', 'mrca_clade_fraction']].corr(method='spearman').iloc[0, 1]:.3f}"
    )
    print("\n--- independence from breadth (lower |rho| is better) ---")
    for col in ("patristic_divergence", "mrca_clade_fraction"):
        rho = usable[[col, "conflict_set_size"]].corr(method="spearman").iloc[0, 1]
        print(f"  Spearman({col}, conflict_set_size): {rho:+.3f}")

    print("\n--- mrca_clade_fraction by breadth bin ---")
    bins = [0, 2, 5, 10, 50, 100, 500, 10**9]
    labels = ["1", "2-4", "5-9", "10-49", "50-99", "100-499", "500+"]
    usable = usable.assign(
        breadth=pd.cut(usable["conflict_set_size"], bins=bins, labels=labels, right=False)
    )
    print(
        usable.groupby("breadth", observed=True)
        .agg(
            n=("mrca_clade_fraction", "size"),
            mrca_median=("mrca_clade_fraction", "median"),
            patristic_median=("patristic_divergence", "median"),
        )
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
