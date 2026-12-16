#!/usr/bin/env python3
"""Run the pipeline over a series of temporal windows and tabulate the calls.

Answers how calls behave as the target window narrows toward the present. Two
window shapes are offered:

sliding
    Fixed-width windows advancing through time, e.g. 5-year windows every 2
    years. Shows whether the call rate is stable across eras or driven by a
    particular period's sampling.
expanding
    A fixed left edge with the right edge advancing to the present. Shows how
    calls change as recent data accumulates against a constant history.

Each window restricts only which assemblies are *classified*. Earlier
assemblies stay loaded as reference population, which is why the window is
passed as ``--since``/``--until`` rather than by filtering the metadata: see
``docs/call_quality_plan.md`` section 2 on the left-edge error.

Examples
--------
::

    python scripts/window_sweep.py --metadata data/subsets/members_10pct.tsv \\
        --trees-dir data/raw/trees --output-dir runs/sweep \\
        --shape expanding --start 2009 --end 2026 --step 4 --jobs 7
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import pandas as pd

from reassortment_detector.core.windows import expanding_windows, sliding_windows


def build_parser() -> argparse.ArgumentParser:
    """Construct the command-line argument parser.

    Returns
    -------
    argparse.ArgumentParser
        Configured argument parser.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metadata", type=Path, required=True)
    parser.add_argument("--trees-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--profile", type=str, default="standard_95")
    parser.add_argument(
        "--shape",
        choices=("sliding", "expanding"),
        default="expanding",
        help="Window shape (default: expanding).",
    )
    parser.add_argument("--start", type=int, required=True, help="Earliest year.")
    parser.add_argument("--end", type=int, required=True, help="Latest year, inclusive.")
    parser.add_argument(
        "--width", type=int, default=5, help="Window width for --shape sliding."
    )
    parser.add_argument("--step", type=int, default=1, help="Years advanced per window.")
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument(
        "--segment",
        action="append",
        default=None,
        metavar="SEGMENT",
        help="Restrict to these segments (repeatable). Default: every segment found.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print the windows that would be run and exit.",
    )
    return parser


def discover_segments(trees_dir: Path, wanted: list[str] | None) -> dict[str, tuple[Path, Path]]:
    """Find ``(tree, ufboot)`` pairs in a trees directory.

    Parameters
    ----------
    trees_dir : Path
        Directory holding ``<SEGMENT>.contree``/``.treefile`` and ``.ufboot``.
    wanted : list[str] or None
        Restrict to these segments, or ``None`` for all discovered.

    Returns
    -------
    dict[str, tuple[Path, Path]]
        Segment name to its tree and ufboot paths.
    """
    found: dict[str, tuple[Path, Path]] = {}
    for ufboot in sorted(trees_dir.glob("*.ufboot")):
        segment = ufboot.stem
        if wanted is not None and segment not in wanted:
            continue
        contree = trees_dir / f"{segment}.contree"
        treefile = trees_dir / f"{segment}.treefile"
        primary = contree if contree.is_file() else treefile
        if primary.is_file():
            found[segment] = (primary, ufboot)
    return found


def run_window(
    args: argparse.Namespace,
    segments: dict[str, tuple[Path, Path]],
    since: int,
    until: int,
) -> dict[str, object]:
    """Run the pipeline for one window and summarise its call counts.

    Parameters
    ----------
    args : argparse.Namespace
        Parsed command-line arguments.
    segments : dict[str, tuple[Path, Path]]
        Segment tree pairs to pass through.
    since : int
        Window start year, inclusive.
    until : int
        Window end year, inclusive.

    Returns
    -------
    dict[str, object]
        Row describing this window's outcome.
    """
    out_dir = args.output_dir / f"{since}_{until}"
    cmd = [
        sys.executable,
        "-m",
        "reassortment_detector.cli",
        "-m",
        str(args.metadata),
        "-o",
        str(out_dir),
        "-p",
        args.profile,
        "--since",
        str(since),
        "--until",
        str(until),
        "--skip-subtrees",
        "--no-progress",
        "-j",
        str(args.jobs),
    ]
    for segment, (primary, ufboot) in segments.items():
        cmd += ["-s", f"{segment}={primary},{ufboot}"]
    if args.config is not None:
        cmd += ["-c", str(args.config)]

    completed = subprocess.run(cmd, capture_output=True, text=True, check=False)
    row: dict[str, object] = {
        "since": since,
        "until": until,
        "returncode": completed.returncode,
    }

    calls = out_dir / "reassortment_calls.tsv"
    if completed.returncode != 0:
        row["error"] = completed.stderr.strip().splitlines()[-1:] or ["failed"]
        return row

    frame = pd.read_csv(calls, sep="\t", dtype=str, keep_default_na=False)
    counts = frame["status"].value_counts()
    row["assemblies"] = len(frame)
    for status, count in counts.items():
        row[str(status)] = int(count)
    if len(frame):
        for status, count in counts.items():
            row[f"{status} %"] = round(100.0 * count / len(frame), 2)
    if "partition_ambiguous" in frame.columns:
        row["partition_ambiguous"] = int(
            frame["partition_ambiguous"].astype(str).str.lower().eq("true").sum()
        )
    return row


def main() -> int:
    """Entry point for the window sweep.

    Returns
    -------
    int
        Process exit code.
    """
    args = build_parser().parse_args()

    windows = (
        sliding_windows(args.start, args.end, args.width, args.step)
        if args.shape == "sliding"
        else expanding_windows(args.start, args.end, args.step)
    )
    segments = discover_segments(args.trees_dir, args.segment)
    if len(segments) < 2:
        print(f"Need at least 2 segments with tree pairs; found {len(segments)}.")
        return 1

    print(f"{len(windows)} {args.shape} windows over {', '.join(sorted(segments))}")
    for since, until in windows:
        print(f"  {since}-{until}")
    if args.dry_run:
        return 0

    args.output_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for since, until in windows:
        print(f"\n=== window {since}-{until} ===", flush=True)
        row = run_window(args, segments, since, until)
        rows.append(row)
        print(json.dumps(row, default=str), flush=True)

    table = pd.DataFrame(rows)
    summary = args.output_dir / "window_sweep.tsv"
    table.to_csv(summary, sep="\t", index=False)
    print(f"\nwrote {summary}")
    print(table.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
