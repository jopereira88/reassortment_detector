#!/usr/bin/env python3
"""Rarefaction test: does the recent decline in call rate survive matched density?

``scripts/year_window_screen.py`` shows call rate falling across recent windows,
and both screening axes move with sampling effort in the direction that
suppresses calls (``docs/call_quality_plan.md``). Density-relative cuts shrank
the decline but did not remove it, so two readings remain: recent populations
are genuinely more clonal, or residual density still suppresses the metrics.

Rarefaction separates them. Draw the *same number of assemblies* from every
window, rerun the full pipeline on each draw, and compare call rates across
windows at matched sample size:

- if the rates are flat across windows, the decline was density;
- if they still fall, it is a property of the populations.

Density enters through the assemblies analysed, not the scoring step, so the
pipeline has to be rerun per draw; rarefying the finished tables would move
nothing. Each draw is a separate run holding only that window's sample.

Two subcommands::

    make     draw samples, write one members file per window and seed, and a
             resumable runner script that does the pipeline and the relative
             metrics for each
    collect  read the finished runs and tabulate call rate per window

Absolute rates at small n are not comparable with the full run: a few hundred
assemblies carry fewer splits and fewer conflicts. Only the comparison *across
windows at the same n* is meaningful, and ``collect`` prints the unrarefied
rate beside it for reference only.

Examples
--------
::

    python scripts/rarefy_windows.py make \\
        --metadata data/subsets/members_10pct.tsv \\
        --outdir data/results/rarefaction \\
        --trees-dir data/raw/trees --config config/default_config.yaml
    bash data/results/rarefaction/run_all.sh
    python scripts/rarefy_windows.py collect --outdir data/results/rarefaction
"""

from __future__ import annotations

import argparse
import shlex
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from year_window_screen import (  # noqa: E402
    ALL_SUBTYPES,
    load_called_assemblies,
    load_subtypes,
    window_starts,
)

MANIFEST = "manifest.tsv"


def build_parser() -> argparse.ArgumentParser:
    """Construct the command-line argument parser.

    Returns
    -------
    argparse.ArgumentParser
        Configured argument parser with ``make`` and ``collect`` subcommands.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    make = sub.add_parser("make", help="Draw samples and write the runner.")
    make.add_argument("--metadata", type=Path, required=True)
    make.add_argument("--outdir", type=Path, required=True)
    make.add_argument("--trees-dir", type=Path, required=True)
    make.add_argument("--config", type=Path, required=True)
    make.add_argument("--profile", type=str, default="standard_95")
    make.add_argument("--jobs", type=int, default=6)
    make.add_argument(
        "--python",
        type=Path,
        default=Path(sys.executable),
        help="Interpreter the runner uses (default: this one).",
    )
    make.add_argument("--src", type=Path, default=Path("src"))
    make.add_argument(
        "--n",
        type=int,
        default=None,
        help="Assemblies per draw. Default: the smallest window, rounded down "
        "to a multiple of 10, so every window can supply it.",
    )
    make.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    make.add_argument("--newest-start", type=int, default=2020)
    make.add_argument(
        "--oldest-start",
        type=int,
        default=2000,
        help="Oldest window to draw (default: 2000). 1995-1999 holds only 75 "
        "assemblies and would force n down for every other window.",
    )
    make.add_argument("--window-width", type=int, default=5)
    make.add_argument(
        "--ha",
        type=str,
        default=None,
        help="Restrict to one HA subtype, e.g. H3, so the comparison holds "
        "subtype fixed. n then defaults to that subtype's smallest window.",
    )

    collect = sub.add_parser("collect", help="Tabulate the finished runs.")
    collect.add_argument("--outdir", type=Path, required=True)
    collect.add_argument("--support", type=float, default=95.0)
    collect.add_argument("--breadth", type=float, default=5.0)
    collect.add_argument("--depth", type=float, default=0.5)
    collect.add_argument("--rel-breadth", type=float, default=0.1932)
    collect.add_argument("--rel-depth", type=float, default=7.7622)
    collect.add_argument(
        "--reference-dir",
        type=Path,
        default=None,
        help="Directory holding year_window_screen.tsv and "
        "year_window_screen_relative.tsv, for the unrarefied reference row. "
        "Default: the outdir's parent.",
    )
    return parser


def window_label(start: int, width: int) -> str:
    """Format a window as ``start-end``.

    Parameters
    ----------
    start : int
        First year.
    width : int
        Window width in years.

    Returns
    -------
    str
        e.g. ``2020-2024``.
    """
    return f"{start}-{start + width - 1}"


def draw_sample(
    assemblies: pd.DataFrame, start: int, width: int, n: int, seed: int
) -> list[str]:
    """Draw ``n`` assemblies from one window, without replacement.

    The generator is seeded from ``(seed, start)`` together, so two windows with
    the same ``seed`` draw independently and a rerun reproduces the same draw.

    Parameters
    ----------
    assemblies : pd.DataFrame
        Per-assembly table from ``year_window_screen.load_subtypes``.
    start : int
        First year of the window.
    width : int
        Window width in years.
    n : int
        Sample size.
    seed : int
        Replicate seed.

    Returns
    -------
    list[str]
        Sampled assembly ids, sorted.

    Raises
    ------
    ValueError
        If the window holds fewer than ``n`` assemblies. Sampling with
        replacement would duplicate genomes and fake density, defeating the
        test, so this is refused rather than worked around.
    """
    in_window = assemblies[
        (assemblies["year"] >= start) & (assemblies["year"] <= start + width - 1)
    ]
    pool = sorted(in_window.index)
    if len(pool) < n:
        raise ValueError(
            f"window {window_label(start, width)} holds {len(pool)} assemblies, "
            f"fewer than the n={n} requested"
        )
    rng = np.random.default_rng(np.random.SeedSequence([seed, start]))
    return sorted(rng.choice(pool, size=n, replace=False).tolist())


def default_n(assemblies: pd.DataFrame, starts: list[int], width: int) -> int:
    """Largest multiple of 10 every window can supply.

    Parameters
    ----------
    assemblies : pd.DataFrame
        Per-assembly table.
    starts : list[int]
        Window start years.
    width : int
        Window width in years.

    Returns
    -------
    int
        The smallest window's size, rounded down to a multiple of 10.
    """
    sizes = [
        int(
            (
                (assemblies["year"] >= s) & (assemblies["year"] <= s + width - 1)
            ).sum()
        )
        for s in starts
    ]
    return (min(sizes) // 10) * 10


def run_name(start: int, seed: int) -> str:
    """Directory name for one draw."""
    return f"w{start}_s{seed}"


def runner_script(
    manifest: pd.DataFrame,
    outdir: Path,
    trees_dir: Path,
    config: Path,
    profile: str,
    jobs: int,
    python: Path,
    src: Path,
    repo: Path,
) -> str:
    """Build the resumable shell script that executes every draw.

    Parameters
    ----------
    manifest : pd.DataFrame
        One row per draw, with ``name`` and ``members``.
    outdir : Path
        Output root.
    trees_dir : Path
        Directory of per-segment consensus and bootstrap trees.
    config : Path
        Pipeline configuration.
    profile : str
        Stringency profile.
    jobs : int
        Worker count passed to the pipeline.
    python : Path
        Interpreter.
    src : Path
        Source root, for ``PYTHONPATH``.
    repo : Path
        Repository root the script ``cd``s into.

    Returns
    -------
    str
        The script text.
    """
    q = shlex.quote
    lines = [
        "#!/usr/bin/env bash",
        "# Generated by scripts/rarefy_windows.py make. Resumable: a draw whose",
        "# relative_metrics.tsv already exists is skipped.",
        "set -e",
        f"cd {q(str(repo))}",
        f"export PYTHONPATH={q(str(src))}",
        # Logs are redirected into runs/ before the pipeline would create it.
        f"mkdir -p {q(str(outdir / 'runs'))}",
        f"TREES={q(str(trees_dir))}",
        'SEGS=""',
        'for seg in HA MP NA NP PA PB1 PB2; do',
        '  SEGS="$SEGS -s $seg=$TREES/$seg.contree,$TREES/$seg.ufboot"',
        "done",
        # NS ships a .treefile rather than a .contree.
        'SEGS="$SEGS -s NS=$TREES/NS.treefile,$TREES/NS.ufboot"',
        "",
    ]
    for row in manifest.itertuples(index=False):
        run_dir = outdir / "runs" / row.name
        lines += [
            f"if [ ! -f {q(str(run_dir / 'relative_metrics.tsv'))} ]; then",
            f"  echo \"=== {row.name} ===\"",
            f"  {q(str(python))} -m reassortment_detector.cli "
            f"-m {q(row.members)} -o {q(str(run_dir))} $SEGS "
            f"-c {q(str(config))} -p {q(profile)} --skip-subtrees "
            f"-j {jobs} --no-progress > {q(str(run_dir) + '.log')} 2>&1",
            f"  {q(str(python))} scripts/relative_metrics.py "
            f"--pairwise {q(str(run_dir / 'pairwise_metrics.tsv'))} "
            f"--metadata {q(row.members)} --trees-dir \"$TREES\" "
            f"--radius 0.02 --output {q(str(run_dir / 'relative_metrics.tsv'))} "
            f"> {q(str(run_dir) + '.rel.log')} 2>&1",
            "fi",
        ]
    lines.append('echo "all draws finished"')
    return "\n".join(lines) + "\n"


def command_make(args: argparse.Namespace) -> int:
    """Draw the samples and write the runner.

    Parameters
    ----------
    args : argparse.Namespace
        Parsed ``make`` arguments.

    Returns
    -------
    int
        Process exit code.
    """
    assemblies = load_subtypes(args.metadata)
    if args.ha is not None:
        assemblies = assemblies[assemblies["ha"] == args.ha]
        if assemblies.empty:
            raise SystemExit(f"no assemblies with HA subtype {args.ha!r}")
    starts = window_starts(args.newest_start, args.oldest_start, args.window_width)

    n = args.n if args.n is not None else default_n(assemblies, starts, args.window_width)
    if n <= 0:
        raise SystemExit("the smallest window is too small to draw from")
    print(
        f"{len(starts)} windows from {starts[0]}, n = {n} per draw, "
        f"seeds {args.seeds}, HA = {args.ha or 'all'}"
    )

    metadata = pd.read_csv(args.metadata, sep="\t", keep_default_na=False)
    members_dir = args.outdir / "members"
    members_dir.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, object]] = []
    for start in starts:
        for seed in args.seeds:
            sample = draw_sample(assemblies, start, args.window_width, n, seed)
            name = run_name(start, seed)
            path = members_dir / f"{name}.tsv"
            # Every sampled assembly keeps all of its segment rows, as in
            # scripts/make_subset.py, so none is left partially represented.
            metadata[metadata["assembly"].isin(set(sample))].to_csv(
                path, sep="\t", index=False
            )
            rows.append(
                {
                    "name": name,
                    "window": window_label(start, args.window_width),
                    "window_start": start,
                    "seed": seed,
                    "n": n,
                    "ha": args.ha or "",
                    "members": str(path.resolve()),
                }
            )
    manifest = pd.DataFrame(rows)
    manifest.to_csv(args.outdir / MANIFEST, sep="\t", index=False)

    script = runner_script(
        manifest,
        args.outdir.resolve(),
        args.trees_dir.resolve(),
        args.config.resolve(),
        args.profile,
        args.jobs,
        args.python,
        args.src.resolve(),
        Path.cwd(),
    )
    runner = args.outdir / "run_all.sh"
    runner.write_text(script)
    runner.chmod(0o755)
    print(f"wrote {len(manifest)} draws to {args.outdir / MANIFEST}")
    print(f"run them with: bash {runner}")
    return 0


def reference_rates(
    reference_dir: Path, ha: str
) -> dict[str, dict[str, float]]:
    """Read the unrarefied per-window rates, for reference only.

    Parameters
    ----------
    reference_dir : Path
        Directory holding the two screen tables.
    ha : str
        HA subtype to read, or empty for the all-subtype row.

    Returns
    -------
    dict[str, dict[str, float]]
        ``{"abs": {window: rate}, "rel": {window: rate}}``; empty where a
        table is absent.
    """
    group = ha or ALL_SUBTYPES
    out: dict[str, dict[str, float]] = {"abs": {}, "rel": {}}
    for key, name in (
        ("abs", "year_window_screen.tsv"),
        ("rel", "year_window_screen_relative.tsv"),
    ):
        path = reference_dir / name
        if not path.exists():
            continue
        table = pd.read_csv(path, sep="\t", keep_default_na=False)
        table = table[table["group"] == group]
        out[key] = dict(zip(table["window"], pd.to_numeric(table["rate_pct"])))
    return out


def command_collect(args: argparse.Namespace) -> int:
    """Tabulate call rate per window and seed from the finished runs.

    Parameters
    ----------
    args : argparse.Namespace
        Parsed ``collect`` arguments.

    Returns
    -------
    int
        Process exit code.
    """
    manifest = pd.read_csv(args.outdir / MANIFEST, sep="\t", keep_default_na=False)
    rows: list[dict[str, object]] = []
    missing: list[str] = []

    for row in manifest.itertuples(index=False):
        run_dir = args.outdir / "runs" / row.name
        pairwise = run_dir / "pairwise_metrics.tsv"
        relative = run_dir / "relative_metrics.tsv"
        if not (pairwise.exists() and relative.exists()):
            missing.append(row.name)
            continue
        called_abs, n_conflicts = load_called_assemblies(
            pairwise, args.support, args.breadth, args.depth,
            "patristic_divergence", None, "conflict_set_size",
        )
        called_rel, _ = load_called_assemblies(
            pairwise, args.support, args.rel_breadth, args.rel_depth,
            "relative_depth", relative, "relative_breadth",
        )
        rel = pd.read_csv(relative, sep="\t")
        rows.append(
            {
                "window": row.window,
                "window_start": row.window_start,
                "seed": row.seed,
                "n": row.n,
                "conflicts": n_conflicts,
                "rate_abs": 100 * len(called_abs) / row.n,
                "rate_rel": 100 * len(called_rel) / row.n,
                "med_breadth": rel["conflict_set_size"].median(),
                "med_depth": rel["patristic_divergence"].median(),
                "med_rel_breadth": rel["relative_breadth"].median(),
                "med_rel_depth": rel["relative_depth"].median(),
            }
        )
    if missing:
        print(f"{len(missing)} of {len(manifest)} draws not finished: "
              f"{', '.join(missing[:6])}{' ...' if len(missing) > 6 else ''}\n")
    if not rows:
        raise SystemExit("no finished draws to tabulate")

    table = pd.DataFrame(rows)
    table.to_csv(args.outdir / "rarefaction_by_draw.tsv", sep="\t", index=False)

    ha = str(manifest["ha"].iloc[0]) if "ha" in manifest else ""
    reference = reference_rates(args.reference_dir or args.outdir.parent, ha)
    n = int(table["n"].iloc[0])
    print(f"call rate per window at matched n = {n} "
          f"(mean [min-max] over {table['seed'].nunique()} seeds)\n")

    summary = (
        table.groupby(["window_start", "window"])
        .agg(
            draws=("seed", "size"),
            abs_mean=("rate_abs", "mean"), abs_min=("rate_abs", "min"),
            abs_max=("rate_abs", "max"),
            rel_mean=("rate_rel", "mean"), rel_min=("rate_rel", "min"),
            rel_max=("rate_rel", "max"),
            med_breadth=("med_breadth", "median"),
            med_depth=("med_depth", "median"),
            med_rel_breadth=("med_rel_breadth", "median"),
            med_rel_depth=("med_rel_depth", "median"),
        )
        .reset_index()
        .sort_values("window_start")
    )
    summary["unrarefied_abs"] = summary["window"].map(reference["abs"])
    summary["unrarefied_rel"] = summary["window"].map(reference["rel"])

    shown = pd.DataFrame(
        {
            "window": summary["window"],
            "draws": summary["draws"],
            "absolute cut": [
                f"{r.abs_mean:5.1f} [{r.abs_min:.1f}-{r.abs_max:.1f}]"
                for r in summary.itertuples()
            ],
            "relative cuts": [
                f"{r.rel_mean:5.1f} [{r.rel_min:.1f}-{r.rel_max:.1f}]"
                for r in summary.itertuples()
            ],
            "unrarefied abs/rel": [
                f"{a:.1f} / {b:.1f}" if pd.notna(a) and pd.notna(b) else "-"
                for a, b in zip(summary["unrarefied_abs"], summary["unrarefied_rel"])
            ],
        }
    )
    print(shown.to_string(index=False))

    print("\nthe density signature, at matched n (medians over conflicts):\n")
    print(
        summary[["window", "med_breadth", "med_depth", "med_rel_breadth", "med_rel_depth"]]
        .round(3)
        .to_string(index=False)
    )
    print(verdict_text(summary))
    summary.to_csv(args.outdir / "rarefaction_summary.tsv", sep="\t", index=False)
    print(f"\nwrote {args.outdir / 'rarefaction_by_draw.tsv'} and rarefaction_summary.tsv")
    return 0


def verdict_text(summary: pd.DataFrame) -> str:
    """Say whether the oldest and newest windows separate once n is matched.

    Compares only the two end windows and only by whether their seed ranges
    overlap. With a handful of seeds a range is a crude interval, so this
    reports separation or its absence and makes no stronger claim.

    Parameters
    ----------
    summary : pd.DataFrame
        Per-window summary from :func:`command_collect`.

    Returns
    -------
    str
        A printable block.
    """
    first, last = summary.iloc[0], summary.iloc[-1]
    lines = ["", f"end windows, {first['window']} against {last['window']}:"]
    for label, lo, hi, mean in (
        ("absolute cut", "abs_min", "abs_max", "abs_mean"),
        ("relative cuts", "rel_min", "rel_max", "rel_mean"),
    ):
        separated = first[lo] > last[hi] or last[lo] > first[hi]
        direction = "down" if last[mean] < first[mean] else "up"
        lines.append(
            f"  {label:<14} {first[mean]:5.1f}% -> {last[mean]:5.1f}%   "
            + (f"seed ranges separated ({direction})" if separated
               else "seed ranges overlap: no separation shown")
        )
    return "\n".join(lines)


def main() -> int:
    """Entry point.

    Returns
    -------
    int
        Process exit code.
    """
    args = build_parser().parse_args()
    return command_make(args) if args.command == "make" else command_collect(args)


if __name__ == "__main__":
    raise SystemExit(main())
