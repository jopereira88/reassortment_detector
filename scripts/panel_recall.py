#!/usr/bin/env python3
"""Does a screening cut keep the validation panel?

Reads the panel from ``scripts/make_validation_panel.py`` and a finished run, and
reports, for the pipeline's own status and for each screening cut, what happens
to the panel assemblies. Three readings, kept apart because they answer
different questions:

recall
    Of RefSeq genomes expected to be reassortant, the share the cut calls.
false calls
    Of RefSeq genomes expected not to be, the share it calls.
co-infection call rate
    Of mixed-subtype samples, the share it calls. A co-infection is not a
    confirmed reassortant, so this is a rate and never a recall. The mixed
    samples are also the very annotation the classifier calls on
    (``mixed_subtype_annotation``), so the pipeline's own call on them is partly
    circular: calls resting on that annotation alone are shown as a separate
    column, and only the rest count as measured.

Every fraction carries a 95% Wilson interval. With two expected positives the
interval is wide, which is the honest statement of what the panel can say.

The panel is tiny on the scored side (two expected positives, two expected
negatives), so a recall here is a veto, not an estimate: a cut that misses a
pandemic reassortant is disqualified, and one that keeps them has shown only
that it passed. An assembly absent from the run (not analysed, or not in the
subset) is reported as such and counts as neither called nor missed.

Examples
--------
::

    python scripts/panel_recall.py \\
        --panel config/validation_panel.tsv \\
        --run data/results/out_panel \\
        --cut absolute:5:0.5:patristic_divergence
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from _intervals import normal_quantile, wilson_interval  # noqa: E402
from year_window_screen import load_called_assemblies  # noqa: E402

CALLED_STATUS = "Reassortant (High Confidence)"
ANNOTATION_REASON = "mixed_subtype_annotation"


def parse_cut(text: str) -> tuple[str, float, float, str, Path | None, str]:
    """Parse ``label:breadth:depth:depth_column[:depth_table[:breadth_column]]``.

    Parameters
    ----------
    text : str
        Cut specification.

    Returns
    -------
    tuple[str, float, float, str, Path | None, str]
        Label, maximum breadth, minimum depth, depth column, optional table, and
        the breadth column (``conflict_set_size`` unless given).

    Raises
    ------
    argparse.ArgumentTypeError
        If the text has the wrong number of fields or a non-numeric threshold.
    """
    parts = text.split(":")
    if len(parts) not in (4, 5, 6):
        raise argparse.ArgumentTypeError(
            f"cut must be label:breadth:depth:column[:table[:breadth_column]]; got {text!r}"
        )
    try:
        breadth, depth = float(parts[1]), float(parts[2])
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"breadth and depth must be numbers: {text!r}") from exc
    table = Path(parts[4]) if len(parts) >= 5 and parts[4] else None
    breadth_column = parts[5] if len(parts) == 6 else "conflict_set_size"
    return parts[0], breadth, depth, parts[3], table, breadth_column


def score(panel: pd.DataFrame, calls: dict[str, pd.Series]) -> pd.DataFrame:
    """Summarise each reading per cut.

    Parameters
    ----------
    panel : pd.DataFrame
        Panel with ``assembly``, ``group`` and ``expected``.
    calls : dict[str, pd.Series]
        Per cut label, a boolean series over the panel's assemblies: ``True``
        called, ``False`` not called, ``NA`` absent from the run.

    Returns
    -------
    pd.DataFrame
        One row per cut and reading, with counts and the fraction.
    """
    readings = {
        "recall (expected reassortant)": (panel["expected"] == "reassortant"),
        "false calls (expected not)": (panel["expected"] == "not_reassortant"),
        "co-infection call rate (mixed)": (panel["group"] == "mixed"),
    }
    rows = []
    for label, called in calls.items():
        for name, mask in readings.items():
            sel = called[mask.to_numpy()]
            present = sel.dropna()
            n_called = int(present.astype(bool).sum())
            lo, hi = (
                wilson_interval(n_called, len(present), normal_quantile(0.95))
                if len(present)
                else (float("nan"), float("nan"))
            )
            rows.append(
                {
                    "cut": label,
                    "reading": name,
                    "panel": int(mask.sum()),
                    "in_run": len(present),
                    "called": n_called,
                    "fraction": round(n_called / len(present), 4) if len(present) else float("nan"),
                    "ci95_lo_pct": round(lo, 1),
                    "ci95_hi_pct": round(hi, 1),
                }
            )
    return pd.DataFrame(rows)


def build_parser() -> argparse.ArgumentParser:
    """Construct the command-line argument parser.

    Returns
    -------
    argparse.ArgumentParser
        Configured argument parser.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panel", type=Path, required=True)
    parser.add_argument(
        "--run",
        type=Path,
        required=True,
        help="Pipeline output directory holding reassortment_calls.tsv and pairwise_metrics.tsv.",
    )
    parser.add_argument(
        "--cut",
        type=parse_cut,
        action="append",
        default=[],
        help="Screening cut label:breadth:depth:column[:table[:breadth_column]]; repeatable. "
        "Needs the run's pairwise_metrics.tsv.",
    )
    parser.add_argument("--support", type=float, default=95.0)
    parser.add_argument("--output", type=Path, default=None, help="Per-assembly table.")
    return parser


def main() -> int:
    """Entry point.

    Returns
    -------
    int
        Process exit code.
    """
    args = build_parser().parse_args()
    panel = pd.read_csv(args.panel, sep="\t", dtype=str, keep_default_na=False)
    run_calls = pd.read_csv(
        args.run / "reassortment_calls.tsv", sep="\t", dtype=str, keep_default_na=False
    ).set_index("assembly_id")

    detail = panel[["assembly", "group", "expected", "note"]].copy()
    detail["status"] = detail["assembly"].map(run_calls["status"]).fillna("absent from run")
    calls: dict[str, pd.Series] = {}
    in_run = detail["assembly"].isin(run_calls.index)
    reason = detail["assembly"].map(run_calls["reason"]).fillna("")
    is_called = detail["status"] == CALLED_STATUS
    by_annotation = is_called & (reason == ANNOTATION_REASON)
    detail["reason"] = reason
    calls["pipeline, measured"] = (
        (is_called & ~by_annotation).astype("boolean").where(in_run, pd.NA)
    )
    calls["pipeline, annotation-derived"] = by_annotation.astype("boolean").where(in_run, pd.NA)

    for label, breadth, depth, column, table, breadth_column in args.cut:
        called, _ = load_called_assemblies(
            args.run / "pairwise_metrics.tsv",
            args.support,
            breadth,
            depth,
            column,
            table,
            breadth_column,
        )
        series = detail["assembly"].isin(called).astype("boolean").where(in_run, pd.NA)
        calls[label] = series
        detail[label] = series

    summary = score(panel, calls)
    print(f"panel: {len(panel)} assemblies, {int(in_run.sum())} in the run\n")
    print(summary.to_string(index=False))
    scored = detail[detail["expected"] != ""]
    print("\nscored genomes:")
    print(scored.drop(columns=["group"]).to_string(index=False))
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        detail.to_csv(args.output, sep="\t", index=False)
        print(f"\nwrote {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
