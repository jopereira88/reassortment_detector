#!/usr/bin/env python3
"""Write the validation panel: the assemblies with external grounds for a verdict.

Two groups, deliberately kept apart because they support different claims.

``refseq``
    The RefSeq assemblies (``GCF_`` prefix), complete genomes whose status can be
    compared with the literature (``docs/call_quality_plan.md`` section 2.4).
    Only four have a stated expectation: the 2009 pandemic H1N1 and the 2013
    H7N9 should be called reassortant; A/PR/8/1934 and the Gs/GD H5N1
    progenitor should not. The other RefSeq genomes carry no expectation and
    are listed for completeness, not scored.

``mixed``
    Samples whose source annotation reports a mixed-subtype sample (a
    co-infection: more than one virus present, the precondition for
    reassortment). A co-infection is **not** a confirmed reassortant, so this
    group has no expected verdict. It supports a call rate among co-infections,
    not a recall.

Examples
--------
::

    python scripts/make_validation_panel.py \\
        --metadata data/raw/members.tsv --output config/validation_panel.tsv
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

# Expected verdict from the plan, section 2.4. Anything not listed is unscored.
REFSEQ_EXPECTATION = {
    "GCF_001343785.1": ("reassortant", "2009 pandemic H1N1"),
    "GCF_000928555.1": ("reassortant", "2013 H7N9"),
    "GCF_000865725.1": ("not_reassortant", "A/PR/8/1934"),
    "GCF_000864105.1": ("not_reassortant", "Gs/GD H5N1 progenitor"),
}

COLUMNS = ["assembly", "group", "expected", "note", "ha_subtype", "na_subtype", "host", "collection_date"]


def build_panel(records: pd.DataFrame) -> pd.DataFrame:
    """Select the panel from the metadata rows.

    Parameters
    ----------
    records : pd.DataFrame
        Metadata with ``assembly``, ``genotype``, ``ha_subtype``, ``na_subtype``,
        ``host`` and ``collection_date`` columns, read as strings.

    Returns
    -------
    pd.DataFrame
        One row per panel assembly, ordered by group then assembly id. An
        assembly in both groups is listed as ``refseq`` only.
    """
    first = records.drop_duplicates("assembly").set_index("assembly")
    refseq = sorted(a for a in first.index if str(a).startswith("GCF_"))
    mixed_ids = set(
        records.loc[
            records["genotype"].fillna("").str.strip().str.lower() == "mixed", "assembly"
        ]
    )
    mixed = sorted(mixed_ids - set(refseq))

    rows = []
    for assembly in refseq:
        expected, note = REFSEQ_EXPECTATION.get(assembly, ("", ""))
        rows.append((assembly, "refseq", expected, note))
    for assembly in mixed:
        rows.append((assembly, "mixed", "", ""))

    panel = pd.DataFrame(rows, columns=["assembly", "group", "expected", "note"])
    info = first[["ha_subtype", "na_subtype", "host", "collection_date"]].reset_index()
    return panel.merge(info, on="assembly", how="left")[COLUMNS]


def main() -> int:
    """Entry point.

    Returns
    -------
    int
        Process exit code.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metadata", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    records = pd.read_csv(args.metadata, sep="\t", dtype=str, keep_default_na=False)
    panel = build_panel(records)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    panel.to_csv(args.output, sep="\t", index=False)
    counts = panel["group"].value_counts().to_dict()
    scored = int((panel["expected"] != "").sum())
    print(f"{args.output}: {len(panel)} assemblies {counts}, {scored} with an expectation")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
