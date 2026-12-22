"""Tests for forced inclusion and the validation panel.

Forced inclusion must not disturb the seeded draw: the 10% subset behind every
committed table is reproduced from a seed, and a panel option that shifted it
would silently invalidate the comparison the panel exists to support.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pandas as pd
import pytest

SCRIPTS = Path(__file__).resolve().parent.parent / "scripts"
sys.path.insert(0, str(SCRIPTS))


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


subset = _load("make_subset")
panel_mod = _load("make_validation_panel")
recall = _load("panel_recall")


def _records() -> pd.DataFrame:
    rows = []
    for i in range(200):
        for seg in ("HA", "NA"):
            rows.append(
                {
                    "assembly": f"GCA_{i:03d}",
                    "segment": seg,
                    "genotype": "mixed" if i in (7, 8) else "H3N2",
                    "ha_subtype": "H3",
                    "na_subtype": "N2",
                    "host": "Homo sapiens",
                    "collection_date": "2010",
                }
            )
    for seg in ("HA", "NA"):
        rows.append(
            {
                "assembly": "GCF_001343785.1",
                "segment": seg,
                "genotype": "H1N1",
                "ha_subtype": "H1",
                "na_subtype": "N1",
                "host": "Homo sapiens",
                "collection_date": "2009-04-09",
            }
        )
    return pd.DataFrame(rows)


def test_include_leaves_the_seeded_draw_unchanged():
    records = _records()
    plain = subset.draw_subset(records, 0.1, seed=5)
    forced = subset.draw_subset(records, 0.1, seed=5, include={"GCF_001343785.1"})
    assert set(plain["assembly"]) <= set(forced["assembly"])
    assert set(forced["assembly"]) - set(plain["assembly"]) <= {"GCF_001343785.1"}
    assert "GCF_001343785.1" in set(forced["assembly"])


def test_included_assembly_keeps_all_its_segments():
    forced = subset.draw_subset(_records(), 0.1, seed=5, include={"GCF_001343785.1"})
    assert set(forced.loc[forced["assembly"] == "GCF_001343785.1", "segment"]) == {"HA", "NA"}


def test_include_absent_assembly_fails_loudly():
    with pytest.raises(ValueError, match="not in the metadata"):
        subset.draw_subset(_records(), 0.1, seed=5, include={"GCF_nope"})


def test_read_include_accepts_table_and_list(tmp_path):
    table = tmp_path / "t.tsv"
    table.write_text("assembly\tgroup\nA1\tmixed\nA2\trefseq\n")
    plain = tmp_path / "l.txt"
    plain.write_text("# comment\nA1\n\nA2\n")
    assert subset.read_include(table) == {"A1", "A2"}
    assert subset.read_include(plain) == {"A1", "A2"}


def test_panel_groups_and_expectations():
    panel = panel_mod.build_panel(_records())
    assert dict(panel["group"].value_counts()) == {"mixed": 2, "refseq": 1}
    row = panel[panel["assembly"] == "GCF_001343785.1"].iloc[0]
    assert row["expected"] == "reassortant"
    assert (panel.loc[panel["group"] == "mixed", "expected"] == "").all()


def test_score_keeps_readings_apart_and_ignores_absent():
    panel = pd.DataFrame(
        {
            "assembly": ["P", "N", "M1", "M2", "M3"],
            "group": ["refseq", "refseq", "mixed", "mixed", "mixed"],
            "expected": ["reassortant", "not_reassortant", "", "", ""],
        }
    )
    called = pd.Series([True, False, True, False, pd.NA], dtype="boolean")
    out = recall.score(panel, {"cut": called}).set_index("reading")
    assert out.loc["recall (expected reassortant)", "fraction"] == 1.0
    assert out.loc["false calls (expected not)", "fraction"] == 0.0
    mixed = out.loc["co-infection call rate (mixed)"]
    assert (mixed["panel"], mixed["in_run"], mixed["called"]) == (3, 2, 1)


def test_parse_cut():
    assert recall.parse_cut("abs:5:0.5:patristic_divergence") == (
        "abs", 5.0, 0.5, "patristic_divergence", None, "conflict_set_size",
    )
    rel = recall.parse_cut("rel:0.19:7.7:relative_depth:t.tsv:relative_breadth")
    assert rel[4] == Path("t.tsv") and rel[5] == "relative_breadth"
    with pytest.raises(Exception):
        recall.parse_cut("abs:5")
