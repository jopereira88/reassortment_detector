"""Unit tests for metadata ingestion and assembly-to-tip indexing."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from reassortment_detector.config import MetadataConfig
from reassortment_detector.io.metadata import load_metadata

HEADER = (
    "organism;cluster_number;centroid;accession;assembly;segment;genotype;"
    "ha_subtype;na_subtype;host;country;collection_date;length;identity_to_centroid\n"
)


def _write_metadata(tmp_path: Path, rows: list[str]) -> Path:
    """Write a semicolon-delimited metadata fixture file.

    Parameters
    ----------
    tmp_path : Path
        Pytest temporary directory.
    rows : list[str]
        Data lines without trailing newlines.

    Returns
    -------
    Path
        Path to the created metadata file.
    """
    meta_file = tmp_path / "metadata.csv"
    meta_file.write_text(HEADER + "\n".join(rows) + "\n", encoding="utf-8")
    return meta_file


def test_load_metadata_builds_bidirectional_indices(tmp_path: Path) -> None:
    """Verify assembly_to_tips and tip_to_assemblies mapping with shared centroids."""
    rows = [
        "IAV;1;C_PB2_1;ACC1;ASM_A;PB2;G1;H1;N1;Human;PT;2025-01-01;2280;100.0",
        "IAV;2;C_HA_1;ACC2;ASM_A;HA;G1;H1;N1;Human;PT;2025-01-01;1700;99.5",
        "IAV;1;C_PB2_1;ACC3;ASM_B;PB2;G1;H1;N1;Human;PT;2025-01-02;2280;99.4",
        "IAV;3;C_HA_2;ACC4;ASM_B;HA;G2;H3;N2;Human;PT;2025-01-02;1700;100.0",
    ]
    path = _write_metadata(tmp_path, rows)

    index = load_metadata(path)

    assert index.assemblies == ("ASM_A", "ASM_B")
    assert index.segments == ("HA", "PB2")
    assert index.assembly_to_tips == {
        "ASM_A": {"PB2": "C_PB2_1", "HA": "C_HA_1"},
        "ASM_B": {"PB2": "C_PB2_1", "HA": "C_HA_2"},
    }
    assert index.tip_to_assemblies["PB2"]["C_PB2_1"] == {"ASM_A", "ASM_B"}
    assert index.tip_to_assemblies["HA"]["C_HA_1"] == {"ASM_A"}
    assert index.tip_to_assemblies["HA"]["C_HA_2"] == {"ASM_B"}

    exact_flags = dict(
        zip(index.records["accession"], index.records["is_exact_match"], strict=True)
    )
    assert exact_flags == {"ACC1": True, "ACC2": False, "ACC3": False, "ACC4": True}


def test_drops_missing_assembly_and_single_segment_assemblies(tmp_path: Path) -> None:
    """Verify rows without assembly and assemblies with <2 segments are excluded."""
    rows = [
        "IAV;1;C_PB2_1;ACC1;;PB2;G1;H1;N1;Human;PT;2025-01-01;2280;100.0",
        "IAV;1;C_PB2_1;ACC2;ASM_SINGLE;PB2;G1;H1;N1;Human;PT;2025-01-01;2280;100.0",
        "IAV;1;C_PB2_1;ACC3;ASM_OK;PB2;G1;H1;N1;Human;PT;2025-01-01;2280;99.8",
        "IAV;2;C_HA_1;ACC4;ASM_OK;HA;G1;H1;N1;Human;PT;2025-01-01;1700;99.7",
    ]
    path = _write_metadata(tmp_path, rows)

    index = load_metadata(path)

    assert index.assemblies == ("ASM_OK",)
    assert len(index.records) == 2


def test_duplicate_assembly_segment_tie_breaking(tmp_path: Path) -> None:
    """Verify deterministic tie-breaking by identity_to_centroid then length."""
    rows = [
        # Duplicate PB2: ACC_LOW_ID loses to ACC_HIGH_ID_LONG; ACC_HIGH_ID_SHORT loses by length
        "IAV;1;C_PB2_LOW;ACC_LOW_ID;ASM_DUP;PB2;G1;H1;N1;Human;PT;2025-01-01;2300;99.1",
        "IAV;1;C_PB2_SHORT;ACC_HIGH_ID_SHORT;ASM_DUP;PB2;G1;H1;N1;Human;PT;2025-01-01;2100;99.9",
        "IAV;1;C_PB2_WIN;ACC_HIGH_ID_LONG;ASM_DUP;PB2;G1;H1;N1;Human;PT;2025-01-01;2280;99.9",
        # Single clean HA segment
        "IAV;2;C_HA_1;ACC_HA;ASM_DUP;HA;G1;H1;N1;Human;PT;2025-01-01;1700;100.0",
    ]
    path = _write_metadata(tmp_path, rows)

    index = load_metadata(path)

    assert index.assembly_to_tips["ASM_DUP"]["PB2"] == "C_PB2_WIN"
    pb2_row = index.records.loc[index.records["segment"] == "PB2"].iloc[0]
    ha_row = index.records.loc[index.records["segment"] == "HA"].iloc[0]
    assert bool(pb2_row["ambiguous_segment"]) is True
    assert bool(ha_row["ambiguous_segment"]) is False


def test_min_sequence_length_filter(tmp_path: Path) -> None:
    """Verify optional minimum sequence length filter excludes short fragments."""
    rows = [
        "IAV;1;C_PB2_1;ACC1;ASM_A;PB2;G1;H1;N1;Human;PT;2025-01-01;2280;100.0",
        "IAV;2;C_HA_1;ACC2;ASM_A;HA;G1;H1;N1;Human;PT;2025-01-01;400;99.5",
    ]
    path = _write_metadata(tmp_path, rows)

    cfg = MetadataConfig(min_sequence_length=1000)
    index = load_metadata(path, config=cfg)

    # HA is dropped for being <1000 nt, leaving ASM_A with only 1 segment -> dropped
    assert index.assemblies == ()
    assert index.records.empty


def test_missing_columns_raises_value_error(tmp_path: Path) -> None:
    """Verify missing required columns raise a descriptive ValueError."""
    bad_file = tmp_path / "bad.csv"
    bad_file.write_text("assembly;segment;centroid\nASM1;HA;C1\n", encoding="utf-8")

    with pytest.raises(ValueError, match="missing required columns"):
        load_metadata(bad_file)


def test_missing_file_raises_file_not_found(tmp_path: Path) -> None:
    """Verify non-existent metadata path raises FileNotFoundError."""
    with pytest.raises(FileNotFoundError):
        load_metadata(tmp_path / "does_not_exist.csv")

def _write_table(path: Path, rows: list[dict[str, object]]) -> Path:
    """Write a minimal metadata table covering the required columns."""
    base = {
        "organism": "Influenza A virus",
        "cluster_number": ">Cluster 0",
        "centroid": "C1",
        "accession": "A1",
        "assembly": "ASM",
        "segment": "HA",
        "genotype": "H1N1",
        "ha_subtype": "H1",
        "na_subtype": "N1",
        "host": "Homo sapiens",
        "country": "USA",
        "collection_date": "2009-04-09",
        "length": 1700,
        "identity_to_centroid": 100.0,
    }
    frame = pd.DataFrame([{**base, **row} for row in rows])
    frame.to_csv(path, sep="\t", index=False)
    return path


def test_blank_collection_date_imputed_from_sibling_segments(tmp_path: Path) -> None:
    """Verify a segment with no date borrows the assembly's agreed date."""
    path = _write_table(
        tmp_path / "m.tsv",
        [
            {"segment": "HA", "accession": "A1", "centroid": "C1", "collection_date": "1934"},
            {"segment": "NA", "accession": "A2", "centroid": "C2", "collection_date": ""},
            {"segment": "NP", "accession": "A3", "centroid": "C3", "collection_date": "1934"},
        ],
    )
    idx = load_metadata(path, config=MetadataConfig(delimiter="\t"))
    rec = idx.records.set_index("segment")

    assert rec.loc["NA", "collection_date"] == "1934"
    assert bool(rec.loc["NA", "collection_date_imputed"]) is True
    # Observed values must not be marked as imputed.
    assert bool(rec.loc["HA", "collection_date_imputed"]) is False


def test_imputation_never_invents_precision(tmp_path: Path) -> None:
    """Verify disagreeing precisions collapse to the coarsest shared value."""
    path = _write_table(
        tmp_path / "m.tsv",
        [
            {"segment": "HA", "accession": "A1", "centroid": "C1", "collection_date": "1999-03-15"},
            {"segment": "NA", "accession": "A2", "centroid": "C2", "collection_date": ""},
            {"segment": "NP", "accession": "A3", "centroid": "C3", "collection_date": "1999"},
        ],
    )
    idx = load_metadata(path, config=MetadataConfig(delimiter="\t"))
    rec = idx.records.set_index("segment")

    # Year agrees, day does not exist in every record: do not fabricate one.
    assert rec.loc["NA", "collection_date"] == "1999"


def test_conflicting_sibling_dates_are_not_imputed(tmp_path: Path) -> None:
    """Verify genuinely disagreeing dates leave the blank in place."""
    path = _write_table(
        tmp_path / "m.tsv",
        [
            {"segment": "HA", "accession": "A1", "centroid": "C1", "collection_date": "1999"},
            {"segment": "NA", "accession": "A2", "centroid": "C2", "collection_date": ""},
            {"segment": "NP", "accession": "A3", "centroid": "C3", "collection_date": "2009"},
        ],
    )
    idx = load_metadata(path, config=MetadataConfig(delimiter="\t"))
    rec = idx.records.set_index("segment")

    assert rec.loc["NA", "collection_date"] == ""
    assert bool(rec.loc["NA", "collection_date_imputed"]) is False


def test_imputation_can_be_disabled(tmp_path: Path) -> None:
    """Verify the config switch leaves blanks untouched."""
    path = _write_table(
        tmp_path / "m.tsv",
        [
            {"segment": "HA", "accession": "A1", "centroid": "C1", "collection_date": "1934"},
            {"segment": "NA", "accession": "A2", "centroid": "C2", "collection_date": ""},
        ],
    )
    idx = load_metadata(
        path, config=MetadataConfig(delimiter="\t", impute_collection_date=False)
    )
    rec = idx.records.set_index("segment")

    assert rec.loc["NA", "collection_date"] == ""
    assert not bool(idx.records["collection_date_imputed"].any())


def test_mixed_subtype_annotation_flags_the_whole_assembly(tmp_path: Path) -> None:
    """Verify the marker on internal segments flags every row of the assembly.

    The annotation sits on the internal segments, which cannot be attributed to
    either virus in the sample, while HA and NA carry the typed subtype. The
    condition belongs to the isolate, so it must reach every row.
    """
    path = _write_table(
        tmp_path / "m.tsv",
        [
            {"segment": "HA", "accession": "A1", "centroid": "C1", "genotype": "H9N2"},
            {"segment": "NA", "accession": "A2", "centroid": "C2", "genotype": "H9N2"},
            {"segment": "PB2", "accession": "A3", "centroid": "C3", "genotype": "mixed"},
            {"segment": "NP", "accession": "A4", "centroid": "C4", "genotype": "Mixed"},
        ],
    )
    idx = load_metadata(path, config=MetadataConfig(delimiter="\t"))

    assert bool(idx.records["mixed_subtype_sample"].all())


def test_untyped_assembly_is_not_flagged_mixed(tmp_path: Path) -> None:
    """Verify ordinary assemblies carry the flag as False."""
    path = _write_table(
        tmp_path / "m.tsv",
        [
            {"segment": "HA", "accession": "A1", "centroid": "C1", "genotype": "H3N2"},
            {"segment": "NA", "accession": "A2", "centroid": "C2", "genotype": "H3N2"},
        ],
    )
    idx = load_metadata(path, config=MetadataConfig(delimiter="\t"))

    assert not bool(idx.records["mixed_subtype_sample"].any())
