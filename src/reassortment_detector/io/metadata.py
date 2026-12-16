"""Metadata ingestion, deduplication, and assembly-to-tip indexing."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from reassortment_detector.config import MetadataConfig

REQUIRED_COLUMNS: frozenset[str] = frozenset(
    {
        "organism",
        "cluster_number",
        "centroid",
        "accession",
        "assembly",
        "segment",
        "genotype",
        "ha_subtype",
        "na_subtype",
        "host",
        "country",
        "collection_date",
        "length",
        "identity_to_centroid",
    }
)


@dataclass(frozen=True)
class MetadataIndex:
    """In-memory index linking assemblies, segments, and phylogenetic tree tips.

    Parameters
    ----------
    records : pd.DataFrame
        Cleaned, deduplicated, and filtered metadata table including
        ``is_exact_match``, ``ambiguous_segment``,
        ``collection_date_imputed`` and ``mixed_subtype_sample`` boolean flags.
    assembly_to_tips : dict[str, dict[str, str]]
        Mapping from ``assembly_id`` to ``{segment: centroid_id}``.
    tip_to_assemblies : dict[str, dict[str, set[str]]]
        Inverted index mapping ``segment`` to ``{centroid_id: set[assembly_id]}``.
    segments : tuple[str, ...]
        Sorted tuple of unique segments present after filtering.
    assemblies : tuple[str, ...]
        Sorted tuple of unique assembly IDs retained after filtering.
    """

    records: pd.DataFrame
    assembly_to_tips: dict[str, dict[str, str]]
    tip_to_assemblies: dict[str, dict[str, set[str]]]
    segments: tuple[str, ...]
    assemblies: tuple[str, ...]


def load_metadata(
    metadata_path: str | Path,
    config: MetadataConfig | None = None,
) -> MetadataIndex:
    """Load sequence-to-assembly metadata and build assembly/tip indices.

    All input sequences are assumed to be pre-clustered (>99% identity to
    centroid); ``identity_to_centroid`` is preserved as metadata and used for
    exact-match flagging and duplicate tie-breaking rather than identity
    filtering.

    Parameters
    ----------
    metadata_path : str or Path
        Path to the delimited metadata table.
    config : MetadataConfig, optional
        Metadata ingestion configuration. Uses default settings if omitted.

    Returns
    -------
    MetadataIndex
        Validated records and bidirectional assembly-to-tip indices.

    Raises
    ------
    FileNotFoundError
        If ``metadata_path`` does not exist.
    ValueError
        If required columns are missing from the metadata table.
    """
    cfg = config or MetadataConfig()
    path = Path(metadata_path)
    if not path.is_file():
        raise FileNotFoundError(f"Metadata file not found: {path}")

    df = pd.read_csv(
        path,
        sep=cfg.delimiter,
        keep_default_na=False,
        na_values=["", "NaN", "nan", "NULL", "null", "None"],
        dtype={
            "organism": "string",
            "centroid": "string",
            "accession": "string",
            "assembly": "string",
            "segment": "string",
            "genotype": "string",
            "ha_subtype": "string",
            "na_subtype": "string",
            "host": "string",
            "country": "string",
            "collection_date": "string",
        },
        skipinitialspace=True,
    )
    df.columns = [col.strip() for col in df.columns]

    missing_cols = REQUIRED_COLUMNS - set(df.columns)
    if missing_cols:
        missing_str = ", ".join(sorted(missing_cols))
        raise ValueError(f"Metadata table is missing required columns: {missing_str}")

    df = _clean_and_filter_rows(df, min_length=cfg.min_sequence_length)
    df = _resolve_duplicates(df)
    df = _impute_collection_dates(df, enabled=cfg.impute_collection_date)
    df = _flag_mixed_subtype_samples(df)
    df = _filter_incomplete_assemblies(df, min_segments=cfg.min_segments_per_assembly)

    assembly_to_tips, tip_to_assemblies = _build_indices(df)
    segments = tuple(sorted(tip_to_assemblies.keys()))
    assemblies = tuple(sorted(assembly_to_tips.keys()))

    return MetadataIndex(
        records=df.reset_index(drop=True),
        assembly_to_tips=assembly_to_tips,
        tip_to_assemblies=tip_to_assemblies,
        segments=segments,
        assemblies=assemblies,
    )


def _clean_and_filter_rows(df: pd.DataFrame, min_length: int) -> pd.DataFrame:
    """Strip whitespace, drop unmapped rows, coerce numerics, and flag exact matches.

    Parameters
    ----------
    df : pd.DataFrame
        Raw metadata DataFrame.
    min_length : int
        Minimum sequence length to retain (0 disables length filtering).

    Returns
    -------
    pd.DataFrame
        Cleaned DataFrame with ``is_exact_match`` column added.
    """
    cleaned = df.copy()
    for col in ("assembly", "segment", "centroid", "accession"):
        cleaned[col] = cleaned[col].str.strip()

    # Drop rows without valid assembly, segment, or centroid identifiers
    valid_mask = (
        cleaned["assembly"].notna()
        & (cleaned["assembly"] != "")
        & cleaned["segment"].notna()
        & (cleaned["segment"] != "")
        & cleaned["centroid"].notna()
        & (cleaned["centroid"] != "")
    )
    cleaned = cleaned.loc[valid_mask].copy()

    cleaned["length"] = pd.to_numeric(cleaned["length"], errors="coerce").fillna(0).astype(int)
    cleaned["identity_to_centroid"] = pd.to_numeric(
        cleaned["identity_to_centroid"], errors="coerce"
    ).fillna(0.0)

    if min_length > 0:
        cleaned = cleaned.loc[cleaned["length"] >= min_length].copy()

    cleaned["is_exact_match"] = (
        (cleaned["accession"] == cleaned["centroid"])
        | (cleaned["identity_to_centroid"] >= 100.0)
    )
    return cleaned


def _flag_mixed_subtype_samples(df: pd.DataFrame) -> pd.DataFrame:
    """Flag assemblies whose source annotation reports a mixed-subtype sample.

    In this dataset the marker sits on the six internal segments (PB2, PB1, PA,
    NP, MP, NS) while HA and NA carry a typed subtype, because the subtype is
    defined by HA and NA whereas the internal segments could not be attributed
    to either virus in the sample. That is a co-infection: more than one virus
    was present, which is the precondition for reassortment.

    The flag is set for every row of an affected assembly, since the condition
    is a property of the isolate rather than of one segment.

    Parameters
    ----------
    df : pd.DataFrame
        Metadata rows carrying ``assembly`` and ``genotype`` columns.

    Returns
    -------
    pd.DataFrame
        Rows with a boolean ``mixed_subtype_sample`` column added.
    """
    out = df.copy()
    out["mixed_subtype_sample"] = False
    if out.empty or "genotype" not in out.columns:
        return out

    is_mixed = out["genotype"].fillna("").astype(str).str.strip().str.lower() == "mixed"
    if not bool(is_mixed.any()):
        return out

    affected = set(out.loc[is_mixed, "assembly"].unique())
    out["mixed_subtype_sample"] = out["assembly"].isin(affected)
    return out


def _impute_collection_dates(df: pd.DataFrame, enabled: bool = True) -> pd.DataFrame:
    """Fill blank ``collection_date`` values from sibling rows of the same assembly.

    A collection date is a property of the isolate, not of its individual
    segments, so a segment row lacking one can borrow it from the assembly's
    other segments. Imputation is applied only when the non-blank sibling
    dates agree; where they differ in precision, the coarsest shared
    representation is used rather than inventing a day or month that was never
    observed. Assemblies whose siblings genuinely disagree, and those with no
    dated sibling at all, are left blank.

    This matters because the classification baseline is chronological (see
    ``docs/call_quality_plan.md`` section 2): an assembly with no date cannot be
    placed relative to its reference population, so it would otherwise drop out
    of the analysis entirely.

    Parameters
    ----------
    df : pd.DataFrame
        Metadata rows carrying ``assembly`` and ``collection_date`` columns.
    enabled : bool, optional
        When ``False``, no value is imputed and every row is flagged as not
        imputed (default is ``True``).

    Returns
    -------
    pd.DataFrame
        Rows with blanks filled where recoverable and a boolean
        ``collection_date_imputed`` column marking every filled value, so an
        imputed date is never mistaken for an observed one.
    """
    out = df.copy()
    out["collection_date"] = out["collection_date"].fillna("").astype(str).str.strip()
    out["collection_date_imputed"] = False

    if not enabled or out.empty:
        return out

    blank = out["collection_date"] == ""
    if not bool(blank.any()):
        return out

    # Only assemblies that have both a blank and at least one dated row.
    affected = set(out.loc[blank, "assembly"].unique())
    for assembly in affected:
        rows = out["assembly"] == assembly
        observed = sorted({d for d in out.loc[rows, "collection_date"] if d != ""})
        if not observed:
            continue

        resolved = _coarsest_agreeing_date(observed)
        if resolved is None:
            continue

        fill = rows & blank
        out.loc[fill, "collection_date"] = resolved
        out.loc[fill, "collection_date_imputed"] = True

    return out


def _coarsest_agreeing_date(observed: list[str]) -> str | None:
    """Reduce observed dates to the coarsest representation they all agree on.

    Parameters
    ----------
    observed : list[str]
        Distinct non-blank ``collection_date`` values for one assembly.

    Returns
    -------
    str or None
        ``YYYY-MM-DD``, ``YYYY-MM`` or ``YYYY`` when every value agrees at that
        precision, otherwise ``None``. Never returns a precision finer than the
        least precise input, so no day or month is invented.
    """
    if not observed:
        return None
    if len(observed) == 1:
        return observed[0]

    # Compare at successively coarser precisions: full date, month, year.
    for width in (10, 7, 4):
        truncated = {value[:width] for value in observed}
        if len(truncated) == 1 and all(len(value) >= width for value in observed):
            return truncated.pop()
    return None


def _resolve_duplicates(df: pd.DataFrame) -> pd.DataFrame:
    """Resolve duplicate (assembly, segment) pairs deterministically.

    Tie-breaking order:
    1. Highest ``identity_to_centroid``
    2. Longest ``length``
    3. Lexicographically first ``accession`` (for full determinism)

    Pairs with more than one input record are flagged with
    ``ambiguous_segment = True``.

    Parameters
    ----------
    df : pd.DataFrame
        Cleaned metadata DataFrame.

    Returns
    -------
    pd.DataFrame
        Deduplicated DataFrame with ``ambiguous_segment`` boolean column.
    """
    if df.empty:
        out = df.copy()
        out["ambiguous_segment"] = pd.Series(dtype=bool)
        return out

    pair_counts = df.groupby(["assembly", "segment"])["accession"].transform("size")
    dedup = df.copy()
    dedup["ambiguous_segment"] = pair_counts > 1

    dedup = dedup.sort_values(
        by=["assembly", "segment", "identity_to_centroid", "length", "accession"],
        ascending=[True, True, False, False, True],
        kind="mergesort",
    )
    dedup = dedup.drop_duplicates(subset=["assembly", "segment"], keep="first")
    return dedup


def _filter_incomplete_assemblies(df: pd.DataFrame, min_segments: int) -> pd.DataFrame:
    """Retain only assemblies with at least ``min_segments`` mapped segments.

    Parameters
    ----------
    df : pd.DataFrame
        Deduplicated metadata DataFrame.
    min_segments : int
        Minimum number of distinct segments required per assembly.

    Returns
    -------
    pd.DataFrame
        Filtered DataFrame containing only sufficiently complete assemblies.
    """
    if df.empty:
        return df.copy()

    seg_counts = df.groupby("assembly")["segment"].transform("nunique")
    return df.loc[seg_counts >= min_segments].copy()


def _build_indices(
    df: pd.DataFrame,
) -> tuple[dict[str, dict[str, str]], dict[str, dict[str, set[str]]]]:
    """Construct bidirectional assembly-to-tip and tip-to-assembly dictionaries.

    Parameters
    ----------
    df : pd.DataFrame
        Deduplicated and filtered metadata DataFrame.

    Returns
    -------
    tuple[dict[str, dict[str, str]], dict[str, dict[str, set[str]]]]
        ``(assembly_to_tips, tip_to_assemblies)`` dictionaries.
    """
    assembly_to_tips: dict[str, dict[str, str]] = defaultdict(dict)
    tip_to_assemblies: dict[str, dict[str, set[str]]] = defaultdict(
        lambda: defaultdict(set)
    )

    for assembly_id, segment, centroid_id in zip(
        df["assembly"], df["segment"], df["centroid"], strict=True
    ):
        asm = str(assembly_id)
        seg = str(segment)
        tip = str(centroid_id)
        assembly_to_tips[asm][seg] = tip
        tip_to_assemblies[seg][tip].add(asm)

    return (
        {asm: dict(segs) for asm, segs in assembly_to_tips.items()},
        {
            seg: {tip: set(asms) for tip, asms in tips.items()}
            for seg, tips in tip_to_assemblies.items()
        },
    )