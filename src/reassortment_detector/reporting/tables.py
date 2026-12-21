"""Tabular report generation for reassortment calls and pairwise metrics."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from reassortment_detector.core.classifier import AssemblyClassification
from reassortment_detector.core.distances import ScreeningSummary, SegmentDistanceMatrix
from reassortment_detector.core.splits import SplitConfirmationSummary
from reassortment_detector.io.metadata import MetadataIndex
from reassortment_detector.parallel import (
    chunk_ranges,
    clear_worker_state,
    flatten,
    get_worker_state,
    map_tasks,
    set_worker_state,
)

_METADATA_ANNOTATION_COLS: tuple[str, ...] = (
    "organism",
    "genotype",
    "ha_subtype",
    "na_subtype",
    "host",
    "country",
    "collection_date",
)


def build_assembly_tip_indices(
    metadata_index: MetadataIndex,
    segment_matrices: dict[str, SegmentDistanceMatrix],
) -> dict[str, np.ndarray]:
    """Map every assembly to its tip row index, per segment, as one array.

    Builds the lookup the closest-neighbour search needs so that the search is a
    single vectorized gather instead of a Python loop over all assemblies. Entries
    are ``-1`` where an assembly has no tip in that segment's matrix.

    Parameters
    ----------
    metadata_index : MetadataIndex
        Indexed sequence-to-assembly metadata. Array positions follow
        ``metadata_index.assemblies``.
    segment_matrices : dict[str, SegmentDistanceMatrix]
        Tip-space patristic distance matrices keyed by segment.

    Returns
    -------
    dict[str, np.ndarray]
        Mapping from segment to an ``intp`` array of tip indices per assembly.
    """
    assemblies = metadata_index.assemblies
    indices: dict[str, np.ndarray] = {}

    for segment, matrix in segment_matrices.items():
        tip_to_index = matrix.tip_to_index
        column = np.full(len(assemblies), -1, dtype=np.intp)
        for position, assembly in enumerate(assemblies):
            tip = metadata_index.assembly_to_tips.get(assembly, {}).get(segment)
            if tip is None:
                continue
            tip_index = tip_to_index.get(tip)
            if tip_index is not None:
                column[position] = tip_index
        indices[segment] = column

    return indices


def _calls_rows_task(
    bounds: tuple[int, int],
) -> list[dict[str, object]]:
    """Build the report rows for a slice of classifications in a worker process.

    Defined at module level so it can be dispatched to worker processes. The
    classifications, metadata, and distance matrices are read from state
    inherited at fork time; only the row dictionaries travel back.

    Parameters
    ----------
    bounds : tuple[int, int]
        Half-open ``(start, stop)`` range of classification indices.

    Returns
    -------
    list[dict[str, object]]
        Report rows for that slice, in order.
    """
    state = get_worker_state("calls")
    start, stop = bounds
    return [
        _build_call_row(
            call=call,
            metadata_index=state["metadata_index"],
            segment_matrices=state["segment_matrices"],
            meta_by_asm=state["meta_by_asm"],
            assembly_tip_indices=state["assembly_tip_indices"],
            assembly_positions=state["assembly_positions"],
        )
        for call in state["classifications"][start:stop]
    ]


def _build_call_row(
    call: AssemblyClassification,
    metadata_index: MetadataIndex,
    segment_matrices: dict[str, SegmentDistanceMatrix],
    meta_by_asm: dict[str, dict[str, str]],
    assembly_tip_indices: dict[str, np.ndarray],
    assembly_positions: dict[str, int],
) -> dict[str, object]:
    """Build one assembly's row of the reassortment calls table.

    Parameters
    ----------
    call : AssemblyClassification
        Classification record for the assembly.
    metadata_index : MetadataIndex
        Indexed sequence-to-assembly metadata.
    segment_matrices : dict[str, SegmentDistanceMatrix]
        Tip-space patristic distance matrices keyed by segment.
    meta_by_asm : dict[str, dict[str, str]]
        Precomputed per-assembly metadata annotations.
    assembly_tip_indices : dict[str, np.ndarray]
        Per-segment tip index arrays from :func:`build_assembly_tip_indices`.
    assembly_positions : dict[str, int]
        Position of each assembly within ``metadata_index.assemblies``.

    Returns
    -------
    dict[str, object]
        One row of the calls table.
    """
    asm_meta = meta_by_asm.get(call.assembly, {})
    position = assembly_positions.get(call.assembly)

    closest_backbone = _describe_closest_neighbor_group(
        assembly=call.assembly,
        segments=call.backbone_segments,
        metadata_index=metadata_index,
        segment_matrices=segment_matrices,
        meta_by_asm=meta_by_asm,
        assembly_tip_indices=assembly_tip_indices,
        assembly_position=position,
    )
    closest_discordant = _describe_closest_neighbor_group(
        assembly=call.assembly,
        segments=call.discordant_segments,
        metadata_index=metadata_index,
        segment_matrices=segment_matrices,
        meta_by_asm=meta_by_asm,
        assembly_tip_indices=assembly_tip_indices,
        assembly_position=position,
    )

    row: dict[str, object] = {
        "assembly_id": call.assembly,
        "status": call.status,
        "reason": call.reason,
        "profile_used": call.profile_used,
        "mapped_segments": ",".join(call.mapped_segments),
        "analysed_segments": ",".join(call.analysed_segments),
        "unanalysed_segments": ",".join(call.unanalysed_segments),
        "backbone_segments": ",".join(call.backbone_segments),
        "discordant_segments": ",".join(call.discordant_segments),
        "concordance_groups": ";".join(
            ",".join(group) for group in call.concordance_groups
        ),
        "partition_ambiguous": call.partition_ambiguous,
        "max_ufboot_support": round(call.max_ufboot_support, 2),
        "max_patristic_divergence": round(call.max_patristic_divergence, 6),
        "min_knn_overlap": round(call.min_knn_overlap, 4),
        "min_spearman_rho": round(call.min_spearman_rho, 4),
        "confirmed_pair_count": call.confirmed_pair_count,
        "candidate_pair_count": call.candidate_pair_count,
        "mapping_resolution_flag": (
            "exact_100" if call.all_exact_match else "clustered_gt99"
        ),
        "has_ambiguous_segment": call.has_ambiguous_segment,
        "mixed_subtype_sample": call.mixed_subtype_sample,
        "closest_clade_backbone": closest_backbone,
        "closest_clade_discordant": closest_discordant,
    }
    for col in _METADATA_ANNOTATION_COLS:
        row[col] = asm_meta.get(col, "")
    return row


def build_calls_dataframe(
    classifications: list[AssemblyClassification],
    metadata_index: MetadataIndex,
    screening_summary: ScreeningSummary | None = None,
    jobs: int = 1,
    progress: bool = False,
    stage_position: tuple[int, int] | None = None,
) -> pd.DataFrame:
    """Build the main per-assembly reassortment calls DataFrame.

    Combines classification verdicts, conflict metrics, mapping resolution
    flags, taxon-agnostic metadata annotations, and closest neighbor clade
    summaries for backbone vs. discordant segments.

    Parameters
    ----------
    classifications : list[AssemblyClassification]
        Final classification records for all retained assemblies.
    metadata_index : MetadataIndex
        Indexed sequence-to-assembly metadata.
    screening_summary : ScreeningSummary, optional
        Screening summary containing precomputed tip-space patristic distance
        matrices used to annotate closest backbone and discordant neighbors.
    jobs : int, optional
        Number of worker processes building row blocks concurrently
        (default is ``1``).
    progress : bool, optional
        Whether to render a live progress bar (default is ``False``).
    stage_position : tuple[int, int] or None, optional
        ``(stage_index, stage_count)`` prefix for the progress bar.

    Returns
    -------
    pd.DataFrame
        DataFrame formatted for export as ``reassortment_calls.tsv``.
    """
    meta_by_asm = _summarize_assembly_metadata(metadata_index)
    seg_matrices = (
        screening_summary.segment_matrices if screening_summary is not None else {}
    )
    assembly_tip_indices = build_assembly_tip_indices(metadata_index, seg_matrices)
    assembly_positions = {
        assembly: position
        for position, assembly in enumerate(metadata_index.assemblies)
    }

    chunks = chunk_ranges(len(classifications), jobs)
    set_worker_state(
        calls={
            "classifications": classifications,
            "metadata_index": metadata_index,
            "segment_matrices": seg_matrices,
            "meta_by_asm": meta_by_asm,
            "assembly_tip_indices": assembly_tip_indices,
            "assembly_positions": assembly_positions,
        }
    )
    try:
        rows: list[dict[str, object]] = flatten(
            map_tasks(
                _calls_rows_task,
                chunks,
                jobs=jobs,
                label="Building calls table",
                progress=progress,
                stage_position=stage_position,
                detail_fn=lambda bounds: f"{bounds[0]}-{bounds[1]}",
            )
        )
    finally:
        clear_worker_state()

    return pd.DataFrame(rows)


def build_pairwise_dataframe(
    screening_summary: ScreeningSummary,
    split_summary: SplitConfirmationSummary,
) -> pd.DataFrame:
    """Build a detailed per-assembly, per-segment-pair metrics DataFrame.

    Parameters
    ----------
    screening_summary : ScreeningSummary
        Dual-metric (k-NN and Spearman) screening results.
    split_summary : SplitConfirmationSummary
        Bootstrap split incompatibility results.

    Returns
    -------
    pd.DataFrame
        Combined pairwise metrics table suitable for downstream inspection.
    """
    split_lookup = {
        (c.assembly, min(c.segment_i, c.segment_j), max(c.segment_i, c.segment_j)): c
        for c in split_summary.pair_conflicts
    }

    rows: list[dict[str, object]] = []
    for res in screening_summary.pair_results:
        seg_a, seg_b = sorted((res.segment_i, res.segment_j))
        conflict = split_lookup.get((res.assembly, seg_a, seg_b))

        rows.append(
            {
                "assembly_id": res.assembly,
                "segment_i": seg_a,
                "segment_j": seg_b,
                "knn_overlap": round(res.knn_overlap, 4),
                "spearman_rho": round(res.spearman_rho, 4),
                "patristic_divergence": round(res.patristic_divergence, 6),
                "knn_flagged": res.knn_flagged,
                "spearman_flagged": res.spearman_flagged,
                "screening_candidate": res.is_candidate,
                "ufboot_support": (
                    round(conflict.ufboot_support, 2) if conflict is not None else 0.0
                ),
                "split_freq_i": (
                    round(conflict.split_freq_i, 2) if conflict is not None else 0.0
                ),
                "split_freq_j": (
                    round(conflict.split_freq_j, 2) if conflict is not None else 0.0
                ),
                "conflict_set_size": (
                    conflict.conflict_set_size if conflict is not None else 0
                ),
                "conflict_split_size": (
                    conflict.conflict_split_size if conflict is not None else 0
                ),
                "incompatible_pair_count": (
                    conflict.incompatible_pair_count if conflict is not None else 0
                ),
                "is_supported_conflict": (
                    conflict.is_supported_conflict if conflict is not None else False
                ),
                "shared_assemblies_count": res.shared_assemblies_count,
            }
        )

    return pd.DataFrame(rows)


def export_reassortment_reports(
    output_dir: str | Path,
    classifications: list[AssemblyClassification],
    metadata_index: MetadataIndex,
    screening_summary: ScreeningSummary,
    split_summary: SplitConfirmationSummary,
    jobs: int = 1,
    progress: bool = False,
    stage_position: tuple[int, int] | None = None,
) -> tuple[Path, Path]:
    """Write ``reassortment_calls.tsv`` and ``pairwise_metrics.tsv`` to disk.

    Parameters
    ----------
    output_dir : str or Path
        Destination directory (created if it does not exist).
    classifications : list[AssemblyClassification]
        Final assembly classification records.
    metadata_index : MetadataIndex
        Indexed sequence-to-assembly metadata.
    screening_summary : ScreeningSummary
        Dual-metric screening summary.
    split_summary : SplitConfirmationSummary
        Bootstrap split confirmation summary.

    jobs : int, optional
        Number of worker processes building the calls table concurrently
        (default is ``1``).
    progress : bool, optional
        Whether to render a live progress bar (default is ``False``).
    stage_position : tuple[int, int] or None, optional
        ``(stage_index, stage_count)`` prefix for the progress bar.

    Returns
    -------
    tuple[Path, Path]
        Paths to the written ``(reassortment_calls.tsv, pairwise_metrics.tsv)`` files.
    """
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    calls_df = build_calls_dataframe(
        classifications=classifications,
        metadata_index=metadata_index,
        screening_summary=screening_summary,
        jobs=jobs,
        progress=progress,
        stage_position=stage_position,
    )
    pairwise_df = build_pairwise_dataframe(
        screening_summary=screening_summary,
        split_summary=split_summary,
    )

    calls_file = out_path / "reassortment_calls.tsv"
    pairwise_file = out_path / "pairwise_metrics.tsv"

    calls_df.to_csv(calls_file, sep="\t", index=False)
    pairwise_df.to_csv(pairwise_file, sep="\t", index=False)

    return calls_file, pairwise_file


def _summarize_assembly_metadata(
    metadata_index: MetadataIndex,
) -> dict[str, dict[str, str]]:
    """Aggregate optional annotation columns per assembly into compact strings.

    Parameters
    ----------
    metadata_index : MetadataIndex
        Indexed metadata table.

    Returns
    -------
    dict[str, dict[str, str]]
        Mapping from ``assembly_id`` to ``{column_name: joined_unique_values}``.
    """
    records = metadata_index.records
    if records.empty:
        return {}

    summary: dict[str, dict[str, str]] = {}
    for asm_id, group in records.groupby("assembly"):
        asm_dict: dict[str, str] = {}
        for col in _METADATA_ANNOTATION_COLS:
            if col not in group.columns:
                asm_dict[col] = ""
                continue
            vals = sorted(
                {
                    str(v).strip()
                    for v in group[col].dropna().tolist()
                    if str(v).strip() != ""
                }
            )
            asm_dict[col] = "|".join(vals)
        summary[str(asm_id)] = asm_dict

    return summary


def _describe_closest_neighbor_group(
    assembly: str,
    segments: tuple[str, ...],
    metadata_index: MetadataIndex,
    segment_matrices: dict[str, SegmentDistanceMatrix],
    meta_by_asm: dict[str, dict[str, str]],
    assembly_tip_indices: dict[str, np.ndarray],
    assembly_position: int | None,
) -> str:
    """Identify and format the closest other assembly in a representative segment.

    Parameters
    ----------
    assembly : str
        Query assembly identifier.
    segments : tuple[str, ...]
        Candidate segments (e.g., backbone or discordant segments).
    metadata_index : MetadataIndex
        Bidirectional assembly-to-tip index.
    segment_matrices : dict[str, SegmentDistanceMatrix]
        Precomputed tip-space patristic distance matrices keyed by segment.
    meta_by_asm : dict[str, dict[str, str]]
        Precomputed per-assembly metadata annotation dictionary.
    assembly_tip_indices : dict[str, np.ndarray]
        Per-segment tip index arrays from :func:`build_assembly_tip_indices`.
    assembly_position : int or None
        Index of ``assembly`` within ``metadata_index.assemblies``, excluded from
        the search so an assembly never matches itself.

    Returns
    -------
    str
        Compact summary string ``"segment:neighbor_asm(dist=...,genotype=...,host=...)"``
        or empty string if no neighbor can be resolved.
    """
    if not segments or not segment_matrices:
        return ""

    seg_map = metadata_index.assembly_to_tips.get(assembly, {})
    for seg in segments:
        mat = segment_matrices.get(seg)
        tip = seg_map.get(seg)
        if mat is None or tip is None or tip not in mat.tip_to_index:
            continue

        tip_idx = mat.tip_to_index[tip]
        tip_columns = assembly_tip_indices.get(seg)
        if tip_columns is None:
            continue

        # Gather this assembly's distance to every other assembly at once. The
        # previous Python loop over all assemblies made this stage quadratic:
        # 2m19s for 12,435 assemblies, and ~100x that at full scale.
        valid = tip_columns >= 0
        if assembly_position is not None and 0 <= assembly_position < valid.size:
            valid[assembly_position] = False
        if not valid.any():
            continue

        distances = np.full(tip_columns.size, np.inf, dtype=np.float64)
        distances[valid] = mat.matrix[tip_idx, tip_columns[valid]]

        # argmin returns the first minimum, matching the original scan's
        # strict "<" comparison over assemblies in index order.
        best_position = int(np.argmin(distances))
        best_dist = float(distances[best_position])
        if not np.isfinite(best_dist):
            continue
        best_asm = metadata_index.assemblies[best_position]

        n_meta = meta_by_asm.get(best_asm, {})
        tags = [f"dist={best_dist:.4f}"]
        for key in ("genotype", "ha_subtype", "na_subtype", "host", "country"):
            val = n_meta.get(key, "")
            if val:
                tags.append(f"{key}={val}")
        return f"{seg}:{best_asm}({','.join(tags)})"

    return ""