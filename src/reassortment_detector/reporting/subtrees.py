"""Pruned subtree export for visual tanglegram inspection of flagged assemblies."""

from __future__ import annotations

import re
import warnings
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from reassortment_detector.core.classifier import (
    STATUS_CANDIDATE,
    STATUS_REASSORTANT,
    AssemblyClassification,
)
from reassortment_detector.core.distances import ScreeningSummary, SegmentDistanceMatrix
from reassortment_detector.io.metadata import MetadataIndex
from reassortment_detector.io.trees import SegmentTrees
from reassortment_detector.parallel import (
    chunk_ranges,
    clear_worker_state,
    flatten,
    get_worker_state,
    map_tasks,
    set_worker_state,
)

_SAFE_FILENAME_PATTERN = re.compile(r"[^A-Za-z0-9._-]+")


@dataclass(frozen=True)
class ExportedSubtree:
    """Record describing one pruned Newick subtree written to disk.

    Parameters
    ----------
    assembly : str
        Flagged assembly identifier for which the subtree was extracted.
    segment : str
        Segment represented by the subtree.
    segment_role : str
        Role of the segment for this assembly: ``backbone`` or ``discordant``.
    target_tip : str
        Reconciled centroid tip label of ``assembly`` in ``segment``.
    tip_count : int
        Number of tips retained in the pruned subtree.
    newick_path : Path
        Filesystem path to the exported Newick file.
    """

    assembly: str
    segment: str
    segment_role: str
    target_tip: str
    tip_count: int
    newick_path: Path


def select_context_tips(
    assembly: str,
    segment: str,
    reference_segments: tuple[str, ...],
    metadata_index: MetadataIndex,
    segment_matrices: dict[str, SegmentDistanceMatrix],
    context_k: int = 10,
) -> set[str]:
    """Select local and cross-segment context tips for pruning a segment tree.

    Retains the flagged assembly's own tip, its ``context_k`` nearest tips in
    ``segment``, and the tips in ``segment`` corresponding to the ``context_k``
    nearest neighbor assemblies from ``reference_segments`` so that cross-clade
    jumps remain visible in tanglegram comparisons.

    Parameters
    ----------
    assembly : str
        Flagged assembly identifier.
    segment : str
        Segment whose tree is being pruned.
    reference_segments : tuple[str, ...]
        Additional segments (e.g., discordant or backbone segments) from which
        nearest neighbor assemblies are projected into ``segment``.
    metadata_index : MetadataIndex
        Bidirectional assembly-to-tip index.
    segment_matrices : dict[str, SegmentDistanceMatrix]
        Precomputed tip-space patristic distance matrices keyed by segment.
    context_k : int, optional
        Number of nearest neighbors to retain per context source (default is 10).

    Returns
    -------
    set[str]
        Set of reconciled tip labels present in ``segment`` to retain.
    """
    mat = segment_matrices.get(segment)
    asm_tips = metadata_index.assembly_to_tips.get(assembly, {})
    target_tip = asm_tips.get(segment)

    if mat is None or target_tip is None or target_tip not in mat.tip_to_index:
        return set()

    selected: set[str] = {target_tip}
    target_idx = mat.tip_to_index[target_tip]
    n_tips = len(mat.tip_labels)

    if n_tips > 1 and context_k > 0:
        row = mat.matrix[target_idx]
        order = np.argsort(row, kind="mergesort")
        for idx in order[: min(n_tips, context_k + 1)]:
            selected.add(mat.tip_labels[int(idx)])

    # Project nearest neighbor assemblies from reference segments into this segment
    for ref_seg in reference_segments:
        if ref_seg == segment:
            continue
        ref_mat = segment_matrices.get(ref_seg)
        ref_tip = asm_tips.get(ref_seg)
        if ref_mat is None or ref_tip is None or ref_tip not in ref_mat.tip_to_index:
            continue

        ref_idx = ref_mat.tip_to_index[ref_tip]
        ref_order = np.argsort(ref_mat.matrix[ref_idx], kind="mergesort")

        added_ref_assemblies = 0
        for idx in ref_order:
            neighbor_tip = ref_mat.tip_labels[int(idx)]
            neighbor_asms = metadata_index.tip_to_assemblies.get(ref_seg, {}).get(
                neighbor_tip, set()
            )
            for n_asm in sorted(neighbor_asms):
                if n_asm == assembly:
                    continue
                mapped_tip = metadata_index.assembly_to_tips.get(n_asm, {}).get(segment)
                if mapped_tip is not None and mapped_tip in mat.tip_to_index:
                    selected.add(mapped_tip)
                    added_ref_assemblies += 1
                    if added_ref_assemblies >= context_k:
                        break
            if added_ref_assemblies >= context_k:
                break

    return selected


def _export_assembly_subtrees(
    call: AssemblyClassification,
    out_path: Path,
    metadata_index: MetadataIndex,
    segment_trees: dict[str, SegmentTrees],
    screening_summary: ScreeningSummary,
    context_k: int,
) -> list[ExportedSubtree]:
    """Prune and write every subtree for one flagged assembly.

    Parameters
    ----------
    call : AssemblyClassification
        Classification record of the flagged assembly.
    out_path : Path
        Root directory for exported subtrees.
    metadata_index : MetadataIndex
        Bidirectional assembly-to-tip index.
    segment_trees : dict[str, SegmentTrees]
        Reconciled trees keyed by segment.
    screening_summary : ScreeningSummary
        Screening summary providing tip-space patristic matrices.
    context_k : int
        Number of nearest context tips retained per segment.

    Returns
    -------
    list[ExportedSubtree]
        Records describing the Newick files written for this assembly.
    """
    exported: list[ExportedSubtree] = []

    safe_asm = _sanitize_filename(call.assembly)
    asm_dir = out_path / safe_asm
    asm_dir.mkdir(parents=True, exist_ok=True)

    backbone_set = set(call.backbone_segments)
    discordant_set = set(call.discordant_segments)

    # Export all discordant segments plus up to one representative backbone segment
    # (or all mapped segments if backbone is empty in a symmetric tie)
    segments_to_export: list[str] = list(call.discordant_segments)
    if call.backbone_segments:
        segments_to_export.append(call.backbone_segments[0])
    elif not segments_to_export:
        segments_to_export = list(call.mapped_segments)

    ref_segments = tuple(dict.fromkeys(segments_to_export))

    for seg in dict.fromkeys(segments_to_export):
        seg_tree_obj = segment_trees.get(seg)
        target_tip = metadata_index.assembly_to_tips.get(call.assembly, {}).get(seg)
        if seg_tree_obj is None or target_tip is None:
            continue

        keep_tips = select_context_tips(
            assembly=call.assembly,
            segment=seg,
            reference_segments=ref_segments,
            metadata_index=metadata_index,
            segment_matrices=screening_summary.segment_matrices,
            context_k=context_k,
        )
        if len(keep_tips) < 3:
            continue

        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore",
                message=r"Deleting a node with label/attributes in suppress_unifurcations.*",
                category=UserWarning,
            )
            pruned_tree = seg_tree_obj.contree.extract_tree_with(keep_tips)
        role = (
            "discordant"
            if seg in discordant_set
            else ("backbone" if seg in backbone_set else "mapped")
        )
        safe_seg = _sanitize_filename(seg)
        nwk_file = asm_dir / f"{safe_asm}_{safe_seg}_{role}.nwk"
        pruned_tree.write_tree_newick(str(nwk_file))

        exported.append(
            ExportedSubtree(
                assembly=call.assembly,
                segment=seg,
                segment_role=role,
                target_tip=target_tip,
                tip_count=len(keep_tips),
                newick_path=nwk_file,
            )
        )

    return exported


def _export_subtrees_task(
    bounds: tuple[int, int],
) -> list[ExportedSubtree]:
    """Export subtrees for a slice of flagged assemblies in a worker process.

    Defined at module level so it can be dispatched to worker processes. Each
    worker writes its own assembly directories, so no output is shipped back
    beyond the manifest records.

    Parameters
    ----------
    bounds : tuple[int, int]
        Half-open ``(start, stop)`` range into the flagged assembly list.

    Returns
    -------
    list[ExportedSubtree]
        Records for the assemblies in that slice, in order.
    """
    state = get_worker_state("subtrees")
    start, stop = bounds
    records: list[ExportedSubtree] = []
    for call in state["flagged"][start:stop]:
        records.extend(
            _export_assembly_subtrees(
                call=call,
                out_path=state["out_path"],
                metadata_index=state["metadata_index"],
                segment_trees=state["segment_trees"],
                screening_summary=state["screening_summary"],
                context_k=state["context_k"],
            )
        )
    return records


def export_flagged_subtrees(
    output_dir: str | Path,
    classifications: list[AssemblyClassification],
    metadata_index: MetadataIndex,
    segment_trees: dict[str, SegmentTrees],
    screening_summary: ScreeningSummary,
    context_k: int = 10,
    include_candidates: bool = False,
    jobs: int = 1,
    progress: bool = False,
    stage_position: tuple[int, int] | None = None,
) -> tuple[list[ExportedSubtree], Path]:
    """Prune and export context subtrees for flagged assemblies as Newick files.

    Consensus trees in ``segment_trees`` are never mutated; pruning uses
    ``TreeSwift.extract_tree_with`` to generate independent induced subtrees.

    Parameters
    ----------
    output_dir : str or Path
        Base directory where pruned Newick files and ``subtree_manifest.tsv``
        will be written.
    classifications : list[AssemblyClassification]
        Assembly classification records.
    metadata_index : MetadataIndex
        Bidirectional assembly-to-tip index.
    segment_trees : dict[str, SegmentTrees]
        Reconciled consensus and bootstrap trees keyed by segment.
    screening_summary : ScreeningSummary
        Screening summary holding tip-space patristic distance matrices.
    context_k : int, optional
        Number of nearest context tips per segment (default is 10).
    include_candidates : bool, optional
        If ``True``, exports subtrees for both ``Reassortant (High Confidence)``
        and ``Candidate / Inconclusive`` assemblies (default is ``False``).
    jobs : int, optional
        Number of worker processes pruning and writing concurrently. Each
        assembly writes its own directory, so the work is independent
        (default is ``1``).
    progress : bool, optional
        Whether to render a live progress bar (default is ``False``).
    stage_position : tuple[int, int] or None, optional
        ``(stage_index, stage_count)`` prefix for the progress bar.

    Returns
    -------
    tuple[list[ExportedSubtree], Path]
        List of exported subtree records and path to ``subtree_manifest.tsv``.
    """
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    target_statuses = {STATUS_REASSORTANT}
    if include_candidates:
        target_statuses.add(STATUS_CANDIDATE)

    flagged = [call for call in classifications if call.status in target_statuses]

    chunks = chunk_ranges(len(flagged), jobs, min_chunk=64)
    set_worker_state(
        subtrees={
            "flagged": flagged,
            "out_path": out_path,
            "metadata_index": metadata_index,
            "segment_trees": segment_trees,
            "screening_summary": screening_summary,
            "context_k": context_k,
        }
    )
    try:
        exported: list[ExportedSubtree] = flatten(
            map_tasks(
                _export_subtrees_task,
                chunks,
                jobs=jobs,
                label="Exporting subtrees",
                progress=progress,
                stage_position=stage_position,
                detail_fn=lambda bounds: f"{bounds[0]}-{bounds[1]}",
            )
        )
    finally:
        clear_worker_state()

    manifest_path = out_path / "subtree_manifest.tsv"
    manifest_rows = [
        {
            "assembly_id": rec.assembly,
            "segment": rec.segment,
            "segment_role": rec.segment_role,
            "target_tip": rec.target_tip,
            "tip_count": rec.tip_count,
            "newick_path": str(rec.newick_path),
        }
        for rec in exported
    ]
    pd.DataFrame(
        manifest_rows,
        columns=[
            "assembly_id",
            "segment",
            "segment_role",
            "target_tip",
            "tip_count",
            "newick_path",
        ],
    ).to_csv(manifest_path, sep="\t", index=False)

    return exported, manifest_path


def _sanitize_filename(name: str) -> str:
    """Replace filesystem-unsafe characters in an identifier with underscores.

    Parameters
    ----------
    name : str
        Raw identifier string.

    Returns
    -------
    str
        Filesystem-safe filename stem.
    """
    return _SAFE_FILENAME_PATTERN.sub("_", name.strip())