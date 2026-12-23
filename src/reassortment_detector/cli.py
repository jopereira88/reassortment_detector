"""Command-line interface and end-to-end orchestration for reassortment detection."""

from __future__ import annotations

import argparse
import logging
import sys
from collections.abc import Sequence
from pathlib import Path

import pandas as pd

from reassortment_detector.config import (
    MetadataConfig,
    PhylogenyConfig,
    PipelineConfig,
    ScreeningConfig,
    StringencyProfile,
    load_config,
)
from reassortment_detector.core.classifier import (
    STATUS_CANDIDATE,
    STATUS_NON_REASSORTANT,
    STATUS_NOT_ANALYSED,
    STATUS_REASSORTANT,
    classify_all_assemblies,
)
from reassortment_detector.core.controls import (
    assembly_strata,
    permutation_null_quantiles,
    run_permutation_control,
    run_self_against_self_control,
)
from reassortment_detector.core.distances import (
    compute_patristic_matrix,
    run_dual_metric_screening,
)
from reassortment_detector.core.splits import confirm_bootstrap_splits
from reassortment_detector.core.windows import select_target_assemblies
from reassortment_detector.io.metadata import MetadataIndex, load_metadata
from reassortment_detector.io.trees import SegmentTrees, load_all_segment_trees
from reassortment_detector.parallel import resolve_job_count
from reassortment_detector.progress import PIPELINE_STAGES, ProgressBar, progress_enabled
from reassortment_detector.reporting.subtrees import export_flagged_subtrees
from reassortment_detector.reporting.tables import export_reassortment_reports

LOGGER = logging.getLogger("reassortment_detector")

_DEFAULT_PROFILES: dict[str, StringencyProfile] = {
    "strict_99": StringencyProfile(99.0, 99.0, 99.0),
    "standard_95": StringencyProfile(95.0, 95.0, 95.0),
    "permissive_90": StringencyProfile(90.0, 90.0, 90.0),
}


def build_parser() -> argparse.ArgumentParser:
    """Construct the command-line argument parser.

    Returns
    -------
    argparse.ArgumentParser
        Configured CLI argument parser.
    """
    parser = argparse.ArgumentParser(
        prog="reassortment-detector",
        description=(
            "Taxon-agnostic pipeline for inter-segmental reassortment detection "
            "from IQ-TREE 3 phylogenetic outputs (.contree/.treefile and .ufboot)."
        ),
    )
    parser.add_argument(
        "-m",
        "--metadata",
        type=Path,
        required=True,
        help="Path to semicolon-delimited sequence-to-assembly metadata table.",
    )
    parser.add_argument(
        "-t",
        "--trees-dir",
        type=Path,
        default=None,
        help=(
            "Directory containing per-segment IQ-TREE 3 files named "
            "<SEGMENT>.contree (or <SEGMENT>.treefile as fallback) and "
            "<SEGMENT>.ufboot."
        ),
    )
    parser.add_argument(
        "-s",
        "--segment-tree",
        action="append",
        default=None,
        metavar="SEGMENT=CONTREE,UFBOOT",
        help=(
            "Explicit tree file pair for a segment (repeatable). Overrides "
            "auto-discovered files from --trees-dir for the same segment."
        ),
    )
    parser.add_argument(
        "-o",
        "--output-dir",
        type=Path,
        required=True,
        help="Directory where TSV reports and pruned subtrees will be written.",
    )
    parser.add_argument(
        "-c",
        "--config",
        type=Path,
        default=None,
        help=(
            "Optional path to YAML configuration file. Uses built-in defaults "
            "if omitted."
        ),
    )
    parser.add_argument(
        "-p",
        "--profile",
        type=str,
        default=None,
        help=(
            "Stringency profile override (e.g., strict_99, standard_95, "
            "permissive_90)."
        ),
    )
    parser.add_argument(
        "--control-segment",
        type=str,
        default=None,
        metavar="SEGMENT",
        help=(
            "Run the self-against-self null control on SEGMENT instead of the "
            "normal pipeline: its bootstrap replicates are split into two "
            "halves treated as two pseudo-segments. Both describe the same "
            "history, so every conflict reported is a false positive and the "
            "output is an empirical error rate by support threshold."
        ),
    )
    parser.add_argument(
        "--permute-segment",
        type=str,
        action="append",
        default=None,
        metavar="SEGMENT",
        help=(
            "Run the permutation null control on SEGMENT instead of the normal "
            "pipeline: its assembly-to-tip mapping is shuffled within strata "
            "(collection window x HA subtype) while every other segment keeps "
            "its true mapping, so every discordance reported between SEGMENT "
            "and another is a false positive. Repeatable; the trees are loaded "
            "once for all of them. Unlike --control-segment this leaves the two "
            "compared trees different, so it also measures the screening "
            "metrics."
        ),
    )
    parser.add_argument(
        "--permute-seed",
        type=int,
        action="append",
        default=None,
        metavar="SEED",
        help=(
            "Seed for --permute-segment (repeatable; default: 20251215). Each "
            "seed is an independent shuffle of every permuted segment, which is "
            "what gives the null a range rather than a single draw."
        ),
    )
    parser.add_argument(
        "--permute-global",
        action="store_true",
        help=(
            "Shuffle across the whole analysed set rather than within strata. "
            "Looser: it admits pairings no sampling could produce, such as a "
            "1934 genome against a 2020 tip, so the null it gives is easier to "
            "beat and any threshold read off it is correspondingly lax."
        ),
    )
    parser.add_argument(
        "--since",
        type=int,
        default=None,
        metavar="YEAR",
        help=(
            "Only classify assemblies collected in or after YEAR. Restricts "
            "the assemblies being called, never the earlier population they "
            "are compared against."
        ),
    )
    parser.add_argument(
        "--until",
        type=int,
        default=None,
        metavar="YEAR",
        help="Only classify assemblies collected in or before YEAR.",
    )
    parser.add_argument(
        "--skip-subtrees",
        action="store_true",
        help="Disable pruned Newick subtree export for flagged assemblies.",
    )
    parser.add_argument(
        "--context-k",
        type=int,
        default=10,
        help="Number of nearest context tips to retain per segment in pruned subtrees.",
    )
    parser.add_argument(
        "--include-candidates",
        action="store_true",
        help=(
            "Also export pruned subtrees for 'Candidate / Inconclusive' "
            "assemblies in addition to high-confidence reassortants."
        ),
    )
    parser.add_argument(
        "-j",
        "--jobs",
        type=int,
        default=1,
        help=(
            "Number of worker processes for the parallel stages (tree loading, "
            "patristic matrices, segment-pair screening, bootstrap conflicts). "
            "0 uses every detected CPU, negative values leave that many free "
            "(default: 1)."
        ),
    )
    progress_group = parser.add_mutually_exclusive_group()
    progress_group.add_argument(
        "--progress",
        dest="progress",
        action="store_true",
        default=None,
        help="Force progress bars on, even when stderr is not a terminal.",
    )
    progress_group.add_argument(
        "--no-progress",
        dest="progress",
        action="store_false",
        default=None,
        help=(
            "Disable progress bars. Stage completions are still logged, which "
            "is the default when stderr is redirected to a file."
        ),
    )
    parser.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        help="Enable verbose debug logging.",
    )
    return parser


def resolve_pipeline_config(
    config_path: Path | None,
    profile_override: str | None,
) -> PipelineConfig:
    """Load pipeline configuration from YAML or construct built-in defaults.

    Parameters
    ----------
    config_path : Path or None
        Optional path to a YAML configuration file.
    profile_override : str or None
        Optional stringency profile name overriding the active profile.

    Returns
    -------
    PipelineConfig
        Validated pipeline configuration object.

    Raises
    ------
    ValueError
        If ``profile_override`` is not a recognized profile name.
    """
    if config_path is not None:
        return load_config(config_path, profile_override=profile_override)

    active_name = profile_override or "standard_95"
    if active_name not in _DEFAULT_PROFILES:
        available = ", ".join(sorted(_DEFAULT_PROFILES.keys()))
        raise ValueError(
            f"Unknown built-in stringency profile '{active_name}'. "
            f"Available: {available}"
        )

    return PipelineConfig(
        metadata=MetadataConfig(),
        screening=ScreeningConfig(),
        phylogeny=PhylogenyConfig(
            active_profile=active_name,
            profile=_DEFAULT_PROFILES[active_name],
        ),
    )


def resolve_tree_paths(
    trees_dir: Path | None,
    explicit_trees: list[str] | None,
    expected_segments: tuple[str, ...],
) -> dict[str, tuple[Path, Path]]:
    """Discover and validate per-segment ``(tree, .ufboot)`` file pairs.

    For each expected segment in ``trees_dir``, prefers ``<SEGMENT>.contree``
    and automatically falls back to ``<SEGMENT>.treefile`` when no consensus
    tree file is present.

    Parameters
    ----------
    trees_dir : Path or None
        Optional directory containing ``<SEGMENT>.contree`` (or
        ``<SEGMENT>.treefile``) and ``<SEGMENT>.ufboot`` files.
    explicit_trees : list[str] or None
        Optional list of ``SEGMENT=CONTREE,UFBOOT`` specifications.
    expected_segments : tuple[str, ...]
        Segment names present in the filtered metadata index.

    Returns
    -------
    dict[str, tuple[Path, Path]]
        Mapping from segment name to ``(primary_tree_path, ufboot_path)``.

    Raises
    ------
    FileNotFoundError
        If ``trees_dir`` is provided but does not exist.
    ValueError
        If an explicit specification is malformed or fewer than 2 segments
        have complete tree pairs.
    """
    tree_paths: dict[str, tuple[Path, Path]] = {}

    if trees_dir is not None:
        if not trees_dir.is_dir():
            raise FileNotFoundError(f"Trees directory not found: {trees_dir}")
        for segment in expected_segments:
            contree = trees_dir / f"{segment}.contree"
            treefile = trees_dir / f"{segment}.treefile"
            ufboot = trees_dir / f"{segment}.ufboot"

            if not ufboot.is_file():
                continue

            if contree.is_file():
                tree_paths[segment] = (contree, ufboot)
            elif treefile.is_file():
                LOGGER.info(
                    "Segment '%s': .contree not found; falling back to %s",
                    segment,
                    treefile.name,
                )
                tree_paths[segment] = (treefile, ufboot)

    if explicit_trees:
        for spec in explicit_trees:
            segment, contree, ufboot = _parse_segment_tree_spec(spec)
            tree_paths[segment] = (contree, ufboot)

    if len(tree_paths) < 2:
        raise ValueError(
            f"At least 2 segments with both .contree/.treefile and .ufboot "
            f"files are required; found {len(tree_paths)}."
        )

    return tree_paths


def run_pipeline(
    metadata_path: Path,
    output_dir: Path,
    trees_dir: Path | None = None,
    explicit_trees: list[str] | None = None,
    config_path: Path | None = None,
    profile_override: str | None = None,
    skip_subtrees: bool = False,
    context_k: int = 10,
    include_candidates: bool = False,
    jobs: int = 1,
    progress: bool | None = None,
    control_segment: str | None = None,
    permute_segments: Sequence[str] | None = None,
    permute_seeds: Sequence[int] | None = None,
    permute_global: bool = False,
    since: int | None = None,
    until: int | None = None,
) -> dict[str, object]:
    """Execute the full reassortment detection workflow end-to-end.

    Parameters
    ----------
    metadata_path : Path
        Path to the delimited metadata table.
    output_dir : Path
        Destination directory for reports and subtrees.
    trees_dir : Path, optional
        Directory containing ``<SEGMENT>.contree`` (or ``.treefile``) and
        ``<SEGMENT>.ufboot``.
    explicit_trees : list[str], optional
        Explicit ``SEGMENT=CONTREE,UFBOOT`` overrides.
    config_path : Path, optional
        Path to YAML configuration file.
    profile_override : str, optional
        Optional stringency profile override (``strict_99``, ``standard_95``,
        or ``permissive_90``).
    skip_subtrees : bool, optional
        If ``True``, skips pruned subtree export (default is ``False``).
    context_k : int, optional
        Number of nearest context tips retained per segment in pruned subtrees.
    include_candidates : bool, optional
        If ``True``, exports subtrees for candidate assemblies as well.
    jobs : int, optional
        Number of worker processes for the parallel stages (default is ``1``).
    progress : bool or None, optional
        Force progress bars on or off. ``None`` auto-detects a terminal.
    control_segment : str or None, optional
        Run the self-against-self null control on this segment instead of the
        normal pipeline.
    permute_segments : Sequence[str] or None, optional
        Run the permutation null control on these segments instead of the
        normal pipeline, loading the trees once for all of them.
    permute_seeds : Sequence[int] or None, optional
        Seeds for the permutation control; each is an independent shuffle of
        every permuted segment. Defaults to a single seed.
    permute_global : bool, optional
        Shuffle across the whole set rather than within strata.
    since : int or None, optional
        Earliest collection year to classify, inclusive.
    until : int or None, optional
        Latest collection year to classify, inclusive.

    Returns
    -------
    dict[str, object]
        Summary dictionary containing output file paths and call counts.
    """
    n_jobs = resolve_job_count(jobs)
    show_progress = progress_enabled(progress)
    n_stages = len(PIPELINE_STAGES)

    pipeline_cfg = resolve_pipeline_config(config_path, profile_override)
    LOGGER.info(
        "Loaded configuration (profile=%s, ufboot_min=%.1f%%, min_div=%.4f)",
        pipeline_cfg.phylogeny.active_profile,
        pipeline_cfg.phylogeny.profile.reassortant_min_ufboot,
        pipeline_cfg.phylogeny.min_patristic_divergence,
    )

    if n_jobs > 1:
        LOGGER.info("Parallel stages will use %d worker processes", n_jobs)

    with ProgressBar(
        total=1,
        label="Reading metadata",
        enabled=show_progress,
        stage_position=(1, n_stages),
    ) as bar:
        metadata_index = load_metadata(metadata_path, config=pipeline_cfg.metadata)
        bar.update(1, detail=metadata_path.name)
    LOGGER.info(
        "Indexed %d assemblies across %d segments (%s)",
        len(metadata_index.assemblies),
        len(metadata_index.segments),
        ", ".join(metadata_index.segments),
    )

    tree_paths = resolve_tree_paths(
        trees_dir=trees_dir,
        explicit_trees=explicit_trees,
        expected_segments=metadata_index.segments,
    )
    segment_trees = load_all_segment_trees(
        tree_paths=tree_paths,
        metadata_index=metadata_index,
        phylogeny_config=pipeline_cfg.phylogeny,
        jobs=n_jobs,
        progress=show_progress,
        stage_position=(2, n_stages),
    )
    LOGGER.info("Loaded and reconciled trees for %d segments", len(segment_trees))

    target_assemblies: tuple[str, ...] | None = None
    if since is not None or until is not None:
        target_assemblies = select_target_assemblies(
            metadata_index, since=since, until=until
        )
        LOGGER.info(
            "Target window %s-%s selects %d of %d assemblies for classification "
            "(earlier assemblies are retained as reference population)",
            since if since is not None else "start",
            until if until is not None else "present",
            len(target_assemblies),
            len(metadata_index.assemblies),
        )

    if permute_segments:
        if since is not None or until is not None:
            LOGGER.warning(
                "--since/--until do not restrict the permutation control; the "
                "shuffle covers every assembly mapping the permuted segment"
            )
        return _run_permutation_control(
            segments=permute_segments,
            seeds=permute_seeds or (20251215,),
            segment_trees=segment_trees,
            metadata_index=metadata_index,
            phylogeny_config=pipeline_cfg.phylogeny,
            screening_config=pipeline_cfg.screening,
            output_dir=output_dir,
            global_shuffle=permute_global,
            jobs=n_jobs,
            progress=show_progress,
        )

    if control_segment is not None:
        if control_segment not in segment_trees:
            available = ", ".join(sorted(segment_trees))
            raise ValueError(
                f"Segment '{control_segment}' has no loaded trees. Available: {available}"
            )
        return _run_null_control(
            source=segment_trees[control_segment],
            metadata_index=metadata_index,
            phylogeny_config=pipeline_cfg.phylogeny,
            output_dir=output_dir,
            assemblies=target_assemblies,
            jobs=n_jobs,
            progress=show_progress,
        )

    screening_summary = run_dual_metric_screening(
        metadata_index=metadata_index,
        segment_trees=segment_trees,
        screening_config=pipeline_cfg.screening,
        jobs=n_jobs,
        progress=show_progress,
        stage_position=(3, n_stages),
    )
    LOGGER.info(
        "Dual-metric screening flagged %d candidate assemblies (%d segment pairs)",
        len(screening_summary.candidate_assemblies),
        len(screening_summary.candidate_pairs),
    )

    split_summary = confirm_bootstrap_splits(
        metadata_index=metadata_index,
        segment_trees=segment_trees,
        phylogeny_config=pipeline_cfg.phylogeny,
        screening_summary=screening_summary,
        jobs=n_jobs,
        progress=show_progress,
        stage_position=(4, n_stages),
    )
    LOGGER.info(
        "Bootstrap confirmation identified %d supported and %d candidate pair conflicts",
        len(split_summary.confirmed_pairs),
        len(split_summary.candidate_pairs),
    )

    classifications, _ = classify_all_assemblies(
        metadata_index=metadata_index,
        screening_summary=screening_summary,
        split_summary=split_summary,
        phylogeny_config=pipeline_cfg.phylogeny,
        analysed_segments=tuple(segment_trees.keys()),
        target_assemblies=target_assemblies,
        progress=show_progress,
        stage_position=(5, n_stages),
    )

    calls_file, pairwise_file = export_reassortment_reports(
        output_dir=output_dir,
        classifications=classifications,
        metadata_index=metadata_index,
        screening_summary=screening_summary,
        split_summary=split_summary,
        jobs=n_jobs,
        progress=show_progress,
        stage_position=(6, n_stages),
    )

    manifest_file: Path | None = None
    exported_subtrees_count = 0
    if not skip_subtrees:
        exported, manifest_file = export_flagged_subtrees(
            output_dir=output_dir / "subtrees",
            classifications=classifications,
            metadata_index=metadata_index,
            segment_trees=segment_trees,
            screening_summary=screening_summary,
            context_k=context_k,
            include_candidates=include_candidates,
            jobs=n_jobs,
            progress=show_progress,
            stage_position=(7, n_stages),
        )
        exported_subtrees_count = len(exported)

    n_reassortant = sum(1 for c in classifications if c.status == STATUS_REASSORTANT)
    n_candidate = sum(1 for c in classifications if c.status == STATUS_CANDIDATE)
    n_non_reassortant = sum(
        1 for c in classifications if c.status == STATUS_NON_REASSORTANT
    )
    n_not_analysed = sum(1 for c in classifications if c.status == STATUS_NOT_ANALYSED)

    LOGGER.info(
        "Classification complete: %d Reassortant, %d Candidate, "
        "%d Non-Reassortant, %d Not Analysed",
        n_reassortant,
        n_candidate,
        n_non_reassortant,
        n_not_analysed,
    )
    LOGGER.info("Reports written to: %s", output_dir)

    return {
        "calls_file": calls_file,
        "pairwise_file": pairwise_file,
        "manifest_file": manifest_file,
        "exported_subtrees_count": exported_subtrees_count,
        "reassortant_count": n_reassortant,
        "candidate_count": n_candidate,
        "non_reassortant_count": n_non_reassortant,
        "not_analysed_count": n_not_analysed,
    }


def _run_null_control(
    source: SegmentTrees,
    metadata_index: MetadataIndex,
    phylogeny_config: PhylogenyConfig,
    output_dir: Path,
    assemblies: tuple[str, ...] | None,
    jobs: int,
    progress: bool,
) -> dict[str, object]:
    """Run the self-against-self control and write its error-rate table.

    Parameters
    ----------
    source : SegmentTrees
        Loaded trees for the segment used as its own control.
    metadata_index : MetadataIndex
        Indexed metadata.
    phylogeny_config : PhylogenyConfig
        Active stringency profile.
    output_dir : Path
        Destination directory for the control report.
    assemblies : tuple[str, ...] or None
        Target-window restriction, if any.
    jobs : int
        Worker processes for the split stage.
    progress : bool
        Whether to render progress bars.

    Returns
    -------
    dict[str, object]
        Summary containing the report path and the measured error rates.
    """
    result = run_self_against_self_control(
        source=source,
        metadata_index=metadata_index,
        phylogeny_config=phylogeny_config,
        assemblies=assemblies,
        jobs=jobs,
        progress=progress,
        stage_position=(1, 1),
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    report = output_dir / f"null_control_{result.segment}.tsv"
    result.fpr_table.to_csv(report, sep="\t", index=False)

    LOGGER.info(
        "Null control on %s: %d replicates split into two halves, "
        "%d assemblies evaluated, %d conflicts reported (all false positives)",
        result.segment,
        result.n_replicates,
        result.n_assemblies,
        len(result.conflicts),
    )
    for row in result.fpr_table.itertuples(index=False):
        LOGGER.info(
            "  UFBoot >= %5.1f: %7d false positives, FPR %7.4f%%",
            row.ufboot_threshold,
            row.false_positives,
            100.0 * row.fpr,
        )

    return {
        "control_segment": result.segment,
        "control_report": report,
        "n_replicates": result.n_replicates,
        "n_assemblies": result.n_assemblies,
        "false_positive_count": len(result.conflicts),
        "fpr_table": result.fpr_table,
    }


def _run_permutation_control(
    segments: Sequence[str],
    seeds: Sequence[int],
    segment_trees: dict[str, SegmentTrees],
    metadata_index: MetadataIndex,
    phylogeny_config: PhylogenyConfig,
    screening_config: ScreeningConfig,
    output_dir: Path,
    global_shuffle: bool,
    jobs: int,
    progress: bool,
) -> dict[str, object]:
    """Run the permutation control over each segment and seed, and write it out.

    Three tables, because the run answers three separate questions: whether the
    pipeline fabricates calls (``permutation_fpr.tsv``), what the screening
    metrics look like when the pairing is destroyed
    (``permutation_null_quantiles.tsv``, the input to section 4 step 2c), and
    whether the shuffle moved the data at all
    (``permutation_diagnostics.tsv``). The per-assembly null observations go to
    one table per run so a later calibration need not rerun anything.

    Parameters
    ----------
    segments : Sequence[str]
        Segments whose mapping is shuffled, one run each.
    seeds : Sequence[int]
        Seeds, one run per segment and seed.
    segment_trees : dict[str, SegmentTrees]
        Loaded trees for every segment.
    metadata_index : MetadataIndex
        Indexed metadata, left unmodified.
    phylogeny_config : PhylogenyConfig
        Active stringency profile.
    screening_config : ScreeningConfig
        Screening thresholds.
    output_dir : Path
        Destination directory for the control tables.
    global_shuffle : bool
        Shuffle across the whole set rather than within strata.
    jobs : int
        Worker processes for the screening and split stages.
    progress : bool
        Whether to render progress bars.

    Returns
    -------
    dict[str, object]
        Summary containing the written paths and the measured false-positive
        counts per run.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    strata: dict[str, str] | None
    if global_shuffle:
        strata = {assembly: "ALL" for assembly in metadata_index.assemblies}
        LOGGER.warning(
            "Shuffling globally: the null will include pairings no sampling "
            "could produce, so thresholds read off it are lax"
        )
    else:
        strata = assembly_strata(metadata_index)
        LOGGER.info(
            "Permutation strata: %d distinct collection-window x HA-subtype "
            "labels over %d assemblies",
            len(set(strata.values())),
            len(strata),
        )

    # Tip-space patristic matrices depend on the trees alone, never on the
    # mapping, so one set serves every segment and seed.
    segment_matrices = {
        segment: compute_patristic_matrix(trees)
        for segment, trees in sorted(segment_trees.items())
    }

    fpr_rows: list[pd.DataFrame] = []
    quantile_rows: list[pd.DataFrame] = []
    diagnostics_rows: list[dict[str, object]] = []
    null_tables: list[Path] = []
    total_false_positives = 0

    for segment in segments:
        for seed in seeds:
            result = run_permutation_control(
                segment=segment,
                segment_trees=segment_trees,
                metadata_index=metadata_index,
                phylogeny_config=phylogeny_config,
                screening_config=screening_config,
                seed=seed,
                strata=strata,
                segment_matrices=segment_matrices,
                jobs=jobs,
                progress=progress,
            )

            table = result.fpr_table.copy()
            table.insert(0, "seed", result.seed)
            table.insert(0, "segment", result.segment)
            fpr_rows.append(table)
            quantile_rows.append(permutation_null_quantiles(result))

            diag = result.diagnostics
            diagnostics_rows.append(
                {
                    "segment": diag.segment,
                    "seed": diag.seed,
                    "shuffle": "global" if global_shuffle else "within_stratum",
                    "pairs": len(result.pairs),
                    "n_assemblies": diag.n_assemblies,
                    "n_strata": diag.n_strata,
                    "n_movable_strata": diag.n_movable_strata,
                    "n_displaced": diag.n_displaced,
                    "displaced_fraction": diag.displaced_fraction,
                    "n_screening_observations": len(result.screening_results),
                    "n_candidates": result.n_candidates,
                    "n_conflicts": len(result.conflicts),
                }
            )

            null_table = output_dir / f"permutation_null_{segment}_seed{seed}.tsv"
            pd.DataFrame(
                [
                    {
                        "assembly": r.assembly,
                        "segment_i": r.segment_i,
                        "segment_j": r.segment_j,
                        "knn_overlap": r.knn_overlap,
                        "spearman_rho": r.spearman_rho,
                        "patristic_divergence": r.patristic_divergence,
                        "is_candidate": r.is_candidate,
                    }
                    for r in result.screening_results
                ]
            ).to_csv(null_table, sep="\t", index=False)
            null_tables.append(null_table)

            total_false_positives += len(result.conflicts)
            LOGGER.info(
                "Permutation control %s seed %d: %d screening observations, "
                "%d assemblies flagged, %d conflicts reported (all false positives)",
                segment,
                seed,
                len(result.screening_results),
                result.n_candidates,
                len(result.conflicts),
            )

    fpr_path = output_dir / "permutation_fpr.tsv"
    quantiles_path = output_dir / "permutation_null_quantiles.tsv"
    diagnostics_path = output_dir / "permutation_diagnostics.tsv"
    pd.concat(fpr_rows, ignore_index=True).to_csv(fpr_path, sep="\t", index=False)
    pd.concat(quantile_rows, ignore_index=True).to_csv(
        quantiles_path, sep="\t", index=False
    )
    pd.DataFrame(diagnostics_rows).to_csv(diagnostics_path, sep="\t", index=False)

    LOGGER.info(
        "Permutation control complete: %d runs, %d false positives in total; "
        "tables in %s",
        len(diagnostics_rows),
        total_false_positives,
        output_dir,
    )

    return {
        "permutation_segments": tuple(segments),
        "permutation_seeds": tuple(seeds),
        "fpr_table": fpr_path,
        "quantiles_table": quantiles_path,
        "diagnostics_table": diagnostics_path,
        "null_tables": tuple(null_tables),
        "false_positive_count": total_false_positives,
    }


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point for ``reassortment-detector``.

    Parameters
    ----------
    argv : Sequence[str], optional
        Command-line arguments. Defaults to ``sys.argv[1:]``.

    Returns
    -------
    int
        Process exit code (``0`` on success, ``1`` on failure).
    """
    parser = build_parser()
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(levelname)s: %(message)s",
    )

    if args.trees_dir is None and not args.segment_tree:
        parser.error("Provide --trees-dir and/or at least two --segment-tree options.")

    try:
        run_pipeline(
            metadata_path=args.metadata,
            output_dir=args.output_dir,
            trees_dir=args.trees_dir,
            explicit_trees=args.segment_tree,
            config_path=args.config,
            profile_override=args.profile,
            skip_subtrees=args.skip_subtrees,
            context_k=args.context_k,
            include_candidates=args.include_candidates,
            jobs=args.jobs,
            progress=args.progress,
            control_segment=args.control_segment,
            permute_segments=args.permute_segment,
            permute_seeds=args.permute_seed,
            permute_global=args.permute_global,
            since=args.since,
            until=args.until,
        )
    except (FileNotFoundError, ValueError) as exc:
        LOGGER.error("%s", exc)
        return 1

    return 0


def _parse_segment_tree_spec(spec: str) -> tuple[str, Path, Path]:
    """Parse a ``SEGMENT=CONTREE,UFBOOT`` CLI option string.

    Parameters
    ----------
    spec : str
        Raw option string.

    Returns
    -------
    tuple[str, Path, Path]
        Parsed ``(segment, contree_path, ufboot_path)``.

    Raises
    ------
    ValueError
        If ``spec`` does not match ``SEGMENT=CONTREE,UFBOOT``.
    """
    if "=" not in spec:
        raise ValueError(
            f"Invalid --segment-tree format '{spec}'. Expected SEGMENT=CONTREE,UFBOOT."
        )
    segment_part, files_part = spec.split("=", 1)
    segment = segment_part.strip()
    file_tokens = [tok.strip() for tok in files_part.split(",")]
    if not segment or len(file_tokens) != 2 or not all(file_tokens):
        raise ValueError(
            f"Invalid --segment-tree format '{spec}'. Expected SEGMENT=CONTREE,UFBOOT."
        )
    return segment, Path(file_tokens[0]), Path(file_tokens[1])


if __name__ == "__main__":
    sys.exit(main())