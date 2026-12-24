"""Configuration dataclasses and YAML loader for the reassortment detector."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

#: Recognized strategies for resolving a tie between largest concordant groups.
BACKBONE_TIE_RULES: frozenset[str] = frozenset({"ambiguous", "support_mass"})


@dataclass(frozen=True)
class MetadataConfig:
    """Configuration for metadata ingestion and filtering.

    Parameters
    ----------
    delimiter : str
        Column delimiter used in the metadata table.
    min_segments_per_assembly : int
        Minimum number of mapped segments required to retain an assembly.
    min_sequence_length : int
        Optional minimum sequence length filter (0 disables filtering).
    impute_collection_date : bool
        Whether to fill a blank ``collection_date`` from the assembly's other
        segment rows when those agree. The date belongs to the isolate rather
        than to each segment, and the chronological baseline needs one per
        assembly. Imputed values are flagged in ``collection_date_imputed``.
    """

    delimiter: str = ";"
    min_segments_per_assembly: int = 2
    min_sequence_length: int = 0
    impute_collection_date: bool = True


@dataclass(frozen=True)
class ScreeningConfig:
    """Configuration for dual-metric patristic distance screening.

    Parameters
    ----------
    knn_k : int
        Number of nearest neighbors used to compute k-NN overlap.
    knn_overlap_threshold : float
        Jaccard overlap threshold below which an assembly pair is flagged. The
        default, 0.37, is the 95th percentile of ``knn_overlap`` under the
        within-stratum permutation control (2026-12-23), taken as the larger of
        the two measured segments (NS 0.317, MP 0.369) so that at least 95% of
        constructed chimeras are admitted on both.
    spearman_threshold : float
        Spearman rank correlation threshold below which an assembly pair is
        flagged. Only consulted when ``candidate_rule`` is ``knn_or_spearman``;
        ``spearman_flagged`` is reported either way.
    candidate_rule : str
        How the two flags combine into ``is_candidate``. ``knn_only`` (the
        default) screens on ``knn_overlap`` alone, because the permutation
        control found ``spearman_rho`` does not separate real from scrambled
        pairings (medians 0.686 vs 0.544) and, in a disjunction, admitted
        essentially every observation on its own. ``knn_or_spearman`` restores
        the pre-2026-12-24 disjunction and is needed to reproduce the result
        tables committed before that date.
    """

    knn_k: int = 10
    knn_overlap_threshold: float = 0.37
    spearman_threshold: float = 0.80
    candidate_rule: str = "knn_only"


@dataclass(frozen=True)
class StringencyProfile:
    """Phylogenetic support thresholds for a given stringency tier.

    Parameters
    ----------
    contree_collapse_threshold : float
        Minimum UFBoot support to retain a branch in the consensus tree.
    ufboot_split_threshold : float
        Minimum split frequency across bootstrap replicates to be considered supported.
    reassortant_min_ufboot : float
        Minimum fraction (percentage) of bootstrap pairs confirming incongruence
        for a high-confidence reassortant call.
    """

    contree_collapse_threshold: float
    ufboot_split_threshold: float
    reassortant_min_ufboot: float


@dataclass(frozen=True)
class PhylogenyConfig:
    """Configuration for phylogenetic incongruence confirmation.

    Parameters
    ----------
    active_profile : str
        Name of the active stringency profile (e.g., ``strict_99``, ``standard_95``,
        ``permissive_90``).
    profile : StringencyProfile
        Resolved threshold values for the active profile.
    min_patristic_divergence : float
        Minimum patristic distance required to exceed the >99% clustering noise floor.
    candidate_min_ufboot : float
        Lower UFBoot support bound for classifying an assembly as a candidate.
    backbone_tie_rule : str
        How to resolve a tie between the two largest concordant groups, where
        no group holds a majority. ``ambiguous`` (default) reports the
        partition as explicitly ambiguous and leaves the backbone empty.
        ``support_mass`` breaks the tie in favour of the tied group with the
        lower summed conflict support, i.e. the group whose membership the
        evidence disputes least.
    call_mixed_subtype_as_reassortant : bool
        Whether an assembly whose source annotation reports a mixed-subtype
        sample is called reassortant on that basis. Such a call carries the
        reason ``mixed_subtype_annotation``, so it stays distinguishable from
        one confirmed phylogenetically; a confirmed conflict keeps its own
        reason and takes precedence.
    """

    active_profile: str
    profile: StringencyProfile
    min_patristic_divergence: float = 0.015
    candidate_min_ufboot: float = 70.0
    backbone_tie_rule: str = "ambiguous"
    call_mixed_subtype_as_reassortant: bool = True

    def __post_init__(self) -> None:
        """Validate the configured backbone tie rule.

        Raises
        ------
        ValueError
            If ``backbone_tie_rule`` is not a recognized rule name.
        """
        if self.backbone_tie_rule not in BACKBONE_TIE_RULES:
            available = ", ".join(sorted(BACKBONE_TIE_RULES))
            raise ValueError(
                f"Unknown backbone_tie_rule '{self.backbone_tie_rule}'. "
                f"Available: {available}"
            )


@dataclass(frozen=True)
class PipelineConfig:
    """Top-level configuration container for the reassortment detection pipeline.

    Parameters
    ----------
    metadata : MetadataConfig
        Metadata ingestion settings.
    screening : ScreeningConfig
        Dual-metric (k-NN and Spearman) screening settings.
    phylogeny : PhylogenyConfig
        Phylogenetic support and classification settings.
    """

    metadata: MetadataConfig
    screening: ScreeningConfig
    phylogeny: PhylogenyConfig


def load_config(
    config_path: str | Path,
    profile_override: str | None = None,
) -> PipelineConfig:
    """Load and validate pipeline configuration from a YAML file.

    Parameters
    ----------
    config_path : str or Path
        Path to the YAML configuration file.
    profile_override : str, optional
        Optional stringency profile name to override ``phylogeny.active_profile``
        (e.g., ``strict_99``, ``standard_95``, or ``permissive_90``).

    Returns
    -------
    PipelineConfig
        Validated configuration object.

    Raises
    ------
    FileNotFoundError
        If ``config_path`` does not exist.
    ValueError
        If the requested stringency profile is not defined or thresholds are invalid.
    """
    path = Path(config_path)
    if not path.is_file():
        raise FileNotFoundError(f"Configuration file not found: {path}")

    with path.open("r", encoding="utf-8") as handle:
        raw: dict[str, Any] = yaml.safe_load(handle) or {}

    meta_raw = raw.get("metadata", {})
    metadata_cfg = MetadataConfig(
        delimiter=str(meta_raw.get("delimiter", ";")),
        min_segments_per_assembly=int(meta_raw.get("min_segments_per_assembly", 2)),
        min_sequence_length=int(meta_raw.get("min_sequence_length", 0)),
        impute_collection_date=bool(meta_raw.get("impute_collection_date", True)),
    )

    screen_raw = raw.get("screening", {})
    screening_cfg = ScreeningConfig(
        knn_k=int(screen_raw.get("knn_k", 10)),
        knn_overlap_threshold=float(screen_raw.get("knn_overlap_threshold", 0.37)),
        spearman_threshold=float(screen_raw.get("spearman_threshold", 0.80)),
        candidate_rule=str(screen_raw.get("candidate_rule", "knn_only")),
    )

    phylo_raw = raw.get("phylogeny", {})
    profiles_raw = phylo_raw.get("profiles", {})
    active_name = profile_override or str(phylo_raw.get("active_profile", "standard_95"))

    if active_name not in profiles_raw:
        available = ", ".join(sorted(profiles_raw.keys()))
        raise ValueError(
            f"Unknown stringency profile '{active_name}'. Available: {available}"
        )

    prof_data = profiles_raw[active_name]
    profile_cfg = StringencyProfile(
        contree_collapse_threshold=float(prof_data["contree_collapse_threshold"]),
        ufboot_split_threshold=float(prof_data["ufboot_split_threshold"]),
        reassortant_min_ufboot=float(prof_data["reassortant_min_ufboot"]),
    )

    phylogeny_cfg = PhylogenyConfig(
        active_profile=active_name,
        profile=profile_cfg,
        min_patristic_divergence=float(phylo_raw.get("min_patristic_divergence", 0.015)),
        candidate_min_ufboot=float(phylo_raw.get("candidate_min_ufboot", 70.0)),
        backbone_tie_rule=str(phylo_raw.get("backbone_tie_rule", "ambiguous")),
        call_mixed_subtype_as_reassortant=bool(
            phylo_raw.get("call_mixed_subtype_as_reassortant", True)
        ),
    )

    _validate_config(metadata_cfg, screening_cfg, phylogeny_cfg)

    return PipelineConfig(
        metadata=metadata_cfg,
        screening=screening_cfg,
        phylogeny=phylogeny_cfg,
    )


def _validate_config(
    metadata: MetadataConfig,
    screening: ScreeningConfig,
    phylogeny: PhylogenyConfig,
) -> None:
    """Validate numerical bounds of loaded configuration parameters.

    Parameters
    ----------
    metadata : MetadataConfig
        Metadata configuration to validate.
    screening : ScreeningConfig
        Screening configuration to validate.
    phylogeny : PhylogenyConfig
        Phylogeny configuration to validate.

    Raises
    ------
    ValueError
        If any parameter falls outside its valid domain.
    """
    if metadata.min_segments_per_assembly < 2:
        raise ValueError("min_segments_per_assembly must be at least 2.")
    if screening.knn_k < 1:
        raise ValueError("knn_k must be a positive integer.")
    if not (0.0 <= screening.knn_overlap_threshold <= 1.0):
        raise ValueError("knn_overlap_threshold must be between 0.0 and 1.0.")
    if not (-1.0 <= screening.spearman_threshold <= 1.0):
        raise ValueError("spearman_threshold must be between -1.0 and 1.0.")
    if screening.candidate_rule not in ("knn_only", "knn_or_spearman"):
        raise ValueError("candidate_rule must be 'knn_only' or 'knn_or_spearman'.")
    if phylogeny.min_patristic_divergence < 0.0:
        raise ValueError("min_patristic_divergence must be non-negative.")