"""Phylogenetic tree ingestion, tip reconciliation, and branch collapsing."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import treeswift

from reassortment_detector.config import PhylogenyConfig
from reassortment_detector.io.forest import (
    BootstrapForest,
    build_forest_from_trees,
    load_forest,
)
from reassortment_detector.io.metadata import MetadataIndex
from reassortment_detector.parallel import (
    clear_worker_state,
    get_worker_state,
    map_tasks,
    set_worker_state,
)

_IQTREE_SANITIZE_PATTERN = re.compile(r"[\s:;,\(\)\[\]'\"]")


@dataclass(frozen=True)
class SegmentTrees:
    """Container holding reconciled consensus and bootstrap trees for one segment.

    Parameters
    ----------
    segment : str
        Viral segment identifier (e.g., ``PB2``, ``HA``).
    contree : treeswift.Tree
        Consensus tree with reconciled tip labels and low-support internal
        branches optionally collapsed into polytomies.
    forest : BootstrapForest
        Postorder-encoded ultrafast bootstrap replicates. This compact encoding
        replaces the parsed replicate trees, which are two orders of magnitude
        larger in memory for realistic datasets.
    ufboot_trees : list[treeswift.Tree]
        Parsed bootstrap replicate trees, retained only when
        ``keep_bootstrap_trees`` is requested; otherwise an empty list.
    tip_labels : tuple[str, ...]
        Sorted tuple of reconciled tip labels present in the consensus tree.
    tip_name_map : dict[str, str]
        Mapping from raw Newick tip labels to reconciled metadata centroid IDs.
    unmatched_metadata_tips : tuple[str, ...]
        Metadata centroid IDs for this segment not found in the tree.
    """

    segment: str
    contree: treeswift.Tree
    forest: BootstrapForest
    ufboot_trees: list[treeswift.Tree]
    tip_labels: tuple[str, ...]
    tip_name_map: dict[str, str]
    unmatched_metadata_tips: tuple[str, ...]


def sanitize_iqtree_label(label: str) -> str:
    """Apply IQ-TREE character sanitization rules to a sequence identifier.

    IQ-TREE replaces whitespace and Newick-reserved punctuation characters
    with underscores when writing output trees.

    Parameters
    ----------
    label : str
        Original centroid identifier from metadata.

    Returns
    -------
    str
        Sanitized identifier matching IQ-TREE Newick output conventions.
    """
    return _IQTREE_SANITIZE_PATTERN.sub("_", label.strip())


def load_segment_trees(
    segment: str,
    contree_path: str | Path,
    ufboot_path: str | Path,
    expected_centroids: set[str] | frozenset[str],
    collapse_threshold: float = 95.0,
    keep_bootstrap_trees: bool = False,
) -> SegmentTrees:
    """Load, reconcile, and preprocess .contree and .ufboot files for a segment.

    Parameters
    ----------
    segment : str
        Segment name.
    contree_path : str or Path
        Path to the IQ-TREE 3 ``.contree`` consensus tree file.
    ufboot_path : str or Path
        Path to the IQ-TREE 3 ``.ufboot`` bootstrap replicates file.
    expected_centroids : set[str] or frozenset[str]
        Set of centroid IDs present in the metadata for this segment.
    collapse_threshold : float, optional
        Minimum UFBoot support required to retain an internal branch in the
        consensus tree. Branches below this threshold are collapsed into
        polytomies (default is 95.0).
    keep_bootstrap_trees : bool, optional
        If ``True``, also retains the parsed bootstrap replicate trees in
        ``SegmentTrees.ufboot_trees``. Off by default: the analysis reads only
        the compact encoded forest, and keeping the parsed trees costs orders of
        magnitude more memory (default is ``False``).

    Returns
    -------
    SegmentTrees
        Reconciled consensus and bootstrap trees with tip metadata.

    Raises
    ------
    FileNotFoundError
        If either ``contree_path`` or ``ufboot_path`` does not exist.
    ValueError
        If tree files are empty or bootstrap replicates have inconsistent taxa.
    """
    c_path = Path(contree_path)
    u_path = Path(ufboot_path)

    if not c_path.is_file():
        raise FileNotFoundError(f"Consensus tree file not found: {c_path}")
    if not u_path.is_file():
        raise FileNotFoundError(f"Bootstrap tree file not found: {u_path}")

    contree = _read_single_tree(c_path)

    tip_name_map, unmatched = _reconcile_tree_tips(
        contree=contree,
        expected_centroids=expected_centroids,
    )

    collapse_low_support_branches(contree, threshold=collapse_threshold)

    tip_labels = tuple(
        sorted(
            str(leaf.label)
            for leaf in contree.traverse_leaves()
            if leaf.label is not None
        )
    )

    ufboot_trees: list[treeswift.Tree] = []
    if keep_bootstrap_trees:
        ufboot_trees = _read_tree_list(u_path)
        if not ufboot_trees:
            raise ValueError(f"No bootstrap trees found in file: {u_path}")
        _relabel_tree_tips(ufboot_trees, tip_name_map)
        forest = build_forest_from_trees(
            segment=segment,
            trees=ufboot_trees,
            tip_labels=tip_labels,
        )
    else:
        forest = load_forest(
            segment=segment,
            ufboot_path=u_path,
            tip_labels=tip_labels,
            tip_name_map=tip_name_map,
        )

    return SegmentTrees(
        segment=segment,
        contree=contree,
        forest=forest,
        ufboot_trees=ufboot_trees,
        tip_labels=tip_labels,
        tip_name_map=tip_name_map,
        unmatched_metadata_tips=unmatched,
    )


def _load_one_forest(
    task: tuple[str, str],
) -> BootstrapForest:
    """Stream and encode one segment's bootstrap replicates in a worker process.

    Defined at module level so it can be dispatched to worker processes. The
    consensus tree, reconciled tip labels, and tip name map are read from state
    inherited at fork time, so only the compact forest crosses process
    boundaries.

    Parameters
    ----------
    task : tuple[str, str]
        ``(segment, ufboot_path)``.

    Returns
    -------
    BootstrapForest
        Encoded bootstrap forest for the segment.
    """
    segment, ufboot_path = task
    consensus = get_worker_state("consensus")[segment]
    return load_forest(
        segment=segment,
        ufboot_path=ufboot_path,
        tip_labels=consensus[0],
        tip_name_map=consensus[1],
    )


def load_all_segment_trees(
    tree_paths: dict[str, tuple[str | Path, str | Path]],
    metadata_index: MetadataIndex,
    phylogeny_config: PhylogenyConfig,
    jobs: int = 1,
    progress: bool = False,
    stage_position: tuple[int, int] | None = None,
    keep_bootstrap_trees: bool = False,
) -> dict[str, SegmentTrees]:
    """Load consensus and bootstrap trees for all configured segments.

    Parameters
    ----------
    tree_paths : dict[str, tuple[str or Path, str or Path]]
        Mapping from ``segment`` to ``(contree_path, ufboot_path)``.
    metadata_index : MetadataIndex
        Indexed metadata providing expected centroid IDs per segment.
    phylogeny_config : PhylogenyConfig
        Phylogenetic configuration specifying the active collapse threshold.
    jobs : int, optional
        Number of worker processes used to load segments concurrently. Parsing
        bootstrap replicates dominates start-up cost and is independent per
        segment, so this scales close to linearly (default is ``1``).
    progress : bool, optional
        Whether to render a live progress bar (default is ``False``).
    stage_position : tuple[int, int] or None, optional
        ``(stage_index, stage_count)`` prefix for the progress bar.
    keep_bootstrap_trees : bool, optional
        Retain parsed replicate trees in addition to the encoded forest.

    Returns
    -------
    dict[str, SegmentTrees]
        Loaded and reconciled trees keyed by segment name.

    Raises
    ------
    ValueError
        If a segment in ``tree_paths`` is absent from ``metadata_index``.
    """
    collapse_threshold = phylogeny_config.profile.contree_collapse_threshold

    for segment in tree_paths:
        if segment not in metadata_index.tip_to_assemblies:
            raise ValueError(
                f"Segment '{segment}' provided in tree_paths has no records in metadata."
            )

    # Consensus trees are small; parse them in-process so that only the compact
    # encoded forests have to travel back from the worker processes.
    consensus: dict[str, tuple[tuple[str, ...], dict[str, str]]] = {}
    contrees: dict[str, treeswift.Tree] = {}
    unmatched_by_segment: dict[str, tuple[str, ...]] = {}

    for segment, (contree_path, _) in tree_paths.items():
        c_path = Path(contree_path)
        if not c_path.is_file():
            raise FileNotFoundError(f"Consensus tree file not found: {c_path}")

        contree = _read_single_tree(c_path)
        tip_name_map, unmatched = _reconcile_tree_tips(
            contree=contree,
            expected_centroids=set(metadata_index.tip_to_assemblies[segment].keys()),
        )
        collapse_low_support_branches(contree, threshold=collapse_threshold)
        tip_labels = tuple(
            sorted(
                str(leaf.label)
                for leaf in contree.traverse_leaves()
                if leaf.label is not None
            )
        )
        contrees[segment] = contree
        consensus[segment] = (tip_labels, tip_name_map)
        unmatched_by_segment[segment] = unmatched

    tasks: list[tuple[str, str]] = []
    for segment, (_, ufboot_path) in tree_paths.items():
        u_path = Path(ufboot_path)
        if not u_path.is_file():
            raise FileNotFoundError(f"Bootstrap tree file not found: {u_path}")
        tasks.append((segment, str(u_path)))

    set_worker_state(consensus=consensus)

    try:
        forests = list(
            map_tasks(
                _load_one_forest,
                tasks,
                jobs=jobs,
                label="Loading trees",
                progress=progress,
                stage_position=stage_position,
                detail_fn=lambda task: str(task[0]),
            )
        )
    finally:
        clear_worker_state()

    loaded: dict[str, SegmentTrees] = {}
    for forest in forests:
        segment = forest.segment
        tip_labels, tip_name_map = consensus[segment]
        ufboot_trees: list[treeswift.Tree] = []
        if keep_bootstrap_trees:
            ufboot_trees = _read_tree_list(Path(tree_paths[segment][1]))
            _relabel_tree_tips(ufboot_trees, tip_name_map)
        loaded[segment] = SegmentTrees(
            segment=segment,
            contree=contrees[segment],
            forest=forest,
            ufboot_trees=ufboot_trees,
            tip_labels=tip_labels,
            tip_name_map=tip_name_map,
            unmatched_metadata_tips=unmatched_by_segment[segment],
        )

    return loaded


def collapse_low_support_branches(
    tree: treeswift.Tree,
    threshold: float,
) -> treeswift.Tree:
    """Collapse internal branches with UFBoot support below ``threshold`` in place.

    Supports both plain UFBoot labels (e.g., ``"92"``) and combined
    SH-aLRT/UFBoot labels (e.g., ``"88.4/92"``). When an internal node is
    collapsed, its edge length is preserved by adding it to its children's
    edge lengths.

    Parameters
    ----------
    tree : treeswift.Tree
        Tree to modify in place.
    threshold : float
        Minimum support value (0 to 100) required to keep an internal branch.

    Returns
    -------
    treeswift.Tree
        The modified tree with weakly supported internal branches contracted.
    """
    if threshold <= 0.0:
        return tree

    for node in list(tree.traverse_postorder()):
        if node.is_leaf() or node.is_root():
            continue

        support = _parse_ufboot_support(node.label)
        if support is not None and support < threshold:
            parent = node.parent
            if parent is None:
                continue

            parent_edge = node.edge_length or 0.0
            for child in list(node.children):
                if child.edge_length is not None or node.edge_length is not None:
                    child.edge_length = (child.edge_length or 0.0) + parent_edge
                parent.add_child(child)

            parent.remove_child(node)

    return tree


def _read_single_tree(path: Path) -> treeswift.Tree:
    """Read a single Newick tree from disk using TreeSwift.

    Parameters
    ----------
    path : Path
        Path to a Newick file containing one tree.

    Returns
    -------
    treeswift.Tree
        Parsed TreeSwift tree object.

    Raises
    ------
    ValueError
        If the file does not contain exactly one valid Newick tree.
    """
    parsed = treeswift.read_tree_newick(str(path))
    if isinstance(parsed, list):
        if len(parsed) != 1:
            raise ValueError(
                f"Expected exactly 1 consensus tree in {path}, found {len(parsed)}."
            )
        return parsed[0]
    if parsed is None:
        raise ValueError(f"Failed to parse Newick tree from {path}.")
    return parsed


def _read_tree_list(path: Path) -> list[treeswift.Tree]:
    """Read one or more Newick trees (e.g., .ufboot) from disk using TreeSwift.

    Parameters
    ----------
    path : Path
        Path to a multi-tree Newick file.

    Returns
    -------
    list[treeswift.Tree]
        List of parsed TreeSwift tree objects.
    """
    parsed = treeswift.read_tree_newick(str(path))
    if parsed is None:
        return []
    if isinstance(parsed, list):
        return parsed
    return [parsed]


def _reconcile_tree_tips(
    contree: treeswift.Tree,
    expected_centroids: set[str] | frozenset[str],
) -> tuple[dict[str, str], tuple[str, ...]]:
    """Reconcile consensus tree tip names against metadata centroid IDs.

    Bootstrap replicates are reconciled separately while being streamed, using
    the returned ``tip_name_map``; replicates whose tip set differs from the
    consensus tree are rejected at that point.

    Parameters
    ----------
    contree : treeswift.Tree
        Consensus tree whose leaf labels will be updated in place.
    expected_centroids : set[str] or frozenset[str]
        Centroid identifiers from the metadata index.

    Returns
    -------
    tuple[dict[str, str], tuple[str, ...]]
        ``(tip_name_map, unmatched_metadata_tips)`` where ``tip_name_map`` maps
        raw tree leaf labels to reconciled centroid IDs.
    """
    sanitized_lookup = _build_unambiguous_sanitized_lookup(expected_centroids)
    tip_name_map: dict[str, str] = {}

    for leaf in contree.traverse_leaves():
        raw_label = str(leaf.label or "").strip()
        if raw_label in expected_centroids:
            reconciled = raw_label
        elif raw_label in sanitized_lookup:
            reconciled = sanitized_lookup[raw_label]
        else:
            reconciled = raw_label
        tip_name_map[raw_label] = reconciled
        leaf.label = reconciled

    reconciled_set = set(tip_name_map.values())
    unmatched = tuple(sorted(set(expected_centroids) - reconciled_set))
    return tip_name_map, unmatched


def _relabel_tree_tips(
    trees: list[treeswift.Tree],
    tip_name_map: dict[str, str],
) -> None:
    """Apply reconciled tip labels to parsed replicate trees in place.

    Parameters
    ----------
    trees : list[treeswift.Tree]
        Replicate trees to relabel.
    tip_name_map : dict[str, str]
        Mapping from raw Newick label to reconciled centroid ID.

    Raises
    ------
    ValueError
        If a replicate carries a tip absent from the consensus tree, or its tip
        count differs from the consensus tree's.
    """
    expected_raw = set(tip_name_map.keys())
    for idx, tree in enumerate(trees):
        seen: set[str] = set()
        for leaf in tree.traverse_leaves():
            raw_label = str(leaf.label or "").strip()
            if raw_label not in tip_name_map:
                raise ValueError(
                    f"Bootstrap tree #{idx} contains unexpected tip '{raw_label}' "
                    "not present in consensus tree."
                )
            seen.add(raw_label)
            leaf.label = tip_name_map[raw_label]

        if seen != expected_raw:
            raise ValueError(
                f"Bootstrap tree #{idx} has {len(seen)} tips, expected "
                f"{len(expected_raw)} matching the consensus tree."
            )


def _build_unambiguous_sanitized_lookup(
    expected_centroids: set[str] | frozenset[str],
) -> dict[str, str]:
    """Build a reverse lookup from sanitized IQ-TREE labels to original centroids.

    If two distinct centroids sanitize to the same string, neither is mapped
    automatically to prevent silent tip collisions.

    Parameters
    ----------
    expected_centroids : set[str] or frozenset[str]
        Original centroid strings from metadata.

    Returns
    -------
    dict[str, str]
        Mapping from sanitized string to original centroid string.
    """
    buckets: dict[str, list[str]] = {}
    for centroid in expected_centroids:
        sanitized = sanitize_iqtree_label(centroid)
        buckets.setdefault(sanitized, []).append(centroid)

    return {
        sanitized: originals[0]
        for sanitized, originals in buckets.items()
        if len(originals) == 1
    }


def _parse_ufboot_support(label: str | None) -> float | None:
    """Extract numeric UFBoot support value from an internal node label.

    Parameters
    ----------
    label : str or None
        Internal node label from a Newick tree.

    Returns
    -------
    float or None
        Parsed UFBoot support value, or ``None`` if the label is non-numeric.
    """
    if label is None:
        return None
    cleaned = label.strip()
    if not cleaned:
        return None

    # Handle SH-aLRT/UFBoot format (e.g. "92.5/98") by taking the last field
    token = cleaned.split("/")[-1].strip()
    try:
        return float(token)
    except ValueError:
        return None