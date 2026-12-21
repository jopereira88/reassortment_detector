"""Local diversity and sampling density, for thresholds that do not drift.

Both screening axes move with how densely a clade happens to have been
sequenced, in the direction that suppresses calls. Over five-year windows of
this dataset the median conflict breadth rises from 4-8 to 81 while the median
patristic divergence falls from 0.9 to 0.04, so a fixed cut such as
``breadth <= 5 and divergence >= 0.5`` calls a 2005 genome and refuses its 2022
counterpart for reasons that are about sequencing effort rather than biology
(``docs/call_quality_plan.md``, "call rate by HA subtype over five-year
windows").

The cause is neighbourhood saturation. In a densely sampled clonal clade an
assembly's nearest neighbours are its own near-identical relatives in *both*
segment trees, so absolute distances between them are tiny and any conflicting
split implicates many of them at once. Normalising by tree size does not help,
because the tree is the same for every window; the scale that changes is local.

Two local quantities fix the units:

local diversity
    The height of the smallest clade enclosing the assembly that holds at least
    ``k`` tips — how much sequence variation its neighbourhood contains. Divide
    a displacement by it and the result is a displacement *in units of local
    diversity*, which is comparable between a clonal expansion and a diverse
    avian population.
local density
    The number of tips within a fixed diversity radius of the assembly — how
    many near-identical relatives were sequenced. Reported as a descriptor of
    sampling effort; it is *not* the denominator for breadth. That was tried
    and failed, because ``conflict_set_size`` is counted over the whole tree
    while a neighbourhood is not, so the share saturated at its cap from the
    first quartile up. Breadth is normalised instead by ``conflict_split_size``
    from the splits stage, the containing half-split, which is counted on the
    same footing as the conflict set itself.

Node ids follow :func:`reassortment_detector.core.depth.build_tree_index`:
preorder position in the same traversal, so a :class:`ScaleIndex` and a
``TreeIndex`` built from one tree index the same nodes.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import treeswift

from reassortment_detector.core.depth import TreeIndex


@dataclass(frozen=True)
class ScaleIndex:
    """Branch-length structures for local diversity and density queries.

    Parameters
    ----------
    parent : np.ndarray
        Parent node id, ``-1`` at the root.
    subtree_height : np.ndarray
        Greatest branch-length distance from each node down to a tip below it.
        Zero at tips.
    """

    parent: np.ndarray
    subtree_height: np.ndarray


def build_scale_index(tree: treeswift.Tree) -> ScaleIndex:
    """Index a tree's branch lengths for local-scale queries.

    One preorder pass for parents, one reversed pass for heights, so the cost
    is linear in nodes and no recursion can overflow on a caterpillar topology.

    Parameters
    ----------
    tree : treeswift.Tree
        Tree to index, using the same traversal as
        :func:`reassortment_detector.core.depth.build_tree_index`.

    Returns
    -------
    ScaleIndex
        Parent pointers and subtree heights.

    Raises
    ------
    ValueError
        If the tree has no nodes. Defensive, and untested for that reason:
        treeswift raises on a rootless tree before this is reached, and a
        rooted one always yields at least its root. Kept to mirror
        :func:`reassortment_detector.core.depth.build_tree_index`.
    """
    nodes = list(tree.traverse_preorder())
    if not nodes:
        raise ValueError("Cannot index an empty tree.")

    node_id = {id(node): idx for idx, node in enumerate(nodes)}
    n_nodes = len(nodes)
    parent = np.full(n_nodes, -1, dtype=np.int64)
    edge_length = np.zeros(n_nodes, dtype=np.float64)

    for node in nodes:
        idx = node_id[id(node)]
        above = node.get_parent()
        if above is not None:
            parent[idx] = node_id[id(above)]
        # A missing or negative branch length is treated as zero: contree files
        # carry support values in place of lengths on some internal edges, and a
        # negative length would otherwise make a height non-monotonic.
        length = getattr(node, "edge_length", None)
        edge_length[idx] = max(0.0, float(length)) if length is not None else 0.0

    subtree_height = np.zeros(n_nodes, dtype=np.float64)
    for node in reversed(nodes):
        idx = node_id[id(node)]
        above = int(parent[idx])
        if above >= 0:
            candidate = subtree_height[idx] + edge_length[idx]
            if candidate > subtree_height[above]:
                subtree_height[above] = candidate

    return ScaleIndex(parent=parent, subtree_height=subtree_height)


def local_diversity(
    index: TreeIndex, scale: ScaleIndex, tip: str, neighbours: int
) -> float:
    """Height of the smallest clade around ``tip`` holding ``neighbours`` tips.

    This is the denominator that turns an absolute displacement into a
    standardised one. A clonal expansion gives a near-zero height, so a small
    absolute displacement within it counts as large; a diverse population gives
    a large height, so the same displacement counts as small.

    Parameters
    ----------
    index : TreeIndex
        Topological index of the same tree.
    scale : ScaleIndex
        Branch-length index of the same tree.
    tip : str
        Tip label to measure around.
    neighbours : int
        Smallest clade size accepted, counted in tips.

    Returns
    -------
    float
        The clade's height, or ``nan`` if the tip is absent. Zero is a real
        answer, meaning the whole neighbourhood is identical in sequence.
    """
    node = index.tip_index.get(tip)
    if node is None:
        return float("nan")
    current = node
    while (
        index.clade_size[current] < neighbours and int(scale.parent[current]) >= 0
    ):
        current = int(scale.parent[current])
    return float(scale.subtree_height[current])


def local_density(
    index: TreeIndex, scale: ScaleIndex, tip: str, radius: float
) -> int:
    """Tips within ``radius`` of ``tip``, as a count of near relatives.

    Climbs while the enclosing clade stays inside the radius, so the answer is
    the largest neighbourhood whose internal diversity is still below it. This
    is the denominator that stops a conflict's breadth from growing with
    sampling effort alone.

    Parameters
    ----------
    index : TreeIndex
        Topological index of the same tree.
    scale : ScaleIndex
        Branch-length index of the same tree.
    tip : str
        Tip label to measure around.
    radius : float
        Diversity radius, in branch-length units.

    Returns
    -------
    int
        Tip count, at least 1, or 0 if the tip is absent.
    """
    node = index.tip_index.get(tip)
    if node is None:
        return 0
    current = node
    while True:
        above = int(scale.parent[current])
        if above < 0 or scale.subtree_height[above] > radius:
            break
        current = above
    return int(index.clade_size[current])


def relative_depth(divergence: float, diversity: float, floor: float) -> float:
    """Express a displacement in units of local diversity.

    Parameters
    ----------
    divergence : float
        Absolute displacement, e.g. ``patristic_divergence``.
    diversity : float
        Local diversity from :func:`local_diversity`.
    floor : float
        Smallest diversity accepted as a divisor. A clonal neighbourhood can
        have a height of exactly zero, where the ratio is undefined rather than
        infinite; the floor keeps such cases finite and ranked together instead
        of dropping them, and must be stated whenever a ratio is reported.

    Returns
    -------
    float
        ``divergence / max(diversity, floor)``, or ``nan`` if either input is
        not finite.
    """
    if not np.isfinite(divergence) or not np.isfinite(diversity):
        return float("nan")
    return float(divergence / max(diversity, floor))


def relative_breadth(conflict_set_size: int, conflict_split_size: int) -> float:
    """Express a conflict's breadth as a share of the clade it was carved from.

    The denominator is ``conflict_split_size`` from the splits stage: the
    smaller of the two half-splits containing the minimal conflict set. A local
    neighbourhood cannot serve here, because ``conflict_set_size`` is counted
    over the whole tree while a neighbourhood is not, so the share saturated at
    the cap from the first quartile up. The containing half-split is the right
    scale: it grows with sampling density exactly as the conflict set does, so
    the ratio holds still between a sparsely and a densely sequenced era.

    Parameters
    ----------
    conflict_set_size : int
        Assemblies the minimal conflict set implicates.
    conflict_split_size : int
        Assemblies in the containing half-split, from
        :class:`reassortment_detector.core.splits.PairwiseSplitConflict`.

    Returns
    -------
    float
        The share, in ``(0, 1]``. The minimal conflict set is a subset of both
        containing half-splits, so the ratio cannot exceed 1 and the clamp
        below should never bind; it guards against a denominator taken from a
        different event rather than correcting an expected overflow. ``nan`` if
        the denominator is absent or zero.
    """
    if conflict_split_size <= 0:
        return float("nan")
    return float(min(1.0, conflict_set_size / conflict_split_size))
