"""Topological depth of a discordance between two segment trees.

``patristic_divergence`` answers "how far apart, in substitutions per site?".
That is a branch-length question, and in this pipeline it is taken over
k-nearest-neighbour sets that tie groups inflate, so it conflates real
displacement with cluster size.

The measure here answers a topological question instead: **how far up the tree
must one climb before a genome is reunited with the relatives it has in the
other segment?** For assembly *X*, take its nearest neighbours in segment *j*,
map them into segment *i*'s tree, and find their MRCA with *X* there.

- A small MRCA clade means *X* sits beside the same genomes in both trees: the
  discordance, if any, is local and recent.
- An MRCA approaching the root means *X*'s relatives in *j* are on the far side
  of tree *i*: the discordance is deep and ancestral.

Reported as ``mrca_clade_fraction``, the MRCA clade's tip count over the tree's
tip count, so it is comparable across segments of different sizes, and as
``mrca_root_distance``, the MRCA's node depth from the root.

LCA queries use an Euler tour with a sparse-table range minimum, built once per
tree, because the trees here are large and often unbalanced: walking
root-to-tip paths would be O(tips) per query in the worst case.

See ``docs/call_quality_plan.md`` section 2 on why depth, not confidence, is
the axis that distinguishes an inherited reassortment from a new one.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import treeswift


@dataclass(frozen=True)
class TreeIndex:
    """Precomputed structures answering MRCA queries on one tree in O(1).

    Parameters
    ----------
    tip_index : dict[str, int]
        Tip label to its node id.
    euler : np.ndarray
        Node ids in Euler-tour order.
    euler_depth : np.ndarray
        Node depth at each Euler-tour position.
    first_occurrence : np.ndarray
        First Euler-tour position of each node id.
    clade_size : np.ndarray
        Number of tips below each node id.
    node_depth : np.ndarray
        Edge count from the root to each node id.
    leaf_order : np.ndarray
        Tip node ids in depth-first order. A clade occupies a contiguous run,
        so neighbours in this order are close relatives.
    leaf_rank : dict[int, int]
        Tip node id to its position in ``leaf_order``.
    label_of : dict[int, str]
        Tip node id to its label, the inverse of ``tip_index``.
    sparse : np.ndarray
        Sparse table over ``euler_depth`` holding argmin positions.
    log_table : np.ndarray
        Floor-log2 lookup for range lengths.
    n_tips : int
        Tips in the tree.
    """

    tip_index: dict[str, int]
    euler: np.ndarray
    euler_depth: np.ndarray
    first_occurrence: np.ndarray
    clade_size: np.ndarray
    node_depth: np.ndarray
    leaf_order: np.ndarray
    leaf_rank: dict[int, int]
    label_of: dict[int, str]
    sparse: np.ndarray
    log_table: np.ndarray
    n_tips: int


def build_tree_index(tree: treeswift.Tree) -> TreeIndex:
    """Index a tree for constant-time MRCA queries.

    Parameters
    ----------
    tree : treeswift.Tree
        Tree to index. Tip labels are taken as given.

    Returns
    -------
    TreeIndex
        Structures for :func:`mrca`, :func:`mrca_clade_size` and related
        queries.

    Raises
    ------
    ValueError
        If the tree has no nodes.
    """
    nodes = list(tree.traverse_preorder())
    if not nodes:
        raise ValueError("Cannot index an empty tree.")

    node_id = {id(node): idx for idx, node in enumerate(nodes)}
    n_nodes = len(nodes)

    children: list[list[int]] = [[] for _ in range(n_nodes)]
    tip_index: dict[str, int] = {}
    is_leaf = np.zeros(n_nodes, dtype=bool)
    depth = np.zeros(n_nodes, dtype=np.int32)

    root_idx = node_id[id(nodes[0])]
    for node in nodes:
        idx = node_id[id(node)]
        parent = node.get_parent()
        if parent is not None:
            depth[idx] = depth[node_id[id(parent)]] + 1
            children[node_id[id(parent)]].append(idx)
        if node.is_leaf():
            is_leaf[idx] = True
            if node.label is not None:
                tip_index[str(node.label)] = idx

    # Iterative Euler tour: recursion would overflow on caterpillar topologies.
    euler: list[int] = []
    euler_depth: list[int] = []
    first_occurrence = np.full(n_nodes, -1, dtype=np.int64)
    clade_size = np.zeros(n_nodes, dtype=np.int64)

    stack: list[tuple[int, int]] = [(root_idx, 0)]
    while stack:
        idx, child_pos = stack.pop()
        if child_pos == 0:
            if first_occurrence[idx] < 0:
                first_occurrence[idx] = len(euler)
            euler.append(idx)
            euler_depth.append(int(depth[idx]))
        if child_pos < len(children[idx]):
            stack.append((idx, child_pos + 1))
            child = children[idx][child_pos]
            stack.append((child, 0))
            if child_pos > 0:
                euler.append(idx)
                euler_depth.append(int(depth[idx]))
        elif children[idx]:
            # Returning past the last child; the tour re-enters on the parent.
            pass

    euler_arr = np.asarray(euler, dtype=np.int64)
    euler_depth_arr = np.asarray(euler_depth, dtype=np.int32)

    # Clade sizes from a postorder sweep.
    for node in reversed(nodes):
        idx = node_id[id(node)]
        if is_leaf[idx]:
            clade_size[idx] = 1
        else:
            clade_size[idx] = sum(clade_size[c] for c in children[idx])

    sparse, log_table = _build_sparse_table(euler_depth_arr)

    leaf_order = np.array(
        [node_id[id(node)] for node in nodes if is_leaf[node_id[id(node)]]],
        dtype=np.int64,
    )
    leaf_rank = {int(nid): pos for pos, nid in enumerate(leaf_order)}
    label_of = {idx: label for label, idx in tip_index.items()}

    return TreeIndex(
        tip_index=tip_index,
        euler=euler_arr,
        euler_depth=euler_depth_arr,
        first_occurrence=first_occurrence,
        clade_size=clade_size,
        node_depth=depth.astype(np.int64),
        leaf_order=leaf_order,
        leaf_rank=leaf_rank,
        label_of=label_of,
        sparse=sparse,
        log_table=log_table,
        n_tips=int(is_leaf.sum()),
    )


def _build_sparse_table(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Build a sparse table of argmin positions over ``values``.

    Parameters
    ----------
    values : np.ndarray
        Sequence to answer range-minimum queries over.

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        ``(sparse, log_table)``; ``sparse[k, i]`` is the argmin position of the
        block of length ``2 ** k`` starting at ``i``.
    """
    n = int(values.size)
    if n == 0:
        return np.zeros((1, 0), dtype=np.int64), np.zeros(1, dtype=np.int64)

    log_table = np.zeros(n + 1, dtype=np.int64)
    if n > 1:
        log_table[2:] = np.floor(np.log2(np.arange(2, n + 1))).astype(np.int64)
    levels = int(log_table[n]) + 1

    sparse = np.zeros((levels, n), dtype=np.int64)
    sparse[0] = np.arange(n, dtype=np.int64)
    for k in range(1, levels):
        span = 1 << (k - 1)
        width = n - (1 << k) + 1
        if width <= 0:
            sparse[k, :] = sparse[k - 1, :]
            continue
        left = sparse[k - 1, :width]
        right = sparse[k - 1, span : span + width]
        take_left = values[left] <= values[right]
        sparse[k, :width] = np.where(take_left, left, right)
        sparse[k, width:] = sparse[k - 1, width:]
    return sparse, log_table


def mrca(index: TreeIndex, nodes_a: np.ndarray, nodes_b: np.ndarray) -> np.ndarray:
    """Return the MRCA node id of each ``(a, b)`` node pair.

    Parameters
    ----------
    index : TreeIndex
        Index of the tree the nodes belong to.
    nodes_a, nodes_b : np.ndarray
        Equal-length arrays of node ids.

    Returns
    -------
    np.ndarray
        MRCA node id per pair.
    """
    first_a = index.first_occurrence[nodes_a]
    first_b = index.first_occurrence[nodes_b]
    lo = np.minimum(first_a, first_b)
    hi = np.maximum(first_a, first_b)

    length = hi - lo + 1
    k = index.log_table[length]
    span = (1 << k).astype(np.int64) if isinstance(k, np.ndarray) else 1 << k

    left = index.sparse[k, lo]
    right = index.sparse[k, hi - span + 1]
    pick = np.where(index.euler_depth[left] <= index.euler_depth[right], left, right)
    return index.euler[pick]


def mrca_of_set(index: TreeIndex, nodes: np.ndarray) -> int:
    """Return the MRCA node id of a set of nodes.

    Parameters
    ----------
    index : TreeIndex
        Index of the tree the nodes belong to.
    nodes : np.ndarray
        Node ids; must be non-empty.

    Returns
    -------
    int
        MRCA node id.

    Raises
    ------
    ValueError
        If ``nodes`` is empty.
    """
    if nodes.size == 0:
        raise ValueError("Cannot take the MRCA of an empty set.")
    if nodes.size == 1:
        return int(nodes[0])

    # On a DFS order the MRCA of a set is the MRCA of its extreme occurrences.
    firsts = index.first_occurrence[nodes]
    lo_node = nodes[int(np.argmin(firsts))]
    hi_node = nodes[int(np.argmax(firsts))]
    return int(
        mrca(index, np.array([lo_node], dtype=np.int64), np.array([hi_node], dtype=np.int64))[0]
    )


def discordance_depth(
    index: TreeIndex,
    focal_tip: str,
    neighbour_tips: list[str],
) -> tuple[float, int, int]:
    """Measure how far up a tree a genome must climb to rejoin given relatives.

    Parameters
    ----------
    index : TreeIndex
        Index of the tree the discordance is measured *in*.
    focal_tip : str
        Tip label of the assembly being assessed.
    neighbour_tips : list[str]
        Tip labels of the assembly's neighbours from the *other* segment,
        already mapped into this tree's labelling.

    Returns
    -------
    tuple[float, int, int]
        ``(mrca_clade_fraction, mrca_clade_size, mrca_root_distance)``. The
        fraction is the MRCA clade's tips over the tree's tips: near 0 means the
        relatives are still neighbours here, near 1 means the MRCA is effectively
        the root. Returns ``(0.0, 1, -1)`` when no neighbour is present in this
        tree, since nothing can be concluded.
    """
    focal = index.tip_index.get(focal_tip)
    if focal is None:
        return 0.0, 1, -1

    present = [index.tip_index[t] for t in neighbour_tips if t in index.tip_index]
    if not present:
        return 0.0, 1, -1

    node = mrca_of_set(index, np.asarray([focal, *present], dtype=np.int64))
    size = int(index.clade_size[node])
    fraction = size / index.n_tips if index.n_tips else 0.0
    return fraction, size, int(index.node_depth[node])


def topological_neighbours(index: TreeIndex, tip: str, k: int) -> list[str]:
    """Return up to ``k`` tips flanking ``tip`` in depth-first leaf order.

    A clade occupies a contiguous run of the depth-first leaf order, so the
    tips immediately either side of a leaf are among its closest relatives.
    This is an O(k) stand-in for a nearest-neighbour query and needs no
    distance matrix.

    Parameters
    ----------
    index : TreeIndex
        Index of the tree to search.
    tip : str
        Focal tip label.
    k : int
        Neighbour budget, split either side of the focal tip.

    Returns
    -------
    list[str]
        Neighbour tip labels, excluding the focal tip. Empty when ``tip`` is
        absent from the tree.
    """
    node = index.tip_index.get(tip)
    if node is None or k <= 0:
        return []

    rank = index.leaf_rank.get(int(node))
    if rank is None:
        return []

    half = max(1, k // 2)
    lo = max(0, rank - half)
    hi = min(int(index.leaf_order.size), rank + half + 1)
    labels = [
        index.label_of[int(nid)]
        for nid in index.leaf_order[lo:hi]
        if int(nid) != int(node) and int(nid) in index.label_of
    ]
    return labels[:k]
