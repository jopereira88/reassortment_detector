"""Unit tests for topological discordance depth."""

from __future__ import annotations

import random

import numpy as np
import pytest
import treeswift

from reassortment_detector.core.depth import (
    build_tree_index,
    discordance_depth,
    mrca_of_set,
    topological_neighbours,
)


def _brute_force_mrca_clade_size(tree: treeswift.Tree, labels: set[str]) -> int:
    """Clade size of the MRCA, found by intersecting root-to-tip paths."""
    paths = []
    for node in tree.traverse_leaves():
        if str(node.label) in labels:
            path, cur = [], node
            while cur is not None:
                path.append(id(cur))
                cur = cur.get_parent()
            paths.append(list(reversed(path)))
    common: list[int] | None = None
    for path in paths:
        common = path if common is None else [a for a, b in zip(common, path) if a == b]
    assert common is not None
    target = common[-1]
    for node in tree.traverse_preorder():
        if id(node) == target:
            return sum(1 for _ in node.traverse_leaves())
    raise AssertionError("MRCA node not found")


def _random_multifurcating_newick(labels: list[str], rng: random.Random) -> str:
    """Build a random multifurcating topology over ``labels``."""
    groups = list(labels)
    while len(groups) > 1:
        size = min(len(groups), rng.randint(2, 4))
        picks = [groups.pop(rng.randrange(len(groups))) for _ in range(size)]
        groups.append("(" + ",".join(picks) + ")")
        rng.shuffle(groups)
    return groups[0] + ";"


@pytest.mark.parametrize("seed", [1, 7, 99])
def test_mrca_matches_brute_force_on_random_trees(seed: int) -> None:
    """Verify O(1) MRCA agrees with path intersection, including polytomies."""
    rng = random.Random(seed)
    for _ in range(40):
        n_tips = rng.randint(3, 18)
        labels = [f"t{i}" for i in range(n_tips)]
        tree = treeswift.read_tree_newick(_random_multifurcating_newick(labels, rng))
        index = build_tree_index(tree)
        assert index.n_tips == n_tips

        for _ in range(5):
            chosen = rng.sample(labels, rng.randint(1, n_tips))
            node = mrca_of_set(
                index, np.array([index.tip_index[c] for c in chosen], dtype=np.int64)
            )
            assert int(index.clade_size[node]) == _brute_force_mrca_clade_size(
                tree, set(chosen)
            )


def test_index_handles_deep_unbalanced_tree() -> None:
    """Verify a caterpillar topology neither recurses nor misindexes.

    Recursive tours overflow on these, and the real consensus trees are
    frequently ladder-like.
    """
    newick = "t0"
    for i in range(1, 1200):
        newick = f"({newick},t{i})"
    tree = treeswift.read_tree_newick(newick + ";")
    index = build_tree_index(tree)

    assert index.n_tips == 1200
    node = mrca_of_set(
        index,
        np.array([index.tip_index["t0"], index.tip_index["t1199"]], dtype=np.int64),
    )
    assert int(index.clade_size[node]) == 1200


def test_discordance_depth_small_for_local_relatives() -> None:
    """Verify neighbours that stay adjacent give a small MRCA clade."""
    tree = treeswift.read_tree_newick(
        "(((a:0.1,b:0.1):0.1,(c:0.1,d:0.1):0.1):0.1,(e:0.1,f:0.1):0.1);"
    )
    index = build_tree_index(tree)

    fraction, size, root_distance = discordance_depth(index, "a", ["b"])

    assert size == 2
    assert fraction == pytest.approx(2 / 6)
    assert root_distance > 0


def test_discordance_depth_reaches_root_for_distant_relatives() -> None:
    """Verify relatives on the far side of the tree give an MRCA at the root."""
    tree = treeswift.read_tree_newick(
        "(((a:0.1,b:0.1):0.1,(c:0.1,d:0.1):0.1):0.1,(e:0.1,f:0.1):0.1);"
    )
    index = build_tree_index(tree)

    fraction, size, root_distance = discordance_depth(index, "a", ["e", "f"])

    assert size == 6
    assert fraction == pytest.approx(1.0)
    assert root_distance == 0


def test_discordance_depth_reports_nothing_without_a_present_neighbour() -> None:
    """Verify an absent neighbour set yields a sentinel, not a fabricated depth."""
    tree = treeswift.read_tree_newick("((a:0.1,b:0.1):0.1,(c:0.1,d:0.1):0.1);")
    index = build_tree_index(tree)

    assert discordance_depth(index, "a", ["zzz"]) == (0.0, 1, -1)
    assert discordance_depth(index, "missing", ["b"]) == (0.0, 1, -1)


def test_topological_neighbours_are_clade_mates() -> None:
    """Verify neighbours come from the focal tip's own clade first."""
    tree = treeswift.read_tree_newick("(((a,b),(c,d)),(e,f));")
    index = build_tree_index(tree)

    assert topological_neighbours(index, "a", 2) == ["b"]
    # Widening reaches the sister clade, never the far side of the tree.
    assert set(topological_neighbours(index, "a", 4)) <= {"b", "c", "d"}
    assert set(topological_neighbours(index, "f", 4)) <= {"e", "d", "c"}


def test_topological_neighbours_handles_absent_tip_and_zero_budget() -> None:
    """Verify missing tips and a zero budget yield nothing rather than raising."""
    tree = treeswift.read_tree_newick("((a,b),(c,d));")
    index = build_tree_index(tree)

    assert topological_neighbours(index, "nope", 4) == []
    assert topological_neighbours(index, "a", 0) == []
