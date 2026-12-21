"""Unit tests for local diversity, local density and the relative metrics.

The point of these metrics is that a threshold on them must not move when the
same biology is sequenced more densely, so the central test builds two trees
holding the same displacement at different sampling densities and requires the
relative measures to agree where the absolute ones disagree.
"""

from __future__ import annotations

import math

import pytest
import treeswift

from reassortment_detector.core.density import (
    build_scale_index,
    local_density,
    local_diversity,
    relative_breadth,
    relative_depth,
)
from reassortment_detector.core.depth import build_tree_index

# Two cherries at depth 0.1, joined at the root. Every tip sits 0.1 from its
# sibling's parent, so clade heights are known exactly.
BALANCED = "((a:0.1,b:0.1)100:0.5,(c:0.1,d:0.1)100:0.5);"

# One clonal clade of four near-identical tips beside one divergent tip. This
# is the shape dense sequencing of an expansion produces.
CLONAL = "((((p:0.001,q:0.001)100:0.001,r:0.002)100:0.001,s:0.003)100:0.9,z:0.9);"


def _indices(newick: str):
    """Build the topological and branch-length indices for one Newick string."""
    tree = treeswift.read_tree_newick(newick)
    return build_tree_index(tree), build_scale_index(tree)


def test_subtree_height_is_the_longest_root_to_tip_path_below_a_node() -> None:
    index, scale = _indices(BALANCED)
    root = 0
    # 0.5 down to a cherry, then 0.1 to a tip.
    assert scale.subtree_height[root] == pytest.approx(0.6)
    # Each tip is a leaf, so its own height is zero.
    for tip in ("a", "b", "c", "d"):
        assert scale.subtree_height[index.tip_index[tip]] == pytest.approx(0.0)


def test_local_diversity_climbs_to_the_smallest_clade_of_the_asked_size() -> None:
    index, scale = _indices(BALANCED)
    # Two tips: the cherry, whose height is one 0.1 branch.
    assert local_diversity(index, scale, "a", 2) == pytest.approx(0.1)
    # Four tips: the root, at 0.6.
    assert local_diversity(index, scale, "a", 4) == pytest.approx(0.6)


def test_local_diversity_stops_at_the_root_when_the_tree_is_too_small() -> None:
    index, scale = _indices(BALANCED)
    # Asking for more tips than exist must not walk off the top.
    assert local_diversity(index, scale, "a", 99) == pytest.approx(0.6)


def test_local_diversity_is_nan_for_an_absent_tip() -> None:
    index, scale = _indices(BALANCED)
    assert math.isnan(local_diversity(index, scale, "absent", 2))


def test_local_diversity_is_small_inside_a_clonal_clade() -> None:
    index, scale = _indices(CLONAL)
    # p's four-tip neighbourhood is the clonal clade, whose height is far below
    # the whole tree's.
    clonal = local_diversity(index, scale, "p", 4)
    whole = local_diversity(index, scale, "p", 5)
    assert clonal < 0.01
    assert whole > 0.9


def test_local_density_counts_near_relatives_inside_the_radius() -> None:
    index, scale = _indices(CLONAL)
    # A radius above the clonal clade's height but far below the root's takes
    # the whole expansion and nothing else.
    assert local_density(index, scale, "p", 0.01) == 4
    # A radius below every internal height leaves the tip alone.
    assert local_density(index, scale, "p", 0.0) == 1
    # A radius above the root's height takes the tree.
    assert local_density(index, scale, "p", 10.0) == 5


def test_local_density_is_zero_for_an_absent_tip() -> None:
    index, scale = _indices(CLONAL)
    assert local_density(index, scale, "absent", 1.0) == 0


def test_relative_depth_divides_by_the_floor_when_diversity_is_zero() -> None:
    # A clonal neighbourhood of identical sequences has height zero; the ratio
    # must stay finite rather than becoming an infinity that sorts first.
    assert relative_depth(0.5, 0.0, floor=0.01) == pytest.approx(50.0)
    assert math.isfinite(relative_depth(0.5, 0.0, floor=0.01))


def test_relative_depth_is_nan_when_an_input_is_not_finite() -> None:
    assert math.isnan(relative_depth(float("nan"), 0.1, floor=0.01))
    assert math.isnan(relative_depth(0.5, float("nan"), floor=0.01))


def test_relative_breadth_is_the_share_of_the_containing_split() -> None:
    # 5 assemblies out of the 20 in the clade the conflict was carved from.
    assert relative_breadth(5, 20) == pytest.approx(0.25)
    # A whole half-split in conflict reads as 1.0, the maximum the construction
    # allows, since the conflict set is a subset of its containing split.
    assert relative_breadth(20, 20) == pytest.approx(1.0)
    assert math.isnan(relative_breadth(5, 0))


def test_relative_breadth_holds_still_as_a_clade_is_sequenced_more_densely() -> None:
    """The reason breadth needed a split-based denominator rather than a local one.

    The same conflict -- a quarter of the containing clade displaced -- read at
    two sampling densities. The raw count quadruples while the share does not
    move, which is what stops a fixed cut from drifting between eras.
    """
    sparse_count, sparse_split = 5, 20
    dense_count, dense_split = 20, 80
    assert dense_count == 4 * sparse_count
    assert relative_breadth(sparse_count, sparse_split) == pytest.approx(
        relative_breadth(dense_count, dense_split)
    )
    # A cut at breadth <= 5 keeps the sparse conflict and discards the dense
    # one; a cut at share <= 0.25 keeps both. That difference is the bug.
    assert sparse_count <= 5 < dense_count


def test_the_relative_metrics_agree_where_the_absolute_ones_disagree() -> None:
    """The reason the module exists: density must not move the verdict.

    Two trees carry the same biology -- a tip displaced by 0.02 from a
    neighbourhood whose own diversity is 0.02 -- but one samples that
    neighbourhood with 2 tips and the other with 8. The absolute displacement
    is identical by construction; what differs is only how many near-identical
    relatives were sequenced.
    """
    sparse = "((x:0.02,y:0.02)100:0.5,out:0.5);"
    dense = (
        "((((x:0.02,y:0.02)100:0.001,(x2:0.02,y2:0.02)100:0.001)100:0.001,"
        "((x3:0.02,y3:0.02)100:0.001,(x4:0.02,y4:0.02)100:0.001)100:0.001)"
        "100:0.5,out:0.5);"
    )
    sparse_index, sparse_scale = _indices(sparse)
    dense_index, dense_scale = _indices(dense)

    # Local density differs sharply: that is the confound being corrected.
    sparse_n = local_density(sparse_index, sparse_scale, "x", 0.025)
    dense_n = local_density(dense_index, dense_scale, "x", 0.025)
    assert sparse_n == 2
    assert dense_n == 8

    # Local diversity does not, because the neighbourhood's own variation is
    # the same in both; so the standardised displacement is the same.
    displacement = 0.02
    sparse_rel = relative_depth(
        displacement, local_diversity(sparse_index, sparse_scale, "x", 2), floor=1e-6
    )
    dense_rel = relative_depth(
        displacement, local_diversity(dense_index, dense_scale, "x", 2), floor=1e-6
    )
    assert sparse_rel == pytest.approx(dense_rel)

    # A raw breadth of 2 reads as the whole sparse neighbourhood but a quarter
    # of the dense one, which is exactly the correction wanted: the same count
    # means less where more relatives were sequenced.
    assert relative_breadth(2, sparse_n) == pytest.approx(1.0)
    assert relative_breadth(2, dense_n) == pytest.approx(0.25)


def test_a_negative_branch_length_is_clamped_rather_than_shrinking_a_height() -> None:
    # Some contree files carry odd edge values; a negative must not make a
    # parent's height smaller than its child's.
    index, scale = _indices("((a:-0.5,b:0.1)100:0.2,c:0.3);")
    cherry = int(scale.parent[index.tip_index["a"]])
    assert scale.subtree_height[cherry] >= scale.subtree_height[index.tip_index["b"]]
