"""Compact postorder encoding of bootstrap replicate forests.

An IQ-TREE ``.ufboot`` file holds one Newick tree per line and, for realistic
datasets, is far too large to keep as parsed tree objects: 1,000 replicates of
~8,600 tips occupy several gigabytes as ``treeswift`` node graphs, and every
segment pair re-traverses them.

:class:`BootstrapForest` stores exactly the information the split-conflict test
consumes -- the postorder sequence of leaves and internal-node arities -- as one
``int32`` array per replicate (tens of megabytes per segment). Replaying that
array through a stack machine reproduces the node visit order, leaf sets, and
root/leaf exclusions of ``treeswift.Tree.traverse_postorder`` exactly, so split
frequencies are unchanged.

Encoding
--------
Each token is either a non-negative tip index (a leaf) or a negative value
``-k`` denoting an internal node with ``k`` children, whose descendant leaf set
is the union of the ``k`` masks below it on the stack. The final token is the
root.
"""

from __future__ import annotations

import logging
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import treeswift

LOGGER = logging.getLogger("reassortment_detector.forest")

_LEAF_SENTINEL_DTYPE = np.int32


@dataclass(frozen=True)
class BootstrapForest:
    """Postorder-encoded bootstrap replicate trees for a single segment.

    Parameters
    ----------
    segment : str
        Segment identifier.
    tip_labels : tuple[str, ...]
        Reconciled tip labels; position in this tuple is the tip index used by
        the encoded token arrays.
    tokens : np.ndarray
        All replicates' postorder tokens concatenated into one ``int32`` array,
        so a forest transfers between processes as two buffers rather than
        thousands of small objects.
    offsets : np.ndarray
        ``int64`` array of length ``n_replicates + 1``; replicate ``r`` occupies
        ``tokens[offsets[r]:offsets[r + 1]]``.
    """

    segment: str
    tip_labels: tuple[str, ...]
    tokens: np.ndarray
    offsets: np.ndarray

    @property
    def n_replicates(self) -> int:
        """Number of encoded bootstrap replicates.

        Returns
        -------
        int
            Replicate count.
        """
        return max(int(self.offsets.size) - 1, 0)

    @property
    def replicates(self) -> tuple[np.ndarray, ...]:
        """Per-replicate views into the concatenated token array.

        Returns
        -------
        tuple[np.ndarray, ...]
            One ``int32`` view per bootstrap replicate.
        """
        return tuple(
            self.tokens[int(self.offsets[r]) : int(self.offsets[r + 1])]
            for r in range(self.n_replicates)
        )

    def replicate_tokens(self, index: int) -> list[int]:
        """Return one replicate's tokens as a Python list.

        Converting to a list once per replicate avoids per-element numpy scalar
        boxing in the split-replay inner loop.

        Parameters
        ----------
        index : int
            Replicate index.

        Returns
        -------
        list[int]
            Postorder token sequence.
        """
        start = int(self.offsets[index])
        stop = int(self.offsets[index + 1])
        return self.tokens[start:stop].tolist()

    @property
    def n_tips(self) -> int:
        """Number of distinct tips shared by all replicates.

        Returns
        -------
        int
            Tip count.
        """
        return len(self.tip_labels)

    def nbytes(self) -> int:
        """Total size of the encoded replicate arrays in bytes.

        Returns
        -------
        int
            Combined byte size of the token and offset arrays.
        """
        return int(self.tokens.nbytes + self.offsets.nbytes)


def encode_tree(
    tree: treeswift.Tree,
    tip_to_index: dict[str, int],
    expected_tips: int | None = None,
) -> np.ndarray:
    """Encode one parsed tree as a postorder token array.

    Parameters
    ----------
    tree : treeswift.Tree
        Parsed replicate tree.
    tip_to_index : dict[str, int]
        Mapping from tip label to tip index. May contain several labels (for
        example a raw Newick label and its reconciled form) pointing at the same
        index, so tip counts are validated on distinct indices.
    expected_tips : int or None, optional
        Number of distinct tips the tree must carry. Defaults to the number of
        distinct indices in ``tip_to_index``.

    Returns
    -------
    np.ndarray
        ``int32`` token array in postorder: tip indices for leaves, ``-k`` for
        an internal node with ``k`` children.

    Raises
    ------
    ValueError
        If a leaf label is absent from ``tip_to_index``, a tip occurs twice, an
        internal node has no children, or the tip count differs from
        ``expected_tips``.
    """
    if expected_tips is None:
        expected_tips = len(set(tip_to_index.values()))

    tokens: list[int] = []
    seen: set[int] = set()

    for node in tree.traverse_postorder():
        if node.is_leaf():
            label = str(node.label or "").strip()
            index = tip_to_index.get(label)
            if index is None:
                raise ValueError(
                    f"Bootstrap tree contains unexpected tip '{label}' "
                    "not present in consensus tree."
                )
            if index in seen:
                raise ValueError(f"Tip '{label}' occurs more than once.")
            tokens.append(index)
            seen.add(index)
        else:
            n_children = len(node.children)
            if n_children < 1:
                raise ValueError("Encountered an internal node without children.")
            tokens.append(-n_children)

    if len(seen) != expected_tips:
        raise ValueError(
            f"Bootstrap tree has {len(seen)} tips, expected {expected_tips} "
            "matching the consensus tree."
        )

    return np.asarray(tokens, dtype=_LEAF_SENTINEL_DTYPE)


def iter_newick_trees(path: str | Path) -> Iterator[treeswift.Tree]:
    """Parse a multi-tree Newick file one tree at a time.

    Reading line by line keeps peak memory proportional to a single replicate
    instead of the whole file. Files that are not one-tree-per-line fall back to
    accumulating characters until each terminating semicolon.

    Parameters
    ----------
    path : str or Path
        Path to a Newick file holding one or more trees.

    Yields
    ------
    treeswift.Tree
        Each parsed tree, in file order.
    """
    buffer: list[str] = []

    with Path(path).open("r", encoding="utf-8") as handle:
        for raw_line in handle:
            line = raw_line.strip()
            if not line:
                continue

            buffer.append(line)
            if not line.endswith(";"):
                continue

            newick = "".join(buffer)
            buffer.clear()
            parsed = treeswift.read_tree_newick(newick)
            if isinstance(parsed, list):  # pragma: no cover - defensive
                yield from parsed
            elif parsed is not None:
                yield parsed

    if buffer:  # pragma: no cover - trees missing a trailing semicolon
        parsed = treeswift.read_tree_newick("".join(buffer))
        if isinstance(parsed, list):
            yield from parsed
        elif parsed is not None:
            yield parsed


def build_forest_from_trees(
    segment: str,
    trees: Iterable[treeswift.Tree],
    tip_labels: tuple[str, ...],
) -> BootstrapForest:
    """Encode already-parsed replicate trees into a :class:`BootstrapForest`.

    Parameters
    ----------
    segment : str
        Segment identifier.
    trees : Iterable of treeswift.Tree
        Replicate trees with reconciled tip labels.
    tip_labels : tuple[str, ...]
        Reconciled tip labels defining tip indices.

    Returns
    -------
    BootstrapForest
        Encoded forest.
    """
    tip_to_index = {label: idx for idx, label in enumerate(tip_labels)}
    encoded = [
        encode_tree(tree, tip_to_index, expected_tips=len(tip_labels))
        for tree in trees
    ]
    return _assemble_forest(segment, tip_labels, encoded)


def load_forest(
    segment: str,
    ufboot_path: str | Path,
    tip_labels: tuple[str, ...],
    tip_name_map: dict[str, str],
) -> BootstrapForest:
    """Stream a ``.ufboot`` file and encode every replicate without retaining trees.

    Parameters
    ----------
    segment : str
        Segment identifier.
    ufboot_path : str or Path
        Path to the bootstrap replicate Newick file.
    tip_labels : tuple[str, ...]
        Reconciled tip labels from the consensus tree, defining tip indices.
    tip_name_map : dict[str, str]
        Mapping from raw Newick tip label to reconciled label, as produced when
        reconciling the consensus tree.

    Returns
    -------
    BootstrapForest
        Encoded bootstrap forest for ``segment``.

    Raises
    ------
    ValueError
        If the file holds no trees, or a replicate's tip set differs from the
        consensus tree's.
    """
    reconciled_index = {label: idx for idx, label in enumerate(tip_labels)}
    raw_index: dict[str, int] = {}
    for raw_label, reconciled in tip_name_map.items():
        position = reconciled_index.get(reconciled)
        if position is not None:
            raw_index[raw_label] = position
    for label, position in reconciled_index.items():
        raw_index.setdefault(label, position)

    replicates: list[np.ndarray] = []
    for tree_number, tree in enumerate(iter_newick_trees(ufboot_path)):
        try:
            replicates.append(
                encode_tree(tree, raw_index, expected_tips=len(tip_labels))
            )
        except ValueError as exc:
            raise ValueError(f"Bootstrap tree #{tree_number}: {exc}") from exc

    if not replicates:
        raise ValueError(f"No bootstrap trees found in file: {ufboot_path}")

    forest = _assemble_forest(segment, tip_labels, replicates)
    LOGGER.debug(
        "Segment '%s': encoded %d bootstrap replicates (%.1f MiB)",
        segment,
        forest.n_replicates,
        forest.nbytes() / (1024 * 1024),
    )
    return forest


def _assemble_forest(
    segment: str,
    tip_labels: tuple[str, ...],
    encoded: list[np.ndarray],
) -> BootstrapForest:
    """Concatenate per-replicate token arrays into a :class:`BootstrapForest`.

    Parameters
    ----------
    segment : str
        Segment identifier.
    tip_labels : tuple[str, ...]
        Reconciled tip labels defining tip indices.
    encoded : list[np.ndarray]
        One ``int32`` token array per replicate.

    Returns
    -------
    BootstrapForest
        Forest holding the concatenated tokens and replicate offsets.
    """
    lengths = [int(arr.size) for arr in encoded]
    offsets = np.zeros(len(encoded) + 1, dtype=np.int64)
    np.cumsum(lengths, out=offsets[1:])
    tokens = (
        np.concatenate(encoded)
        if encoded
        else np.zeros(0, dtype=_LEAF_SENTINEL_DTYPE)
    )
    return BootstrapForest(
        segment=segment,
        tip_labels=tip_labels,
        tokens=tokens.astype(_LEAF_SENTINEL_DTYPE, copy=False),
        offsets=offsets,
    )


def iter_replicate_splits(
    forest: BootstrapForest,
    tip_masks: list[int],
    tip_weights: list[int],
    full_mask: int,
    total_weight: int,
) -> Iterator[set[int]]:
    """Replay each replicate, yielding its canonical non-trivial split masks.

    Reproduces the postorder traversal of the original trees: a node's mask is
    the union of its children's masks, leaves contribute their tip mask, and the
    root is excluded. Splits are canonicalized to ``min(mask, complement)`` and
    deduplicated within each replicate, matching per-replicate counting.

    Masks index *unit classes* rather than individual assemblies, so the
    triviality test ("at least two assemblies on either side") is evaluated on
    the accumulated class weights, which equals the assembly count exactly.

    Parameters
    ----------
    forest : BootstrapForest
        Encoded replicate forest.
    tip_masks : list[int]
        One bitmask per tip index, holding the unit classes mapped to that tip
        (``0`` for tips carrying no shared unit).
    tip_weights : list[int]
        One weight per tip index: the number of assemblies mapped to that tip.
    full_mask : int
        Bitmask with all unit-class bits set.
    total_weight : int
        Total number of shared assemblies across all unit classes.

    Yields
    ------
    set[int]
        Canonical non-trivial split masks present in one replicate.
    """
    for replicate_index in range(forest.n_replicates):
        tokens = forest.replicate_tokens(replicate_index)
        mask_stack: list[int] = []
        weight_stack: list[int] = []
        splits: set[int] = set()
        last = len(tokens) - 1

        for position, token in enumerate(tokens):
            if token >= 0:
                mask_stack.append(tip_masks[token])
                weight_stack.append(tip_weights[token])
                continue

            mask = 0
            weight = 0
            for _ in range(-token):
                mask |= mask_stack.pop()
                weight += weight_stack.pop()
            mask_stack.append(mask)
            weight_stack.append(weight)

            if position == last:
                continue

            if weight >= 2 and total_weight - weight >= 2:
                complement = full_mask ^ mask
                splits.add(mask if mask < complement else complement)

        yield splits


def subset_forest(
    forest: BootstrapForest,
    indices: Sequence[int],
    segment: str | None = None,
) -> BootstrapForest:
    """Build a forest holding only the selected replicates of ``forest``.

    Replicates are copied by slicing the existing token buffer, so no Newick
    text is re-parsed and no replicate tree is rebuilt.

    Parameters
    ----------
    forest : BootstrapForest
        Source forest.
    indices : Sequence[int]
        Replicate indices to retain, in the order they should appear.
    segment : str or None, optional
        Segment identifier for the result. Defaults to the source segment.

    Returns
    -------
    BootstrapForest
        Forest over the selected replicates, sharing the source tip labels.

    Raises
    ------
    IndexError
        If any index falls outside the source forest's replicate range.
    """
    n_reps = forest.n_replicates
    for idx in indices:
        if not 0 <= idx < n_reps:
            raise IndexError(
                f"Replicate index {idx} out of range for forest with {n_reps} replicates."
            )

    encoded = [
        forest.tokens[forest.offsets[idx] : forest.offsets[idx + 1]] for idx in indices
    ]
    return _assemble_forest(
        segment if segment is not None else forest.segment,
        forest.tip_labels,
        encoded,
    )
