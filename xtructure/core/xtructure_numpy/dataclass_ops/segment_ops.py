"""Segment reduction, segmented scan, and segmented sort operations for xtructure dataclasses and PyTrees."""

from __future__ import annotations

from typing import Callable, Literal, TypeVar

import jax
import jax.numpy as jnp
from jax.typing import ArrayLike

from xtructure.core.array_ops import (
    _gather_by_indices,
    _segment_reduce_array,
    _segmented_scan_tree,
    _segmented_sort_perm,
    _validate_segment_ids,
)
from xtructure.core.protocol import Xtructurable
from xtructure.core.pytree_ops import is_payload_leaf, map_payload_leaves, normalize_1d_payload

_TreeT = TypeVar("_TreeT")


def segment_reduce(
    op: Literal["sum", "min", "max"],
    data: _TreeT,
    segment_ids: ArrayLike,
    num_segments: int,
    *,
    indices_are_sorted: bool = False,
    bucket_size: int | None = None,
) -> _TreeT:
    """Apply a segmented reduction (sum/min/max) across all leaves of a dataclass, array, or PyTree."""
    seg_arr = jnp.asarray(segment_ids)
    if seg_arr.ndim != 1:
        raise ValueError(f"`segment_ids` must be 1D, got shape {seg_arr.shape}.")
    n = seg_arr.shape[0]
    seg = _validate_segment_ids(n, seg_arr, num_segments)
    normalized_leaves, treedef = normalize_1d_payload(
        data, n, f"segment_{op}", length_label="segment_ids"
    )
    out_leaves = map_payload_leaves(
        normalized_leaves,
        lambda x: _segment_reduce_array(
            op,
            x,
            seg,
            num_segments,
            indices_are_sorted=indices_are_sorted,
            bucket_size=bucket_size,
        ),
    )
    return jax.tree_util.tree_unflatten(treedef, out_leaves)


def segmented_scan(
    data: _TreeT,
    segment_ids: ArrayLike,
    fn: Callable[[_TreeT, _TreeT], _TreeT],
    *,
    reverse: bool = False,
) -> _TreeT:
    """Run an associative segmented prefix scan across a 1D-batched dataclass, array, or PyTree."""
    seg_arr = jnp.asarray(segment_ids)
    if seg_arr.ndim != 1:
        raise ValueError(f"`segment_ids` must be 1D, got shape {seg_arr.shape}.")
    n = seg_arr.shape[0]
    seg = _validate_segment_ids(n, seg_arr)
    normalized_leaves, treedef = normalize_1d_payload(
        data, n, "segmented_scan", length_label="segment_ids"
    )
    for leaf in normalized_leaves:
        if isinstance(leaf, Xtructurable):
            leaf.layout  # Trigger lazy InstanceLayout validation on scan inputs.
    normalized_data = jax.tree_util.tree_unflatten(treedef, normalized_leaves)
    result = _segmented_scan_tree(normalized_data, n, seg, fn, reverse=reverse)
    for out_leaf in jax.tree_util.tree_flatten(result, is_leaf=is_payload_leaf)[0]:
        if isinstance(out_leaf, Xtructurable):
            out_leaf.layout  # Verify fn preserved valid Xtructurable batch layout.
    return result


def segmented_sort(
    keys: ArrayLike,
    data: _TreeT,
    segment_ids: ArrayLike,
    *,
    descending: bool = False,
    stable: bool = True,
) -> tuple[jax.Array, _TreeT]:
    """Sort a dataclass, array, or PyTree within segments using one permutation of ``keys``."""
    keys_arr = jnp.asarray(keys)
    if keys_arr.ndim != 1:
        raise ValueError(f"`keys` must be 1D for segmented_sort, got shape {keys_arr.shape}.")
    n = keys_arr.shape[0]
    normalized_leaves, treedef = normalize_1d_payload(
        data, n, "segmented_sort", length_label="keys"
    )
    sorted_keys, perm = _segmented_sort_perm(
        keys_arr, segment_ids, descending=descending, stable=stable
    )
    if n == 0:
        return sorted_keys, jax.tree_util.tree_unflatten(treedef, normalized_leaves)
    out_leaves = map_payload_leaves(normalized_leaves, lambda x: _gather_by_indices(x, perm, 0))
    return sorted_keys, jax.tree_util.tree_unflatten(treedef, out_leaves)
