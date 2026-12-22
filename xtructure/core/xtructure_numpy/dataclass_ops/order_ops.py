"""Compaction, sorting, and top-k operations for xtructure dataclasses and PyTrees."""

from __future__ import annotations

import operator
from typing import Any, TypeVar

import jax
import jax.numpy as jnp
from jax.typing import ArrayLike

from xtructure.core.array_ops import (
    _compact_array_with_dst,
    _compact_positions,
    _gather_by_indices,
    _normalize_axis,
    _sort_keys_with_perm,
    _topk_indices,
)
from xtructure.core.protocol import Xtructurable
from xtructure.core.pytree_ops import (
    flatten_payload,
    is_payload_leaf,
    map_payload_leaves,
    normalize_1d_payload,
    normalize_batch_payload,
)
from xtructure.core.structuredtype import StructuredType

T = TypeVar("T", bound=Xtructurable)
_TreeT = TypeVar("_TreeT")


def _compact_xtructurable_leaf(
    leaf: Xtructurable,
    dst: jax.Array,
    n: int,
    out_size: int,
    fill_leaf: Any,
) -> Xtructurable:
    if fill_leaf is None:
        base = type(leaf).default((out_size,))
    else:
        if type(fill_leaf) is not type(leaf):
            raise TypeError(
                "`fill_value` must have the same dataclass type as `data` "
                f"({type(leaf).__name__}), got {type(fill_leaf).__name__}."
            )
        if fill_leaf.structured_type != StructuredType.SINGLE:
            raise ValueError("`fill_value` for an xtructure dataclass must be a SINGLE instance.")
        base = fill_leaf._map_data(
            lambda x: jnp.broadcast_to(x[None, ...], (out_size, *x.shape)).astype(x.dtype)
        )

    if n > 0 and out_size > 0:
        return base._map_data(
            lambda b, x: b.at[dst].set(x, unique_indices=True, mode="drop"),
            leaf,
        )
    return base


def compact(
    data: _TreeT,
    mask: ArrayLike,
    *,
    size: int | None = None,
    fill_value: Any = None,
) -> tuple[_TreeT, jax.Array]:
    """Xtructure extension (no direct numpy/jax.numpy counterpart): static stream compaction.

    Unlike ``np.compress`` or boolean indexing, this returns ``(compacted, count)``
    with a static output length (``N`` or ``size``) padded at the tail so it runs
    inside ``jax.jit`` while preserving active element order across an
    ``Xtructurable``, an array, or a multi-payload PyTree using a single prefix sum.
    """
    mask_arr = jnp.asarray(mask, dtype=jnp.bool_)
    if mask_arr.ndim != 1:
        raise ValueError(f"`mask` must be 1D, got shape {mask_arr.shape}.")
    n = mask_arr.shape[0]
    normalized_leaves, treedef = normalize_1d_payload(data, n, "compact", length_label="mask")

    if size is not None:
        if isinstance(size, bool):
            raise TypeError(f"`size` must be an integer or None, got {size!r}.")
        out_size = operator.index(size)
    else:
        out_size = n

    if fill_value is None:
        fill_leaves: list[Any] = [None] * len(normalized_leaves)
    else:
        fill_leaves, fill_treedef = jax.tree_util.tree_flatten(fill_value, is_leaf=is_payload_leaf)
        if fill_treedef != treedef:
            flat_fill_leaves, flat_fill_treedef = flatten_payload(fill_value)
            if flat_fill_treedef == treedef:
                fill_leaves, fill_treedef = flat_fill_leaves, flat_fill_treedef
            else:
                raise ValueError(
                    f"`fill_value` tree structure {fill_treedef} must match `data` structure {treedef}."
                )

    dst, count = _compact_positions(mask_arr, out_size)
    out_leaves: list[Any] = []
    for leaf, fill_leaf in zip(normalized_leaves, fill_leaves, strict=True):
        if leaf is None:
            if fill_leaf is not None:
                raise ValueError(
                    "`fill_value` leaf must be None when corresponding `data` leaf is None."
                )
            out_leaves.append(None)
        elif isinstance(leaf, Xtructurable):
            out_leaves.append(_compact_xtructurable_leaf(leaf, dst, n, out_size, fill_leaf))
        else:
            out_leaves.append(_compact_array_with_dst(leaf, dst, out_size, fill_value=fill_leaf))

    return jax.tree_util.tree_unflatten(treedef, out_leaves), count


def sort_by_key(
    keys: ArrayLike,
    data: _TreeT,
    *,
    axis: int = 0,
    descending: bool = False,
    stable: bool = True,
) -> tuple[jax.Array, _TreeT]:
    """Xtructure extension (no direct numpy/jax.numpy counterpart): multi-leaf key-value sort.

    Extends ``jax.lax.sort_key_val`` across multi-leaf ``Xtructurable`` dataclasses,
    arrays, or arbitrary multi-payload PyTrees via a single ``jax.lax.sort`` pass
    returning sorted keys directly without re-gathering keys from the permutation.
    """
    keys_arr = jnp.asarray(keys)
    if keys_arr.ndim < 1:
        raise ValueError(f"`keys` must be at least 1D, got shape {keys_arr.shape}.")
    batch_shape = keys_arr.shape
    norm_axis = _normalize_axis(axis, len(batch_shape))
    normalized_leaves, treedef = normalize_batch_payload(data, batch_shape, "sort_by_key")

    if keys_arr.shape[norm_axis] == 0:
        return keys_arr, jax.tree_util.tree_unflatten(treedef, normalized_leaves)

    sorted_keys, perm = _sort_keys_with_perm(
        keys_arr, norm_axis, descending=descending, stable=stable
    )
    out_leaves = map_payload_leaves(
        normalized_leaves, lambda x: _gather_by_indices(x, perm, norm_axis)
    )
    return sorted_keys, jax.tree_util.tree_unflatten(treedef, out_leaves)


def topk(
    keys: ArrayLike,
    data: _TreeT,
    k: int,
    *,
    axis: int = -1,
    largest: bool = True,
) -> tuple[jax.Array, _TreeT]:
    """Xtructure extension (no direct numpy/jax.numpy counterpart): multi-leaf top-k selection.

    Extends ``jax.lax.top_k`` across multi-leaf ``Xtructurable`` dataclasses,
    arrays, or arbitrary multi-payload PyTrees by extracting top-``k`` indices
    along the batch ``axis`` once, supporting ``largest=False`` without
    signed/unsigned inversion overflow.
    """
    keys_arr = jnp.asarray(keys)
    if keys_arr.ndim < 1:
        raise ValueError(f"`keys` must be at least 1D, got shape {keys_arr.shape}.")
    batch_shape = keys_arr.shape
    norm_axis = _normalize_axis(axis, len(batch_shape))
    if isinstance(k, bool):
        raise TypeError(f"`k` must be an integer, got {k!r}.")
    k_int = operator.index(k)
    if k_int < 0 or k_int > keys_arr.shape[norm_axis]:
        raise ValueError(
            f"`k`={k_int} must be in [0, {keys_arr.shape[norm_axis]}] along axis {axis}."
        )
    normalized_leaves, treedef = normalize_batch_payload(data, batch_shape, "topk")
    if k_int == 0:
        empty_idx = jnp.zeros((0,), dtype=jnp.int32)
        out_leaves = map_payload_leaves(
            normalized_leaves, lambda x: jnp.take(x, empty_idx, axis=norm_axis)
        )
        return (
            jnp.take(keys_arr, empty_idx, axis=norm_axis),
            jax.tree_util.tree_unflatten(treedef, out_leaves),
        )

    top_keys, indices = _topk_indices(keys_arr, k_int, norm_axis, largest=largest)
    out_leaves = map_payload_leaves(
        normalized_leaves, lambda x: _gather_by_indices(x, indices, norm_axis)
    )
    return top_keys, jax.tree_util.tree_unflatten(treedef, out_leaves)
