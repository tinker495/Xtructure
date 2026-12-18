"""Compaction, sorting, and top-k operations for xtructure dataclasses and PyTrees."""

from __future__ import annotations

import operator
from typing import Any, TypeVar

import jax
import jax.numpy as jnp
import numpy as np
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
from xtructure.core.structuredtype import StructuredType

T = TypeVar("T", bound=Xtructurable)
_TreeT = TypeVar("_TreeT")


def _is_payload_leaf(node: Any) -> bool:
    return node is None or isinstance(node, Xtructurable)


def _flatten_payload(data: Any) -> tuple[list[Any], jax.tree_util.PyTreeDef]:
    if isinstance(data, Xtructurable):
        return jax.tree_util.tree_flatten(data, is_leaf=_is_payload_leaf)
    if isinstance(data, (jax.Array, np.ndarray)):
        return jax.tree_util.tree_flatten(jnp.asarray(data))
    if isinstance(data, (list, tuple)) and data:
        if all(
            not isinstance(item, (Xtructurable, jax.Array, np.ndarray, list, tuple, dict))
            and item is not None
            and np.ndim(item) == 0
            for item in data
        ):
            return jax.tree_util.tree_flatten(jnp.asarray(data))
    return jax.tree_util.tree_flatten(data, is_leaf=_is_payload_leaf)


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
    """Compact active rows of a 1D-batched dataclass, array, or PyTree and return ``(compacted, count)``."""
    leaves, treedef = _flatten_payload(data)
    if not leaves or all(leaf is None for leaf in leaves):
        raise ValueError("`compact` requires a non-empty payload.")

    mask_arr = jnp.asarray(mask, dtype=jnp.bool_)
    if mask_arr.ndim != 1:
        raise ValueError(f"`mask` must be 1D, got shape {mask_arr.shape}.")
    n = mask_arr.shape[0]

    normalized_leaves: list[Any] = []
    for leaf in leaves:
        if leaf is None:
            normalized_leaves.append(None)
        elif isinstance(leaf, Xtructurable):
            if leaf.structured_type != StructuredType.BATCHED:
                raise ValueError("`compact` requires a BATCHED xtructure dataclass.")
            if len(leaf.shape) != 1:
                raise ValueError(f"`compact` requires a 1D batch shape, got {leaf.shape}.")
            if leaf.shape[0] != n:
                raise ValueError(f"`mask` length {n} must match batch length {leaf.shape[0]}.")
            normalized_leaves.append(leaf)
        else:
            leaf_arr = jnp.asarray(leaf)
            if leaf_arr.ndim < 1:
                raise ValueError(f"`data` leaf must be at least 1D, got shape {leaf_arr.shape}.")
            if leaf_arr.shape[0] != n:
                raise ValueError(
                    f"`data` leading length {leaf_arr.shape[0]} must match `mask` length {n}."
                )
            normalized_leaves.append(leaf_arr)

    if size is not None:
        if isinstance(size, bool):
            raise TypeError(f"`size` must be an integer or None, got {size!r}.")
        out_size = operator.index(size)
    else:
        out_size = n

    if fill_value is None:
        fill_leaves: list[Any] = [None] * len(normalized_leaves)
    else:
        fill_leaves, fill_treedef = jax.tree_util.tree_flatten(fill_value, is_leaf=_is_payload_leaf)
        if fill_treedef != treedef:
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
    """Sort all leaves of a dataclass, array, or PyTree using one permutation of ``keys``."""
    keys_arr = jnp.asarray(keys)
    if keys_arr.ndim < 1:
        raise ValueError(f"`keys` must be at least 1D, got shape {keys_arr.shape}.")
    batch_shape = keys_arr.shape
    norm_axis = _normalize_axis(axis, len(batch_shape))

    leaves, treedef = _flatten_payload(data)
    if not leaves or all(leaf is None for leaf in leaves):
        raise ValueError("`sort_by_key` requires a non-empty payload.")

    normalized_leaves: list[Any] = []
    for leaf in leaves:
        if leaf is None:
            normalized_leaves.append(None)
        elif isinstance(leaf, Xtructurable):
            if leaf.structured_type != StructuredType.BATCHED:
                raise ValueError("`sort_by_key` requires a BATCHED xtructure dataclass.")
            if leaf.shape != batch_shape:
                raise ValueError(
                    f"`keys` shape {batch_shape} must match dataclass batch shape {leaf.shape}."
                )
            normalized_leaves.append(leaf)
        else:
            leaf_arr = jnp.asarray(leaf)
            if (
                leaf_arr.ndim < len(batch_shape)
                or leaf_arr.shape[: len(batch_shape)] != batch_shape
            ):
                raise ValueError(
                    f"`data` leading shape {leaf_arr.shape[: len(batch_shape)]} "
                    f"must match `keys` shape {batch_shape}."
                )
            normalized_leaves.append(leaf_arr)

    if keys_arr.shape[norm_axis] == 0:
        return keys_arr, jax.tree_util.tree_unflatten(treedef, normalized_leaves)

    sorted_keys, perm = _sort_keys_with_perm(
        keys_arr, norm_axis, descending=descending, stable=stable
    )
    out_leaves: list[Any] = []
    for leaf in normalized_leaves:
        if leaf is None:
            out_leaves.append(None)
        elif isinstance(leaf, Xtructurable):
            out_leaves.append(
                leaf._map_data(lambda x: _gather_by_indices(x, perm, norm_axis, keys_arr.ndim))
            )
        else:
            out_leaves.append(_gather_by_indices(leaf, perm, norm_axis, keys_arr.ndim))

    return sorted_keys, jax.tree_util.tree_unflatten(treedef, out_leaves)


def topk(
    keys: ArrayLike,
    dataclass_instance: T,
    k: int,
    *,
    axis: int = -1,
    largest: bool = True,
) -> tuple[jax.Array, T]:
    """Select the top ``k`` items of ``(keys, dataclass_instance)`` along a batch axis."""
    if dataclass_instance.structured_type != StructuredType.BATCHED:
        raise ValueError("`topk` requires a BATCHED xtructure dataclass.")
    keys_arr = jnp.asarray(keys)
    batch_shape = dataclass_instance.shape
    if keys_arr.shape != batch_shape:
        raise ValueError(
            f"`keys` shape {keys_arr.shape} must match dataclass batch shape {batch_shape}."
        )
    norm_axis = _normalize_axis(axis, len(batch_shape))
    if isinstance(k, bool):
        raise TypeError(f"`k` must be an integer, got {k!r}.")
    k_int = operator.index(k)
    if k_int < 0 or k_int > keys_arr.shape[norm_axis]:
        raise ValueError(
            f"`k`={k_int} must be in [0, {keys_arr.shape[norm_axis]}] along axis {axis}."
        )
    if k_int == 0:
        empty_idx = jnp.zeros((0,), dtype=jnp.int32)
        return (
            jnp.take(keys_arr, empty_idx, axis=norm_axis),
            dataclass_instance._map_data(lambda x: jnp.take(x, empty_idx, axis=norm_axis)),
        )

    top_keys, indices = _topk_indices(keys_arr, k_int, norm_axis, largest=largest)
    top_dc = dataclass_instance._map_data(
        lambda x: _gather_by_indices(x, indices, norm_axis, keys_arr.ndim)
    )
    return top_keys, top_dc
