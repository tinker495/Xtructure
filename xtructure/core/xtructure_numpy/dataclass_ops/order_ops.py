"""Compaction, sorting, and top-k operations for xtructure dataclasses."""

from __future__ import annotations

import operator
from typing import TypeVar

import jax
import jax.numpy as jnp
from jax.typing import ArrayLike

from xtructure.core.array_ops import (
    _compact_positions,
    _gather_by_indices,
    _normalize_axis,
    _topk_indices,
)
from xtructure.core.protocol import Xtructurable
from xtructure.core.structuredtype import StructuredType

T = TypeVar("T", bound=Xtructurable)


def compact(
    dataclass_instance: T,
    mask: ArrayLike,
    *,
    size: int | None = None,
    fill_value: T | None = None,
) -> tuple[T, jax.Array]:
    """Compact active rows of a 1D-batched dataclass in order and return ``(compacted, count)``."""
    if dataclass_instance.structured_type != StructuredType.BATCHED:
        raise ValueError("`compact` requires a BATCHED xtructure dataclass.")
    if len(dataclass_instance.shape) != 1:
        raise ValueError(f"`compact` requires a 1D batch shape, got {dataclass_instance.shape}.")
    n = dataclass_instance.shape[0]
    mask_arr = jnp.asarray(mask, dtype=jnp.bool_)
    if mask_arr.ndim != 1:
        raise ValueError(f"`mask` must be 1D, got shape {mask_arr.shape}.")
    if mask_arr.shape[0] != n:
        raise ValueError(f"`mask` length {mask_arr.shape[0]} must match batch length {n}.")

    if size is not None:
        if isinstance(size, bool):
            raise TypeError(f"`size` must be an integer or None, got {size!r}.")
        out_size = operator.index(size)
    else:
        out_size = n

    dst, count = _compact_positions(mask_arr, out_size)

    if fill_value is None:
        base = type(dataclass_instance).default((out_size,))
    else:
        if type(fill_value) is not type(dataclass_instance):
            raise TypeError(
                "`fill_value` must have the same dataclass type as `data` "
                f"({type(dataclass_instance).__name__}), got {type(fill_value).__name__}."
            )
        if fill_value.structured_type != StructuredType.SINGLE:
            raise ValueError("`fill_value` for an xtructure dataclass must be a SINGLE instance.")
        base = fill_value._map_data(
            lambda x: jnp.broadcast_to(x[None, ...], (out_size, *x.shape)).astype(x.dtype)
        )

    if n > 0 and out_size > 0:
        compacted = base._map_data(
            lambda b, x: b.at[dst].set(x, unique_indices=True, mode="drop"),
            dataclass_instance,
        )
    else:
        compacted = base
    return compacted, count


def sort_by_key(
    keys: ArrayLike,
    dataclass_instance: T,
    *,
    axis: int = 0,
    descending: bool = False,
    stable: bool = True,
) -> tuple[jax.Array, T]:
    """Sort all leaves of ``dataclass_instance`` using one permutation of ``keys``."""
    if dataclass_instance.structured_type != StructuredType.BATCHED:
        raise ValueError("`sort_by_key` requires a BATCHED xtructure dataclass.")
    keys_arr = jnp.asarray(keys)
    batch_shape = dataclass_instance.shape
    if keys_arr.shape != batch_shape:
        raise ValueError(
            f"`keys` shape {keys_arr.shape} must match dataclass batch shape {batch_shape}."
        )
    norm_axis = _normalize_axis(axis, len(batch_shape))
    if keys_arr.shape[norm_axis] == 0:
        return keys_arr, dataclass_instance

    perm = jnp.argsort(keys_arr, axis=norm_axis, stable=stable, descending=descending)
    sorted_keys = jnp.take_along_axis(keys_arr, perm, axis=norm_axis)
    sorted_dc = dataclass_instance._map_data(
        lambda x: _gather_by_indices(x, perm, norm_axis, keys_arr.ndim)
    )
    return sorted_keys, sorted_dc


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
