"""Segment reduction, segmented scan, and segmented sort operations for xtructure dataclasses."""

from __future__ import annotations

from typing import Callable, Literal, TypeVar

import jax
import jax.numpy as jnp
from jax.typing import ArrayLike

from xtructure.core.array_ops import (
    _segment_reduce_array,
    _segmented_scan_tree,
    _segmented_sort_perm,
    _validate_segment_ids,
)
from xtructure.core.protocol import Xtructurable
from xtructure.core.structuredtype import StructuredType

T = TypeVar("T", bound=Xtructurable)


def _require_1d_batched(dataclass_instance: Xtructurable, op_name: str) -> int:
    if dataclass_instance.structured_type != StructuredType.BATCHED:
        raise ValueError(f"`{op_name}` requires a BATCHED xtructure dataclass.")
    if len(dataclass_instance.shape) != 1:
        raise ValueError(f"`{op_name}` requires a 1D batch shape, got {dataclass_instance.shape}.")
    return dataclass_instance.shape[0]


def segment_reduce(
    op: Literal["sum", "min", "max"],
    dataclass_instance: T,
    segment_ids: ArrayLike,
    num_segments: int,
    *,
    indices_are_sorted: bool = False,
    bucket_size: int | None = None,
) -> T:
    """Apply a segmented reduction (sum/min/max) across all leaves of ``dataclass_instance``."""
    n = _require_1d_batched(dataclass_instance, f"segment_{op}")
    seg = _validate_segment_ids(n, segment_ids, num_segments)
    return dataclass_instance._map_data(
        lambda x: _segment_reduce_array(
            op,
            x,
            seg,
            num_segments,
            indices_are_sorted=indices_are_sorted,
            bucket_size=bucket_size,
        )
    )


def segmented_scan(
    dataclass_instance: T,
    segment_ids: ArrayLike,
    fn: Callable[[T, T], T],
    *,
    reverse: bool = False,
) -> T:
    """Run an associative segmented prefix scan across a 1D-batched dataclass."""
    n = _require_1d_batched(dataclass_instance, "segmented_scan")
    dataclass_instance.layout
    result = _segmented_scan_tree(dataclass_instance, n, segment_ids, fn, reverse=reverse)
    result.layout
    return result


def segmented_sort(
    keys: ArrayLike,
    dataclass_instance: T,
    segment_ids: ArrayLike,
    *,
    descending: bool = False,
    stable: bool = True,
) -> tuple[jax.Array, T]:
    """Sort ``dataclass_instance`` within segments using one permutation of ``keys``."""
    n = _require_1d_batched(dataclass_instance, "segmented_sort")
    keys_arr = jnp.asarray(keys)
    if keys_arr.shape != (n,):
        raise ValueError(f"`keys` shape {keys_arr.shape} must match dataclass batch shape {(n,)}.")
    sorted_keys, perm = _segmented_sort_perm(
        keys_arr, segment_ids, descending=descending, stable=stable
    )
    sorted_dc = dataclass_instance._map_data(lambda x: jnp.take(x, perm, axis=0))
    return sorted_keys, sorted_dc
