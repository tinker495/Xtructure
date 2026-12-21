from __future__ import annotations

import operator
from typing import Any, Callable, Literal, Union

import jax
import jax.numpy as jnp
import numpy as np
from jax.typing import ArrayLike

from xtructure.core.dtype_facts import DTypeKind, dtype_kind


def _widen_narrow_index(arr: jax.Array) -> jax.Array:
    """Widen narrow (<32-bit) integer indices while preserving signedness."""
    if arr.dtype.itemsize >= 4:
        return arr
    target_dtype = jnp.uint32 if jnp.issubdtype(arr.dtype, jnp.unsignedinteger) else jnp.int32
    return arr.astype(target_dtype)


def _resolve_update_indices(
    batch_shape: tuple[int, ...],
    indices: Union[ArrayLike, tuple[ArrayLike, ...]],
    condition: ArrayLike,
    *,
    unique_indices: bool = False,
) -> jax.Array | None:
    """Resolve first-True-wins scatter indices once for a shared ``batch_shape``."""
    in_bounds: jax.Array | None = None
    if isinstance(indices, tuple):
        if not indices:
            raise ValueError("`indices` tuple must be non-empty.")
        flat_batch_size = int(np.prod(batch_shape))
        coord_arrays: list[jax.Array] = []
        bounds_mask: jax.Array | None = None
        for axis_idx, dim in zip(indices, batch_shape, strict=True):
            coord = _widen_narrow_index(jnp.asarray(axis_idx))
            if jnp.issubdtype(coord.dtype, jnp.unsignedinteger):
                axis_ok = coord < jnp.asarray(dim, dtype=coord.dtype)
            else:
                axis_ok = (coord >= 0) & (coord < jnp.asarray(dim, dtype=coord.dtype))
            bounds_mask = axis_ok if bounds_mask is None else (bounds_mask & axis_ok)
            coord_arrays.append(coord)
        in_bounds = bounds_mask
        raveled_indices = jnp.ravel_multi_index(tuple(coord_arrays), batch_shape, mode="clip")
    else:
        flat_batch_size = batch_shape[0]
        raveled_indices = jnp.asarray(indices)

    condition_arr = jnp.asarray(condition, dtype=jnp.bool_)
    num_updates = condition_arr.size
    if num_updates == 0:
        return None

    indices_array = _widen_narrow_index(jnp.reshape(raveled_indices, (num_updates,)))
    index_dtype = indices_array.dtype
    invalid_index = jnp.array(flat_batch_size, dtype=index_dtype)
    sentinel_value = jnp.array(num_updates, dtype=index_dtype)
    if index_dtype == jnp.uint64:
        # JAX can narrow scatter indices for small tables. Drop wide invalid
        # keys before their low bits can alias a writable row.
        indices_array = jnp.minimum(indices_array, invalid_index)

    if in_bounds is not None:
        in_bounds_flat = jnp.reshape(in_bounds, (num_updates,))
        condition_arr = _where_no_broadcast(
            condition_arr, in_bounds_flat, jnp.zeros_like(in_bounds_flat)
        )

    invalid_fill = jnp.full_like(indices_array, invalid_index)
    keys = _where_no_broadcast(condition_arr, indices_array, invalid_fill)
    if unique_indices:
        return keys
    if jnp.issubdtype(index_dtype, jnp.unsignedinteger) and flat_batch_size >= 4 * num_updates:
        # A stable key/lane sort uses batch-sized storage. Keep the dense
        # scatter-min path when its destination map is smaller than the sort buffers.
        lanes = jnp.argsort(keys, stable=True)
        sorted_keys = keys[lanes]
        first = jnp.concatenate(
            (jnp.ones((1,), dtype=jnp.bool_), sorted_keys[1:] != sorted_keys[:-1])
        )
        first_in_batch = jnp.zeros_like(condition_arr).at[lanes].set(first)
        return _where_no_broadcast(condition_arr & first_in_batch, indices_array, invalid_fill)

    update_order = jnp.arange(num_updates, dtype=index_dtype)
    true_positions = _where_no_broadcast(
        condition_arr, update_order, jnp.full_like(update_order, sentinel_value)
    )
    first_true_pos = jnp.full((flat_batch_size + 1,), sentinel_value, dtype=index_dtype)
    first_true_pos = first_true_pos.at[keys].min(true_positions, mode="drop")
    first_true_for_updates = jnp.take(first_true_pos, indices_array, mode="clip")
    apply_mask = condition_arr & (first_true_for_updates == update_order)
    return _where_no_broadcast(apply_mask, indices_array, invalid_fill)


def _apply_resolved_update(
    original_array: jax.Array,
    safe_indices: jax.Array | None,
    batch_rank: int,
    values_to_set: Any,
) -> jax.Array:
    """Apply precomputed ``safe_indices`` from ``_resolve_update_indices`` to ``original_array``."""
    if safe_indices is None:
        return original_array
    value_array = jnp.asarray(values_to_set, dtype=original_array.dtype)
    if batch_rank > 1:
        batch_shape = original_array.shape[:batch_rank]
        item_shape = original_array.shape[batch_rank:]
        flat_batch_size = int(np.prod(batch_shape))
        reshaped_array = original_array.reshape((flat_batch_size, *item_shape))
        return (
            reshaped_array.at[safe_indices]
            .set(value_array, mode="drop")
            .reshape(original_array.shape)
        )
    return original_array.at[safe_indices].set(value_array, mode="drop")


def _update_array_on_condition(
    original_array: jnp.ndarray,
    indices: Union[jnp.ndarray, tuple[jnp.ndarray, ...]],
    condition: jnp.ndarray,
    values_to_set: Any,
    *,
    unique_indices: bool = False,
) -> jnp.ndarray:
    """
    Sets values in an array based on a condition, ensuring "first True wins"
    for duplicate indices.

    This is an internal utility function for array-level conditional updates.

    ``unique_indices=True`` is the caller's promise that no index is selected
    twice by ``condition``; the update is then a single masked scatter and skips
    the first-true-wins resolution. Sparse unsigned row updates elect the first
    active writer in batch-sized storage.
    """
    batch_rank = len(indices) if isinstance(indices, tuple) else 1
    if batch_rank == 0:
        raise ValueError("`indices` tuple must be non-empty.")
    if original_array.ndim < batch_rank:
        raise ValueError(
            f"`original_array` ndim {original_array.ndim} must be at least batch rank {batch_rank}."
        )
    safe_indices = _resolve_update_indices(
        original_array.shape[:batch_rank],
        indices,
        condition,
        unique_indices=unique_indices,
    )
    return _apply_resolved_update(original_array, safe_indices, batch_rank, values_to_set)


def _where_no_broadcast(
    condition: jnp.ndarray,
    true_values: jnp.ndarray,
    false_values: jnp.ndarray,
) -> jnp.ndarray:
    """Apply jnp.where while enforcing identical shapes to avoid implicit broadcasting."""
    condition = jnp.asarray(condition, dtype=jnp.bool_)
    true_values = jnp.asarray(true_values)
    false_values = jnp.asarray(false_values)

    if condition.shape != true_values.shape:
        raise ValueError(
            f"`condition` shape {condition.shape} must match `true_values` shape {true_values.shape} "
            "to avoid broadcasting."
        )
    if true_values.shape != false_values.shape:
        raise ValueError(
            f"`true_values` shape {true_values.shape} must match `false_values` shape "
            f"{false_values.shape} to avoid broadcasting."
        )

    if true_values.dtype != false_values.dtype:
        raise ValueError(
            f"`true_values` dtype {true_values.dtype} must match `false_values` dtype "
            f"{false_values.dtype} to avoid implicit casting."
        )

    return jnp.where(condition, true_values, false_values)


def _normalize_axis(axis: int, ndim: int) -> int:
    """Normalize ``axis`` against ``ndim`` and validate bounds."""
    if isinstance(axis, bool):
        raise TypeError(f"axis must be an integer, got {axis!r}.")
    axis_int = operator.index(axis)
    if axis_int < -ndim or axis_int >= ndim:
        raise ValueError(f"axis {axis} is out of bounds for array of dimension {ndim}.")
    return axis_int if axis_int >= 0 else axis_int + ndim


def _order_reversing_key(keys: jax.Array) -> jax.Array:
    """Transform ``keys`` so descending order maps to ascending order without overflow."""
    kind = dtype_kind(keys.dtype)
    if kind is DTypeKind.BOOL:
        return jnp.logical_not(keys)
    if kind is DTypeKind.UINT or kind is DTypeKind.INT:
        return jnp.bitwise_not(keys)
    if kind is DTypeKind.FLOAT:
        return -keys
    raise AssertionError(f"Unhandled DType Kind: {kind!r}")


def _compact_positions(mask: ArrayLike, out_size: int) -> tuple[jax.Array, jax.Array]:
    """Compute stable scatter destinations and valid count for 1D boolean compaction."""
    mask_arr = jnp.asarray(mask, dtype=jnp.bool_)
    if mask_arr.ndim != 1:
        raise ValueError(f"`mask` must be 1D, got shape {mask_arr.shape}.")
    if out_size < 0:
        raise ValueError(f"`size` must be non-negative, got {out_size}.")
    n = mask_arr.shape[0]
    if n == 0 or out_size == 0:
        return jnp.full((n,), out_size, dtype=jnp.int32), jnp.int32(0)
    prefix = jnp.cumsum(mask_arr, dtype=jnp.int32)
    count = jnp.minimum(prefix[-1], jnp.int32(out_size))
    dst = jnp.where(mask_arr, prefix - jnp.int32(1), jnp.int32(out_size))
    return dst, count


def _compact_array_with_dst(
    data_arr: jax.Array,
    dst: jax.Array,
    out_size: int,
    fill_value: Any = None,
) -> jax.Array:
    """Compact one array along axis 0 using precomputed scatter destinations ``dst``."""
    fv = jnp.asarray(0 if fill_value is None else fill_value, dtype=data_arr.dtype)
    out = jnp.broadcast_to(fv, (out_size, *data_arr.shape[1:])).astype(data_arr.dtype)
    if data_arr.shape[0] > 0 and out_size > 0:
        out = out.at[dst].set(data_arr, unique_indices=True, mode="drop")
    return out


def _sort_keys_with_perm(
    keys_arr: jax.Array,
    norm_axis: int,
    *,
    descending: bool,
    stable: bool,
) -> tuple[jax.Array, jax.Array]:
    """Sort ``keys_arr`` along ``norm_axis`` once via ``jax.lax.sort`` returning ``(sorted_keys, perm)``."""
    n = keys_arr.shape[norm_axis]
    if n == 0:
        return keys_arr, jnp.zeros(keys_arr.shape, dtype=jnp.int32)
    idx_shape = [1] * keys_arr.ndim
    idx_shape[norm_axis] = n
    idx = jnp.broadcast_to(jnp.arange(n, dtype=jnp.int32).reshape(idx_shape), keys_arr.shape)
    if descending:
        rev_keys = jax.lax.rev(keys_arr, dimensions=[norm_axis])
        rev_idx = jax.lax.rev(idx, dimensions=[norm_axis])
        sorted_rev_keys, sorted_rev_idx = jax.lax.sort(
            (rev_keys, rev_idx), dimension=norm_axis, is_stable=stable, num_keys=1
        )
        return (
            jax.lax.rev(sorted_rev_keys, dimensions=[norm_axis]),
            jax.lax.rev(sorted_rev_idx, dimensions=[norm_axis]),
        )
    sorted_keys, perm = jax.lax.sort(
        (keys_arr, idx), dimension=norm_axis, is_stable=stable, num_keys=1
    )
    return sorted_keys, perm


def _gather_by_indices(data_arr: jax.Array, indices: jax.Array, axis: int) -> jax.Array:
    """Gather in-bounds sort or top-k indices along a normalized batch axis."""
    if indices.ndim == 1:
        return jnp.take(data_arr, indices, axis=axis, mode="clip")
    # Singleton payload axes let JAX gather whole slices with one index per key.
    return jnp.take_along_axis(
        data_arr,
        indices.reshape(indices.shape + (1,) * (data_arr.ndim - indices.ndim)),
        axis=axis,
        mode="clip",
        wrap_negative_indices=False,
    )


def _topk_indices(
    keys_arr: jax.Array, k: int, norm_axis: int, *, largest: bool
) -> tuple[jax.Array, jax.Array]:
    """Return ``(top_keys, indices)`` along ``norm_axis`` using ``jax.lax.top_k``."""
    work_keys = keys_arr if largest else _order_reversing_key(keys_arr)
    if norm_axis == keys_arr.ndim - 1:
        _, indices = jax.lax.top_k(work_keys, k)
    else:
        moved = jnp.moveaxis(work_keys, norm_axis, -1)
        _, moved_indices = jax.lax.top_k(moved, k)
        indices = jnp.moveaxis(moved_indices, -1, norm_axis)
    return _gather_by_indices(keys_arr, indices, norm_axis), indices


_SEGMENT_REDUCERS = {
    "sum": jax.ops.segment_sum,
    "min": jax.ops.segment_min,
    "max": jax.ops.segment_max,
}


def _validate_segment_ids(
    length: int, segment_ids: ArrayLike, num_segments: int | None = None
) -> jax.Array:
    """Validate 1D integer ``segment_ids`` matching ``length``."""
    seg = jnp.asarray(segment_ids)
    if seg.ndim != 1:
        raise ValueError(f"`segment_ids` must be 1D, got shape {seg.shape}.")
    if not jnp.issubdtype(seg.dtype, jnp.integer):
        raise TypeError(f"`segment_ids` must have an integer dtype, got {seg.dtype}.")
    if seg.shape[0] != length:
        raise ValueError(
            f"`segment_ids` length {seg.shape[0]} must match data leading length {length}."
        )
    if num_segments is not None:
        if isinstance(num_segments, bool):
            raise TypeError(f"`num_segments` must be an integer, got {num_segments!r}.")
        num_seg_int = operator.index(num_segments)
        if num_seg_int < 0:
            raise ValueError(f"`num_segments` must be non-negative, got {num_seg_int}.")
    return seg


def _segment_reduce_array(
    op: Literal["sum", "min", "max"],
    data: ArrayLike,
    segment_ids: ArrayLike,
    num_segments: int,
    *,
    indices_are_sorted: bool = False,
    bucket_size: int | None = None,
) -> jax.Array:
    """Apply a segmented reduction (sum/min/max) along axis 0 of ``data``."""
    reducer = _SEGMENT_REDUCERS.get(op)
    if reducer is None:
        raise ValueError(f"Unsupported segment reduction op {op!r}; expected sum, min, or max.")
    data_arr = jnp.asarray(data)
    if data_arr.ndim < 1:
        raise ValueError(f"`data` must be at least 1D, got shape {data_arr.shape}.")
    seg = _validate_segment_ids(data_arr.shape[0], segment_ids, num_segments)
    num_seg_int = operator.index(num_segments)
    if num_seg_int == 0:
        return jnp.empty((0, *data_arr.shape[1:]), dtype=data_arr.dtype)
    return reducer(
        data_arr,
        seg,
        num_segments=num_seg_int,
        indices_are_sorted=indices_are_sorted,
        bucket_size=bucket_size,
    )


def _segmented_scan_tree(
    data: Any,
    length: int,
    segment_ids: ArrayLike,
    fn: Callable[[Any, Any], Any],
    *,
    reverse: bool = False,
) -> Any:
    """Run a parallel O(log N) Blelloch head-flag segmented scan over PyTree ``data``."""
    seg = _validate_segment_ids(length, segment_ids)
    if length <= 1:
        return data
    if reverse:
        head_flag = jnp.concatenate([seg[:-1] != seg[1:], jnp.ones((1,), dtype=jnp.bool_)])
    else:
        head_flag = jnp.concatenate([jnp.ones((1,), dtype=jnp.bool_), seg[1:] != seg[:-1]])

    def _combine(
        left: tuple[Any, jax.Array], right: tuple[Any, jax.Array]
    ) -> tuple[Any, jax.Array]:
        val_a, flag_a = left
        val_b, flag_b = right
        combined = fn(val_a, val_b)
        out_val = jax.tree_util.tree_map(
            lambda b, c: jnp.where(flag_b.reshape(flag_b.shape + (1,) * (b.ndim - 1)), b, c),
            val_b,
            combined,
        )
        return out_val, jnp.logical_or(flag_a, flag_b)

    scanned, _ = jax.lax.associative_scan(_combine, (data, head_flag), axis=0, reverse=reverse)
    return scanned


def _segmented_sort_perm(
    keys: ArrayLike,
    segment_ids: ArrayLike,
    *,
    descending: bool = False,
    stable: bool = True,
) -> tuple[jax.Array, jax.Array]:
    """Compute a single-pass lexicographic (segment_ids, keys) permutation."""
    keys_arr = jnp.asarray(keys)
    if keys_arr.ndim != 1:
        raise ValueError(f"`keys` must be 1D for segmented_sort, got shape {keys_arr.shape}.")
    seg = _validate_segment_ids(keys_arr.shape[0], segment_ids)
    n = keys_arr.shape[0]
    if n == 0:
        return keys_arr, jnp.zeros((0,), dtype=jnp.int32)
    sort_keys = _order_reversing_key(keys_arr) if descending else keys_arr
    lanes = jnp.arange(n, dtype=jnp.int32)
    _, _, perm = jax.lax.sort((seg, sort_keys, lanes), dimension=0, num_keys=2, is_stable=stable)
    return _gather_by_indices(keys_arr, perm, 0), perm
