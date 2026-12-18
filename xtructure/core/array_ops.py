from __future__ import annotations

import operator
from typing import Any, Callable, Literal, Union

import jax
import jax.numpy as jnp
import numpy as np
from jax.typing import ArrayLike

from xtructure.core.dtype_facts import DTypeKind, dtype_kind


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
    # For advanced indexing, reshape the array to flatten the batch dimensions
    # and compute on the flattened version, then reshape back.
    if isinstance(indices, tuple) and hasattr(original_array, "shape"):
        batch_rank = len(indices)
        batch_shape = original_array.shape[:batch_rank]
        item_shape = original_array.shape[batch_rank:]

        flat_batch_size = np.prod(batch_shape).item()
        reshaped_array = original_array.reshape((flat_batch_size, *item_shape))

        raveled_indices = jnp.ravel_multi_index(indices, batch_shape, mode="clip")

        result = _update_array_on_condition(
            reshaped_array,
            raveled_indices,
            condition,
            values_to_set,
            unique_indices=unique_indices,
        )
        return result.reshape(original_array.shape)

    condition = jnp.asarray(condition, dtype=jnp.bool_)
    num_updates = condition.size
    if num_updates == 0:
        return original_array

    indices_array = jnp.asarray(indices)
    indices_array = jnp.reshape(indices_array, (num_updates,))
    index_dtype = indices_array.dtype
    invalid_index = jnp.array(original_array.shape[0], dtype=index_dtype)
    sentinel_value = jnp.array(num_updates, dtype=index_dtype)
    if index_dtype == jnp.uint64:
        # JAX can narrow scatter indices for small tables. Drop wide invalid
        # keys before their low bits can alias a writable row.
        indices_array = jnp.minimum(indices_array, invalid_index)

    invalid_fill = jnp.full_like(indices_array, invalid_index)
    keys = _where_no_broadcast(condition, indices_array, invalid_fill)
    if unique_indices:
        safe_indices = keys
    elif (
        jnp.issubdtype(index_dtype, jnp.unsignedinteger)
        and original_array.shape[0] >= 4 * num_updates
    ):
        # A stable key/lane sort uses batch-sized storage. Keep the dense
        # scatter-min path when its destination map is smaller than the sort buffers.
        lanes = jnp.argsort(keys, stable=True)
        sorted_keys = keys[lanes]
        first = jnp.concatenate(
            (jnp.ones((1,), dtype=jnp.bool_), sorted_keys[1:] != sorted_keys[:-1])
        )
        first_in_batch = jnp.zeros_like(condition).at[lanes].set(first)
        safe_indices = _where_no_broadcast(condition & first_in_batch, indices_array, invalid_fill)
    else:
        update_order = jnp.arange(num_updates, dtype=index_dtype)
        true_positions = _where_no_broadcast(
            condition, update_order, jnp.full_like(update_order, sentinel_value)
        )
        first_true_pos = jnp.full((original_array.shape[0] + 1,), sentinel_value, dtype=index_dtype)
        first_true_pos = first_true_pos.at[keys].min(true_positions, mode="drop")
        first_true_for_updates = jnp.take(first_true_pos, indices_array, mode="clip")
        apply_mask = condition & (first_true_for_updates == update_order)
        safe_indices = _where_no_broadcast(apply_mask, indices_array, invalid_fill)

    value_array = jnp.asarray(values_to_set, dtype=original_array.dtype)

    return original_array.at[safe_indices].set(value_array, mode="drop")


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


def _compact_array(
    data: ArrayLike,
    mask: ArrayLike,
    *,
    size: int | None = None,
    fill_value: Any = None,
) -> tuple[jax.Array, jax.Array]:
    """Compact elements of ``data`` where ``mask`` is True along axis 0."""
    data_arr = jnp.asarray(data)
    if data_arr.ndim < 1:
        raise ValueError(f"`data` must be at least 1D, got shape {data_arr.shape}.")
    mask_arr = jnp.asarray(mask, dtype=jnp.bool_)
    if mask_arr.ndim != 1:
        raise ValueError(f"`mask` must be 1D, got shape {mask_arr.shape}.")
    if data_arr.shape[0] != mask_arr.shape[0]:
        raise ValueError(
            f"`data` leading length {data_arr.shape[0]} must match `mask` length {mask_arr.shape[0]}."
        )
    if size is not None:
        if isinstance(size, bool):
            raise TypeError(f"`size` must be an integer or None, got {size!r}.")
        out_size = operator.index(size)
    else:
        out_size = data_arr.shape[0]
    dst, count = _compact_positions(mask_arr, out_size)
    return _compact_array_with_dst(data_arr, dst, out_size, fill_value=fill_value), count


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


def _gather_by_indices(
    data_arr: jax.Array, indices: jax.Array, axis: int, key_ndim: int
) -> jax.Array:
    """Gather from ``data_arr`` using key-shaped ``indices`` along normalized ``axis``."""
    if key_ndim == 1 and axis == 0:
        return jnp.take(data_arr, indices, axis=0)
    expanded = indices
    for _ in range(data_arr.ndim - indices.ndim):
        expanded = expanded[..., None]
    target_shape = list(data_arr.shape)
    target_shape[axis] = indices.shape[axis]
    expanded = jnp.broadcast_to(expanded, tuple(target_shape))
    return jnp.take_along_axis(data_arr, expanded, axis=axis)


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
    top_keys = jnp.take_along_axis(keys_arr, indices, axis=norm_axis)
    return top_keys, indices


def _sort_by_key_array(
    keys: ArrayLike,
    data: ArrayLike,
    *,
    axis: int = 0,
    descending: bool = False,
    stable: bool = True,
) -> tuple[jax.Array, jax.Array]:
    """Sort ``data`` along ``axis`` according to ``keys``."""
    keys_arr = jnp.asarray(keys)
    data_arr = jnp.asarray(data)
    if keys_arr.ndim < 1:
        raise ValueError(f"`keys` must be at least 1D, got shape {keys_arr.shape}.")
    if data_arr.ndim < keys_arr.ndim or data_arr.shape[: keys_arr.ndim] != keys_arr.shape:
        raise ValueError(
            f"`data` leading shape {data_arr.shape[: keys_arr.ndim]} must match `keys` shape {keys_arr.shape}."
        )
    norm_axis = _normalize_axis(axis, keys_arr.ndim)
    if keys_arr.shape[norm_axis] == 0:
        return keys_arr, data_arr
    sorted_keys, perm = _sort_keys_with_perm(
        keys_arr, norm_axis, descending=descending, stable=stable
    )
    sorted_data = _gather_by_indices(data_arr, perm, norm_axis, keys_arr.ndim)
    return sorted_keys, sorted_data


def _topk_array(
    keys: ArrayLike,
    data: ArrayLike,
    k: int,
    *,
    axis: int = -1,
    largest: bool = True,
) -> tuple[jax.Array, jax.Array]:
    """Select the top ``k`` entries of ``(keys, data)`` along ``axis``."""
    keys_arr = jnp.asarray(keys)
    data_arr = jnp.asarray(data)
    if keys_arr.ndim < 1:
        raise ValueError(f"`keys` must be at least 1D, got shape {keys_arr.shape}.")
    if data_arr.ndim < keys_arr.ndim or data_arr.shape[: keys_arr.ndim] != keys_arr.shape:
        raise ValueError(
            f"`data` leading shape {data_arr.shape[: keys_arr.ndim]} must match `keys` shape {keys_arr.shape}."
        )
    norm_axis = _normalize_axis(axis, keys_arr.ndim)
    if isinstance(k, bool):
        raise TypeError(f"`k` must be an integer, got {k!r}.")
    k_int = operator.index(k)
    if k_int < 0 or k_int > keys_arr.shape[norm_axis]:
        raise ValueError(
            f"`k`={k_int} must be in [0, {keys_arr.shape[norm_axis]}] along axis {axis}."
        )
    if k_int == 0:
        empty_idx = jnp.zeros((0,), dtype=jnp.int32)
        return jnp.take(keys_arr, empty_idx, axis=norm_axis), jnp.take(
            data_arr, empty_idx, axis=norm_axis
        )
    top_keys, indices = _topk_indices(keys_arr, k_int, norm_axis, largest=largest)
    top_data = _gather_by_indices(data_arr, indices, norm_axis, keys_arr.ndim)
    return top_keys, top_data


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
    sorted_keys = jnp.take(keys_arr, perm, axis=0)
    return sorted_keys, perm


def _segmented_sort_array(
    keys: ArrayLike,
    data: ArrayLike,
    segment_ids: ArrayLike,
    *,
    descending: bool = False,
    stable: bool = True,
) -> tuple[jax.Array, jax.Array]:
    """Sort 1D ``keys`` and leading-axis ``data`` within each segment."""
    data_arr = jnp.asarray(data)
    if data_arr.ndim < 1:
        raise ValueError(f"`data` must be at least 1D, got shape {data_arr.shape}.")
    sorted_keys, perm = _segmented_sort_perm(
        keys, segment_ids, descending=descending, stable=stable
    )
    if data_arr.shape[0] != sorted_keys.shape[0]:
        raise ValueError(
            f"`data` leading length {data_arr.shape[0]} must match `keys` length {sorted_keys.shape[0]}."
        )
    return sorted_keys, jnp.take(data_arr, perm, axis=0)
