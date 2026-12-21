"""Row-major packing for Queue and Stack.

The store has one leaf so a functional update does not launch a kernel for
each value field. Read and write byte windows directly: reshaping the entire
store into short rows can force a second, tile-padded allocation.
"""

from __future__ import annotations

from functools import lru_cache, partial
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from .dtype_facts import SIZE_DTYPE
from .layout import get_type_layout
from .protocol import Xtructurable

_MAX_INDEX = int(np.iinfo(np.int32).max)
_GROUP_ROWS = 128
_WIDE_ROW_BYTES = 128
# Large, unaligned matrices can require a full-store copy for gathers and scatters.
_MAX_MATRIX_BYTES = 64 * 1024 * 1024
# Break power-of-two strides to avoid a second full-store copy during tiling.
_GROUP_PADDING = 8


class _LeafSpec(NamedTuple):
    offset: int
    nbytes: int
    dtype: Any
    inner_shape: tuple[int, ...]


class RowSpec(NamedTuple):
    row_bytes: int
    leaves: tuple[_LeafSpec, ...]
    treedef: Any


@lru_cache(maxsize=None)
def _row_spec_cached(value_class: Any, x64_enabled: bool) -> RowSpec:
    del x64_enabled
    template = jax.eval_shape(lambda: value_class.default((1,)))
    flat, treedef = jax.tree_util.tree_flatten(template)
    leaves = []
    offset = 0
    for leaf in flat:
        inner_shape = tuple(int(d) for d in leaf.shape[1:])
        count = int(np.prod(inner_shape, dtype=np.int64)) if inner_shape else 1
        nbytes = count * int(np.dtype(leaf.dtype).itemsize)
        leaves.append(_LeafSpec(offset, nbytes, leaf.dtype, inner_shape))
        offset += nbytes
    return RowSpec(row_bytes=offset, leaves=tuple(leaves), treedef=treedef)


def row_spec(value_class: Any) -> RowSpec:
    """Static per-leaf byte layout for one batch row of ``value_class``."""
    return _row_spec_cached(value_class, bool(jax.config.jax_enable_x64))


@lru_cache(maxsize=None)
def _static_default_row_cached(value_class: Any, x64_enabled: bool) -> np.uint8 | np.ndarray | None:
    del x64_enabled
    chunks: list[np.ndarray] = []

    def _collect(cls: Any, prefix_shape: tuple[int, ...]) -> bool:
        if cls.default.__func__ is not Xtructurable.default.__func__:
            return False
        for plan in get_type_layout(cls).adapter_field_plans:
            shape = prefix_shape + plan.storage_intrinsic_shape
            if plan.field_kind == "primitive":
                if plan.fill_value_factory is not None:
                    return False
                dtype = np.dtype(jax.dtypes.canonicalize_dtype(plan.declared_dtype))
                arr = np.full(shape, plan.fill_value, dtype=dtype)
                if arr.dtype == np.bool_:
                    arr = arr.astype(np.uint8)
                chunks.append(np.ascontiguousarray(arr).view(np.uint8).reshape(1, -1))
            elif plan.field_kind == "nested":
                if plan.nested_type is None or not _collect(plan.nested_type, shape):
                    return False
            else:
                return False
        return True

    if not _collect(value_class, (1,)):
        return None
    if not chunks:
        return np.uint8(0)
    row = np.concatenate(chunks, axis=1)
    if row.size == 0:
        return np.uint8(0)
    # Uniform default bytes (most commonly all zeros) collapse to a scalar literal
    # so XLA fuses read masking without materializing a constant row buffer.
    if bool(np.all(row == row.flat[0])):
        return np.uint8(row.flat[0])
    return row


def _default_row_value(value_class: type[Xtructurable]) -> np.uint8 | np.ndarray | jax.Array:
    cached = _static_default_row_cached(value_class, bool(jax.config.jax_enable_x64))
    if cached is not None:
        return cached
    return pack_rows(value_class, value_class.default((1,)))


def _check_items(value_class: type[Xtructurable], items: Xtructurable) -> None:
    if type(items) is not value_class:
        raise TypeError(f"Expected items of type {value_class.__name__}")
    if items.ndim > 1:
        raise ValueError("Expected a single item or a one-dimensional batch")


def pack_rows(value_class: type[Xtructurable], items: Xtructurable) -> jax.Array:
    """Pack a single item or a batch into ``uint8[batch, row_bytes]``."""
    batch = len(items)
    rows = []
    for leaf, spec in zip(jax.tree.leaves(items), row_spec(value_class).leaves, strict=True):
        if leaf.dtype == jnp.bool_:
            leaf = leaf.astype(jnp.uint8)
        rows.append(jax.lax.bitcast_convert_type(leaf, jnp.uint8).reshape(batch, spec.nbytes))
    if not rows:
        return jnp.empty((batch, 0), dtype=jnp.uint8)
    return jnp.concatenate(rows, axis=1)


def _scatter_rows(
    store: jax.Array, indices: jax.Array, rows: jax.Array, *, unique_indices: bool = False
) -> jax.Array:
    # A whole-row scatter lowers to a sequential loop on TPU. Broadcast byte
    # offsets so the update stays parallel without allocating an index per leaf.
    width = rows.shape[1]
    offsets = jnp.arange(width, dtype=jnp.int32)
    row = indices[:, None]
    if store.ndim == 1:
        coords = (row * width + offsets,)
    else:
        coords = row // _GROUP_ROWS, (row % _GROUP_ROWS) * width + offsets
    return store.at[coords].set(
        rows, mode="drop", unique_indices=unique_indices, wrap_negative_indices=False
    )


def _row_window(store: jax.Array, start: jax.Array, count: int, width: int) -> jax.Array:
    """Read contiguous rows without materializing a tiled copy of the full store."""
    if store.ndim == 1:
        data = jax.lax.dynamic_slice(
            store, (start * width,), (count * width,), allow_negative_indices=False
        )
        return data.reshape(count, width)

    # Even an unaligned first row must leave room for the complete window.
    groups = min(store.shape[0], 1 + (count + _GROUP_ROWS - 2) // _GROUP_ROWS)
    first = jnp.minimum(start // _GROUP_ROWS, store.shape[0] - groups)
    block = jax.lax.dynamic_slice_in_dim(store, first, groups, allow_negative_indices=False)
    rows = block[:, : _GROUP_ROWS * width].reshape(groups * _GROUP_ROWS, width)
    return jax.lax.dynamic_slice_in_dim(
        rows, start - first * _GROUP_ROWS, count, allow_negative_indices=False
    )


def _read_raw_window(
    store: jax.Array, capacity: int, start: jax.Array, count: int, width: int
) -> jax.Array:
    if store.shape == (capacity, width):
        return jax.lax.dynamic_slice(store, (start, jnp.int32(0)), (count, width))
    return _row_window(store, start, count, width)


def _normalize_valid(
    items: Xtructurable, batch: int, valid: int | jax.Array | None
) -> jax.Array | None:
    if valid is None:
        return None
    # Host counts may exceed the JAX default integer range before tracing.
    if isinstance(valid, np.ndarray) and valid.ndim == 0:
        valid = valid.item()
    if isinstance(valid, (int, np.integer)) and not isinstance(valid, bool):
        valid = min(max(int(valid), 0), batch)
    selector = jnp.asarray(valid)
    if selector.dtype == jnp.bool_:
        if items.ndim == 0 and selector.ndim == 0:
            selector = selector[None]
        if selector.shape != (batch,):
            raise ValueError(f"Expected a boolean mask of shape ({batch},)")
    elif not jnp.issubdtype(selector.dtype, jnp.integer):
        raise TypeError("Expected None, a boolean mask, or a scalar integer count")
    elif selector.ndim:
        raise ValueError("Expected a scalar integer count")
    return selector


def write_items(
    value_class: type[Xtructurable],
    capacity: int,
    store: jax.Array,
    start: jax.Array,
    items: Xtructurable,
    valid: int | jax.Array | None = None,
) -> tuple[jax.Array, jax.Array]:
    """Append all rows, a boolean mask, or a prefix count without exceeding capacity."""
    _check_items(value_class, items)
    batch = len(items)
    if not 0 <= capacity <= _MAX_INDEX or batch > _MAX_INDEX:
        raise ValueError("Batch and capacity must fit in int32")
    selector = _normalize_valid(items, batch, valid)
    if batch == 0 or capacity == 0:
        return store, jnp.minimum(start, SIZE_DTYPE(capacity))
    return _write_items_jit(capacity, store, start, items, selector)


@partial(jax.jit, static_argnums=(0,))
def _write_items_jit(
    capacity: int,
    store: jax.Array,
    start: jax.Array,
    items: Xtructurable,
    valid: jax.Array | None,
) -> tuple[jax.Array, jax.Array]:
    rows = pack_rows(type(items), items)
    base = jnp.minimum(start, SIZE_DTYPE(capacity)).astype(jnp.int32)
    free = capacity - base
    width = rows.shape[1]
    is_2d = store.shape == (capacity, width)

    if valid is None:
        if rows.shape[0] > capacity:
            rows = rows[:capacity]
        count = rows.shape[0]
        written = jnp.minimum(jnp.int32(count), free)
        rank = jnp.arange(count, dtype=jnp.int32)
        active = rank < written
        dst = base + rank
        is_sorted_hint = True
    elif valid.ndim:
        count = rows.shape[0]
        prefix = jnp.cumsum(valid, dtype=jnp.int32)
        written = jnp.minimum(prefix[-1], free)
        rank = jnp.arange(count, dtype=jnp.int32)
        active = valid & (prefix <= written)
        dst = base + (prefix - 1)
        is_sorted_hint = False
    else:
        if rows.shape[0] > capacity:
            rows = rows[:capacity]
        count = rows.shape[0]
        limit = min(count, int(jnp.iinfo(valid.dtype).max))
        clipped = jnp.clip(valid, valid.dtype.type(0), valid.dtype.type(limit))
        written = jnp.minimum(clipped.astype(jnp.int32), free)
        rank = jnp.arange(count, dtype=jnp.int32)
        active = rank < written
        dst = base + rank
        is_sorted_hint = True

    # A dynamic_update_slice would clamp an overflowing start backwards and overwrite
    # live rows; unique drop-scatter preserves earlier slots at near-slice cost.
    if is_2d:
        unique = capacity <= _MAX_INDEX - count
        oob = capacity + rank if unique else capacity
        target = jnp.where(active, dst, oob)
        updated = store.at[target].set(
            rows, mode="drop", unique_indices=unique, indices_are_sorted=unique and is_sorted_hint
        )
    else:
        # Distinct negative row indices keep dropped rows strictly out-of-bounds
        # (including unused group tail slots) and unique without int32 overflow.
        unique = width == 0 or store.ndim == 2 or count <= _MAX_INDEX // width
        oob = -(rank + 1) if unique else jnp.int32(-1)
        target = jnp.where(active, dst, oob)
        updated = _scatter_rows(store, target, rows, unique_indices=unique)
    return updated, (base + written).astype(SIZE_DTYPE)


def read_items(
    value_class: type[Xtructurable],
    capacity: int,
    store: jax.Array,
    start: jax.Array,
    valid_count: jax.Array,
    num_items: int,
    *,
    may_exceed_end: bool = False,
) -> Xtructurable:
    """Read a prefix-aligned bounded window, masking out-of-range tail rows to defaults."""
    if num_items < 0:
        raise ValueError("num_items must be non-negative")
    width = row_spec(value_class).row_bytes
    if num_items == 0:
        return unpack_items(value_class, jnp.empty((0, width), dtype=jnp.uint8))
    default_val = _default_row_value(value_class)
    if capacity == 0:
        return unpack_items(value_class, jnp.broadcast_to(default_val, (num_items, width)))

    read_n = min(num_items, capacity)
    if may_exceed_end:
        first = jnp.minimum(start, capacity - read_n)
        window = _read_raw_window(store, capacity, first, read_n, width)
        if read_n > 1:
            shift = start - first
            idx = jnp.arange(read_n, dtype=jnp.int32)
            rows = window[jnp.minimum(idx + shift, read_n - 1)]
        else:
            rows = window
    else:
        rows = _read_raw_window(store, capacity, start, read_n, width)

    mask = (jnp.arange(read_n, dtype=jnp.int32) < valid_count)[:, None]
    rows = jnp.where(mask, rows, default_val)
    if num_items > read_n:
        pad = jnp.broadcast_to(default_val, (num_items - read_n, width))
        rows = jnp.concatenate((rows, pad), axis=0)
    return unpack_items(value_class, rows)


def read_bounded_items(
    value_class: type[Xtructurable],
    capacity: int,
    store: jax.Array,
    live_start: jax.Array,
    live_count: jax.Array,
    num_items: int,
    *,
    from_end: bool,
) -> tuple[Xtructurable, jax.Array]:
    """Read up to ``num_items`` live items from either end and return ``(items, valid_count)``."""
    if num_items < 0:
        raise ValueError("num_items must be non-negative")
    valid_count = jnp.minimum(live_count, SIZE_DTYPE(min(num_items, capacity)))
    start = live_start + live_count - valid_count if from_end else live_start
    items = read_items(
        value_class,
        capacity,
        store,
        start.astype(jnp.int32),
        valid_count.astype(jnp.int32),
        num_items,
        may_exceed_end=not from_end,
    )
    return items, valid_count


def normalize_scalar_index(idx: int | jax.Array, capacity: int) -> jax.Array:
    """Validate a scalar logical index and keep host integers within int32 range."""
    if isinstance(idx, np.ndarray) and idx.ndim == 0:
        idx = idx.item()
    if isinstance(idx, (int, np.integer)) and not isinstance(idx, bool):
        raw = int(idx)
        if raw >= capacity:
            return jnp.int32(capacity)
        if raw < -capacity:
            return jnp.int32(-capacity - 1)
        return jnp.int32(raw)
    arr = jnp.asarray(idx)
    if not jnp.issubdtype(arr.dtype, jnp.integer):
        raise TypeError("Expected an integer index")
    if arr.ndim != 0:
        raise ValueError("Expected a scalar integer index")
    return arr


def read_item_at(
    value_class: type[Xtructurable],
    capacity: int,
    store: jax.Array,
    base: jax.Array,
    live_size: jax.Array,
    idx: jax.Array,
) -> Xtructurable:
    """Read one logical index in ``[0, live_size)`` (with negative wrap), else default."""
    if jnp.issubdtype(idx.dtype, jnp.unsignedinteger):
        wide_dtype = jnp.promote_types(idx.dtype, jnp.uint32)
        in_bounds = idx.astype(wide_dtype) < live_size.astype(wide_dtype)
        logical = jnp.where(in_bounds, idx.astype(jnp.int32), jnp.int32(0))
    else:
        wide = idx.astype(jnp.promote_types(idx.dtype, jnp.int32))
        live_wide = live_size.astype(wide.dtype)
        resolved = jnp.where(wide < 0, wide + live_wide, wide)
        in_bounds = (resolved >= 0) & (resolved < live_wide)
        logical = jnp.where(in_bounds, resolved.astype(jnp.int32), jnp.int32(0))
    slot = jnp.where(in_bounds, base + logical, jnp.int32(0))
    return read_items(
        value_class, capacity, store, slot, in_bounds.astype(jnp.int32), 1, may_exceed_end=False
    )


def packed_default_store(value_class: Any, max_size: int) -> jnp.ndarray:
    """Packed store of ``max_size`` default rows.

    Tiles ONE packed default row instead of packing a materialized
    ``default((max_size,))`` batch — the latter transiently holds the
    unpacked store, its bitcast copies, and the concat output at once,
    which OOMs multi-GiB stores (observed on IDA* trail-bearing stacks).
    """
    width = row_spec(value_class).row_bytes
    if not 0 <= max_size <= _MAX_INDEX or width > _MAX_INDEX:
        raise ValueError("Capacity and row width must fit in int32")
    row = pack_rows(value_class, value_class.default((1,))).reshape(width)
    # Aligned short rows fit without tile padding. Wider, unaligned matrices
    # can trigger a full-store copy, even with an aligned number of rows.
    aligned = 0 < width <= 32 and width % 8 == 0 and max_size % _GROUP_ROWS == 0
    if (aligned or width >= _WIDE_ROW_BYTES) and (
        width % _WIDE_ROW_BYTES == 0 or max_size * width <= _MAX_MATRIX_BYTES
    ):
        return jnp.broadcast_to(row, (max_size, width))
    if max_size * width <= _MAX_INDEX:
        return jnp.tile(row, max_size)
    # Keep *each* coordinate representable without enabling process-wide x64.
    stride = _GROUP_ROWS * width + _GROUP_PADDING
    if stride > _MAX_INDEX:
        raise ValueError("Grouped row stride must fit in int32")
    groups = (max_size + _GROUP_ROWS - 1) // _GROUP_ROWS
    group = jnp.pad(jnp.tile(row, _GROUP_ROWS), (0, _GROUP_PADDING))
    return jnp.broadcast_to(group, (groups, stride))


def unpack_rows(value_class: Any, packed: jnp.ndarray) -> Xtructurable:
    """Inverse of :func:`pack_rows` for a ``uint8[batch, row_bytes]`` buffer."""
    spec = row_spec(value_class)
    batch = packed.shape[0]
    out = []
    for leaf in spec.leaves:
        end = leaf.offset + leaf.nbytes
        chunk = packed[:, leaf.offset : end]
        if leaf.dtype == jnp.bool_:
            arr = chunk.reshape((batch,) + leaf.inner_shape).astype(jnp.bool_)
        else:
            itemsize = int(np.dtype(leaf.dtype).itemsize)
            arr = jax.lax.bitcast_convert_type(
                chunk.reshape(batch, leaf.nbytes // itemsize, itemsize), leaf.dtype
            ).reshape((batch,) + leaf.inner_shape)
        out.append(arr)
    return jax.tree_util.tree_unflatten(spec.treedef, out)


def unpack_items(value_class: type[Xtructurable], rows: jax.Array) -> Xtructurable:
    """Return a single item for one row, preserving the batch axis otherwise."""
    items = unpack_rows(value_class, rows)
    if rows.shape[0] == 1:
        return jax.tree.map(lambda x: x[0], items)
    return items
