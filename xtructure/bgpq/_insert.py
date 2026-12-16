"""BGPQ insertion and the stable block merge shared with deletion."""

from functools import partial
from typing import Any, TypeVar

import chex
import jax
import jax.numpy as jnp

from ..core import target_platform
from ..core.dtype_facts import SIZE_DTYPE
from ..core.protocol import Xtructurable
from ..core.xtructure_numpy import concatenate as xnp_concatenate
from ..core.xtructure_numpy import where as xnp_where
from ..core.xtructure_numpy.dataclass_ops.batch_ops import pad

_Value = TypeVar("_Value", bound=Xtructurable)
_MOSAIC_MIN_ELEMENTS = 512


def _use_mosaic(a: jax.Array, b: jax.Array) -> bool:
    if a.size + b.size < _MOSAIC_MIN_ELEMENTS or a.dtype != b.dtype:
        return False
    if a.dtype not in (jnp.float16, jnp.float32):
        return False
    if jax.__version_info__ < (0, 12, 1) or target_platform() != "gpu":
        return False

    from jax.extend import backend

    device = backend.get_default_device()
    target = jax.sharding.get_abstract_mesh().abstract_device
    # An offline mesh may name a different GPU than the host used to trace it.
    if target is not None and target.device_kind != device.device_kind:
        return False
    return (
        device.client.platform_version.startswith("cuda ")
        and int(device.compute_capability.split(".")[0]) >= 8
    )


@jax.jit
def merge_sorted_keys(a: jax.Array, b: jax.Array) -> tuple[jax.Array, jax.Array]:
    """Preserve A-before-B ties, including +inf padding, on every backend."""
    size = a.size + b.size
    if not a.size or not b.size:
        return jnp.concatenate((a, b)), jnp.arange(size, dtype=jnp.int32)
    if _use_mosaic(a, b):
        from ._mosaic import merge_mosaic

        # Inputs can be committed to CPU even when CUDA is the default device.
        return jax.lax.platform_dependent(a, b, cuda=merge_mosaic, default=_merge_xla)
    return _merge_xla(a, b)


def _merge_xla(a: jax.Array, b: jax.Array) -> tuple[jax.Array, jax.Array]:
    return _stable_order(jnp.concatenate((a, b)))


def _stable_order(keys: jax.Array) -> tuple[jax.Array, jax.Array]:
    return jax.lax.sort_key_val(keys, jnp.arange(keys.size, dtype=jnp.int32), is_stable=True)


def sort_arrays(k: jax.Array, v: _Value) -> tuple[jax.Array, _Value]:
    keys, order = _stable_order(k)
    return keys, v[order]


def merge_arrays(ak: jax.Array, av: _Value, bk: jax.Array, bv: _Value) -> tuple[jax.Array, _Value]:
    """Keep A before B for equal keys, including +inf padding."""
    keys, order = merge_sorted_keys(ak, bk)
    return keys, xnp_concatenate((av, bv), axis=0)[order]


@jax.jit
def merge_sort_split(
    ak: jax.Array, av: _Value, bk: jax.Array, bv: _Value
) -> tuple[jax.Array, _Value, jax.Array, _Value]:
    """Split the merged block at the original width of A."""
    keys, values = merge_arrays(ak, av, bk, bv)
    n = ak.shape[0]
    return keys[:n], values[:n], keys[n:], values[n:]


@jax.jit
def _next(current, target):
    # 0-indexed binary heap navigation via clz on 1-based indices.
    current_1based = current.astype(SIZE_DTYPE) + 1
    target_1based = target.astype(SIZE_DTYPE) + 1

    clz_current = jax.lax.clz(current_1based)
    clz_target = jax.lax.clz(target_1based)
    shift_amount = clz_current - clz_target - 1

    next_index_1based = target_1based >> shift_amount
    return next_index_1based - 1


@jax.jit
def _bgpq_merge_buffer_jit(heap: Any, blockk: jax.Array, blockv: Xtructurable):
    n = int(heap.batch_size)
    sorted_key, val = merge_arrays(blockk, blockv, heap.key_buffer, heap.val_buffer)

    # Check for active elements (non-infinity)
    n_filled = jnp.sum(jnp.isfinite(sorted_key), dtype=SIZE_DTYPE)
    buffer_overflow = n_filled >= n

    # Pure window-selection on the sorted arrays (overflowed keeps the small
    # front window as the block, otherwise the block is the large tail
    # window; the buffer gets the complement). A lax.cond here costs a host
    # predicate readback (sync) per insert call; where selects the same bits.
    blockk = jnp.where(buffer_overflow, sorted_key[:n], sorted_key[-n:])
    blockv = xnp_where(buffer_overflow, val[:n], val[-n:])
    key_buffer = jnp.where(buffer_overflow, sorted_key[n:], sorted_key[:-n])
    val_buffer = xnp_where(buffer_overflow, val[n:], val[:-n])

    buffer_size = jnp.where(buffer_overflow, n_filled - n, n_filled).astype(SIZE_DTYPE)
    heap = heap.replace(key_buffer=key_buffer, val_buffer=val_buffer, buffer_size=buffer_size)
    return heap, blockk, blockv, buffer_overflow


@partial(jax.jit, static_argnums=(2))
def _bgpq_make_batched_jit(key: chex.Array, val: Xtructurable, batch_size: int):
    n = key.shape[0]
    # Pad arrays to match batch size
    key = jnp.pad(key, (0, batch_size - n), mode="constant", constant_values=jnp.inf)
    val = pad(val, (0, batch_size - n))
    return key, val


@jax.jit
def _bgpq_make_batched_like_jit(heap: Any, key: chex.Array, val: Xtructurable):
    batch_size = int(heap.batch_size)
    n = key.shape[0]
    key = jnp.pad(key, (0, batch_size - n), mode="constant", constant_values=jnp.inf)
    val = pad(val, (0, batch_size - n))
    return key, val


def _heapify_rounds(branch_size: int) -> int:
    """Interior levels on any root->leaf path: root is merged before heapify and
    the target node after it, so only depth-2 rounds can ever be active."""
    return max(int(branch_size).bit_length() - 2, 0)


def _bgpq_insert_heapify_internal(
    heap: Any, block_key: jax.Array, block_val: Xtructurable, active: jax.Array
):
    """Sift toward a free leaf or the eviction row. The root was already merged."""
    full = heap.heap_size >= heap.branch_size - 1
    last = jnp.where(
        full, jnp.argmax(heap.key_store[:, -1]).astype(SIZE_DTYPE), heap.heap_size + SIZE_DTYPE(1)
    )
    added = active & ~full

    # Masking the last write saves a device-to-host check on wide, shallow heaps.
    # Narrow rows benefit more from skipping the entire merge when no block spills.
    wide_leaf = heap.branch_size <= 3 and heap.batch_size > 16_384

    def sink(_, carry):
        current, node, keys, values = carry
        head, head_values, tail, tail_values = merge_sort_split(
            current.key_store[node], current.val_store[node], keys, values
        )
        if wide_leaf:
            # A fresh row is all padding. Only an eviction needs the merged head.
            head = jnp.where(full, head, keys)
            head_values = xnp_where(full, head_values, values)

        def place(store, value):
            if not wide_leaf:
                return store.at[node].set(value, mode="drop")
            rows = jnp.arange(current.branch_size, dtype=SIZE_DTYPE)
            mask = (active & (rows == node)).reshape(
                (current.branch_size,) + (1,) * (store.ndim - 1)
            )
            return jnp.where(mask, value.astype(store.dtype), store)

        current = current.replace(
            key_store=place(current.key_store, head),
            val_store=jax.tree.map(place, current.val_store, head_values),
        )
        return current, _next(node, last), tail, tail_values

    if wide_leaf:
        heap, _, _, _ = sink(0, (heap, last, block_key, block_val))
    else:
        depth = (jnp.iinfo(SIZE_DTYPE).bits - 1 - jax.lax.clz(last + SIZE_DTYPE(1))).astype(
            jnp.int32
        )
        first = jnp.where(last == 0, SIZE_DTYPE(0), _next(SIZE_DTYPE(0), last))
        count = jnp.where(active, jnp.maximum(depth, 1), 0)
        heap, _, _, _ = jax.lax.fori_loop(0, count, sink, (heap, first, block_key, block_val))
    return heap, added


def _store_insert(heap: Any, block_val: Xtructurable, root: jax.Array, order: jax.Array):
    n = heap.batch_size
    # Compose the root and buffer permutations before gathering large payloads.
    # Sources are the old root, the incoming block, then the n - 1 buffer slots.
    remainder, tails = merge_sorted_keys(root[n:], heap.key_buffer)
    sources = jnp.concatenate((order[n:], jnp.arange(2 * n, 3 * n - 1, dtype=jnp.int32)))
    permutation = sources[tails]
    count = jnp.sum(jnp.isfinite(remainder), dtype=SIZE_DTYPE)
    overflow = count >= n
    start = jnp.where(overflow, n, 0)
    buffer = jax.lax.dynamic_slice_in_dim(permutation, start, n - 1)
    candidates = xnp_concatenate((heap.val_store[0], block_val), axis=0)
    values = xnp_concatenate((candidates, heap.val_buffer), axis=0)

    def update(store, head):
        if heap.branch_size > 3:
            return store.at[0].set(head)
        return jnp.concatenate((head.astype(store.dtype)[None], store[1:]), axis=0)

    heap = heap.replace(
        key_store=update(heap.key_store, root[:n]),
        val_store=jax.tree.map(update, heap.val_store, candidates[order[:n]]),
        key_buffer=jax.lax.dynamic_slice_in_dim(remainder, start, n - 1),
        val_buffer=values[buffer],
        buffer_size=jnp.where(overflow, count - n, count),
    )
    heap, added = _bgpq_insert_heapify_internal(
        heap, remainder[:n], values[permutation[:n]], overflow
    )
    return heap.replace(heap_size=SIZE_DTYPE(heap.heap_size + added))


@jax.jit
def _bgpq_insert_jit(heap: Any, block_key: jax.Array, block_val: Xtructurable):
    n = heap.batch_size
    old_root = heap.key_store[0]
    if 8_192 <= n <= 131_072 and _use_mosaic(old_root, block_key):
        # Sort only the incoming block. Original positions break ties and keep
        # the sort in the same GPU command buffer as the subsequent merges.
        positions = jnp.arange(n, dtype=jnp.int32)
        keys, order = jax.lax.sort((block_key, positions), num_keys=2, is_stable=False)
        root, ranks = merge_sorted_keys(old_root, keys)
        sources = jnp.concatenate((positions, order + n))
        return _store_insert(heap, block_val, root, sources[ranks])

    # A single stable sort also handles mixed key dtypes and non-CUDA backends.
    return _store_insert(heap, block_val, *_stable_order(jnp.concatenate((old_root, block_key))))


@jax.jit
def _bgpq_insert_sorted_jit(heap: Any, block_key: jax.Array, block_val: Xtructurable):
    return _store_insert(heap, block_val, *merge_sorted_keys(heap.key_store[0], block_key))


@jax.jit
def _bgpq_insert_sorted_masked_jit(
    heap: Any, block_key: jax.Array, block_val: Xtructurable, mask: jax.Array
):
    """Compact active entries of a nondecreasing block to a sorted prefix and insert.

    Uses a 0/1-trip ``fori_loop`` instead of ``lax.cond`` so empty masks skip both
    compaction and heap work without triggering a full-store D2D copy on GPU.
    """
    n = heap.batch_size
    if block_key.shape != (n,) or mask.shape != (n,):
        raise ValueError(
            f"Expected block_key and mask of shape ({n},), got {block_key.shape} and {mask.shape}."
        )
    key_dtype = heap.key_store.dtype
    keys = jnp.asarray(block_key, dtype=key_dtype)
    active = jnp.logical_and(jnp.asarray(mask, dtype=jnp.bool_), jnp.isfinite(keys))
    has_any = jnp.any(active)

    def _compact_and_insert(_, h):
        dest = jnp.cumsum(active, dtype=jnp.int32) - 1
        # Distinct out-of-range indices for dropped lanes keep `unique_indices=True` sound.
        out_idx = jnp.where(active, dest, n + jnp.arange(n, dtype=jnp.int32))
        packed_key = (
            jnp.full((n,), jnp.inf, dtype=key_dtype)
            .at[out_idx]
            .set(keys, mode="drop", unique_indices=True)
        )
        default_val = type(block_val).default((n,))
        packed_val = jax.tree_util.tree_map(
            lambda d, v: d.at[out_idx].set(v, mode="drop", unique_indices=True),
            default_val,
            block_val,
        )
        return _bgpq_insert_sorted_jit(h, packed_key, packed_val)

    return jax.lax.fori_loop(0, has_any.astype(jnp.int32), _compact_and_insert, heap)


def _insert_rows_wavefront(heap: Any, block_keys: jax.Array, block_vals: Xtructurable, n_rows):
    """Sorted rows ``[0, n_rows)`` inserted with every row's sink running concurrently.

    Bit-identical to the sequential row loop as long as no row sees a full heap
    (the caller's guard): then every row targets the next new node, so targets
    are known up front. Phase A runs each row's root and buffer merges in order;
    they touch only node 0 and the buffer. Phase B starts row j's sink at depth 1
    on step j, so live rows sit at distinct depths (never the same node) and every
    node sees rows in order. A row sinks on steps [j, j + rounds], so at most
    ``rounds + 1`` rows are live at once: each step merges only that lane window,
    and the final step is set by the depth of the last overflowing row's destination.
    """
    k = block_keys.shape[0]

    def root_and_buffer(j, carry):
        heap, keys, vals, overflow = carry
        root_key, root_val, key, val = merge_sort_split(
            heap.key_store[0], heap.val_store[0], block_keys[j], block_vals[j]
        )
        merged, key, val, buffer_overflow = _bgpq_merge_buffer_jit(heap, key, val)
        heap = heap.replace(
            key_store=heap.key_store.at[0].set(root_key),
            val_store=heap.val_store.at[0].set(root_val),
            key_buffer=merged.key_buffer,
            val_buffer=merged.val_buffer,
            buffer_size=merged.buffer_size,
        )
        overflow = overflow.at[j].set(buffer_overflow)
        return heap, keys.at[j].set(key), vals.at[j].set(val), overflow

    heap, keys, vals, active = jax.lax.fori_loop(
        0, n_rows, root_and_buffer, (heap, block_keys, block_vals, jnp.zeros((k,), jnp.bool_))
    )
    rounds = _heapify_rounds(heap.branch_size)
    width = min(k, rounds + 1)
    last = heap.heap_size + jnp.cumsum(active, dtype=SIZE_DTYPE)
    lane_where = jax.vmap(xnp_where)

    def sink(step, carry):
        heap, keys, vals, node, sinking = carry
        start = jnp.clip(step - rounds, 0, k - width)
        lane = start + jnp.arange(width, dtype=start.dtype)

        def window(x):
            return jax.lax.dynamic_slice_in_dim(x, start, width)

        def put(x, w):
            return jax.lax.dynamic_update_slice_in_dim(x, w, start, axis=0)

        w_keys, w_node, w_sinking, w_last = map(window, (keys, node, sinking, last))
        w_vals = jax.tree_util.tree_map(window, vals)
        live = jnp.logical_and(w_sinking, lane <= step)
        # An all-inf right block leaves the left row first, including tied padding.
        head_key, head_val, tail_key, tail_val = jax.vmap(merge_sort_split)(
            heap.key_store[w_node],
            heap.val_store[w_node],
            jnp.where(live[:, None], w_keys, jnp.inf),
            w_vals,
        )
        # Idle lanes write distinct out-of-range rows, which are dropped.
        rows = jnp.where(live, w_node, heap.branch_size + lane.astype(SIZE_DTYPE))

        def scatter(store, head):
            return store.at[rows].set(head, mode="drop", unique_indices=True)

        heap = heap.replace(
            key_store=scatter(heap.key_store, head_key),
            val_store=jax.tree_util.tree_map(scatter, heap.val_store, head_val),
        )
        at_last = w_node == w_last
        move = jnp.logical_and(live, ~at_last)
        return (
            heap,
            put(keys, lane_where(move, tail_key, w_keys)),
            jax.tree_util.tree_map(put, vals, lane_where(move, tail_val, w_vals)),
            put(node, jnp.where(move, _next(w_node, w_last), w_node)),
            put(sinking, jnp.logical_and(w_sinking, ~jnp.logical_and(live, at_last))),
        )

    last_active = jnp.max(jnp.where(active, jnp.arange(k, dtype=jnp.int32), -1))
    # Active destinations increase with lane. The last active lane starts last
    # and travels deepest, one level per step starting at depth one.
    last_1based = last[-1] + SIZE_DTYPE(1)
    depth = (jnp.iinfo(SIZE_DTYPE).bits - 1 - jax.lax.clz(last_1based)).astype(jnp.int32)
    steps = jnp.where(last_active >= 0, last_active + depth, 0)
    carry = (heap, keys, vals, _next(jnp.zeros((k,), SIZE_DTYPE), last), active)
    heap = jax.lax.fori_loop(0, steps, sink, carry)[0]
    return heap.replace(heap_size=last[-1])


@jax.jit
def _bgpq_insert_sorted_rows_jit(
    heap: Any, block_keys: jax.Array, block_vals: Xtructurable, n_rows: jax.Array
):
    if block_keys.shape[0] == 0:  # no rows: a no-op (the reductions below need k > 0)
        return heap
    n_rows = jnp.clip(n_rows, 0, block_keys.shape[0]).astype(jnp.int32)

    # Narrower rows are promoted to the store dtype; wider rows stay wide and are cast only when
    # stored. One insert per row leaves the buffer at the wider dtype, so promote it up front:
    # the wavefront and fallback loop carries then keep one dtype.
    def promote(x, other):
        return x.astype(jnp.promote_types(x.dtype, other.dtype))

    block_keys = promote(block_keys, heap.key_store)
    block_vals = jax.tree_util.tree_map(promote, block_vals, heap.val_store)
    heap = heap.replace(
        key_buffer=promote(heap.key_buffer, block_keys),
        val_buffer=jax.tree_util.tree_map(promote, heap.val_buffer, block_vals),
    )
    # Rows only see a full heap if heap_size can reach branch_size - 1 during the call;
    # those calls take the sequential row loop instead.
    fits = heap.heap_size + n_rows.astype(SIZE_DTYPE) < heap.branch_size
    # Both paths always run, the unused one with zero trips: a lax.cond here makes XLA
    # copy the whole store into and out of its branches (~1 ms per call measured).
    heap = _insert_rows_wavefront(heap, block_keys, block_vals, jnp.where(fits, n_rows, 0))
    return jax.lax.fori_loop(
        0,
        jnp.where(fits, 0, n_rows),
        lambda j, h: _bgpq_insert_sorted_jit(h, block_keys[j], block_vals[j]),
        heap,
    )


@jax.jit
def _bgpq_insert_rows_jit(
    heap: Any, block_keys: jax.Array, block_vals: Xtructurable, n_rows: jax.Array
):
    if block_keys.shape[0] == 0:
        return heap
    n_rows = jnp.clip(n_rows, 0, block_keys.shape[0]).astype(jnp.int32)

    # Match _bgpq_insert_sorted_rows_jit's up-front buffer promotion so the 0/1-trip
    # fori_loop carry keeps identical dtypes even when block_keys is wider than key_store.
    def promote(x, other):
        return x.astype(jnp.promote_types(x.dtype, other.dtype))

    block_keys = promote(block_keys, heap.key_store)
    block_vals = jax.tree_util.tree_map(promote, block_vals, heap.val_store)
    heap = heap.replace(
        key_buffer=promote(heap.key_buffer, block_keys),
        val_buffer=jax.tree_util.tree_map(promote, heap.val_buffer, block_vals),
    )

    def _sort_and_insert(_, h):
        sorted_keys, sorted_vals = jax.vmap(sort_arrays)(block_keys, block_vals)
        return _bgpq_insert_sorted_rows_jit(h, sorted_keys, sorted_vals, n_rows)

    # 0/1-trip fori_loop skips vmap(sort_arrays) on empty calls without lax.cond store copy.
    return jax.lax.fori_loop(0, (n_rows > 0).astype(jnp.int32), _sort_and_insert, heap)
