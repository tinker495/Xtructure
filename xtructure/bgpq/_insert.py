"""BGPQ insertion and the stable block merge shared with deletion."""

from functools import partial
from typing import Any, TypeVar

import chex
import jax
import jax.numpy as jnp

from ..core import target_platform
from ..core.dtype_facts import SIZE_DTYPE
from ..core.protocol import Xtructurable
from ..core.pytree_ops import (
    allocate_like_payload,
    require_non_empty_payload,
    tree_cast_like,
    tree_concatenate,
    tree_index,
    tree_slice,
    tree_where,
)
from ..core.xtructure_numpy.dataclass_ops.batch_ops import pad

_Value = TypeVar("_Value")
_MOSAIC_MIN_ELEMENTS = 512
_MOSAIC_SUPPORTED_DTYPES = (jnp.float16, jnp.float32)
# Sort-incoming-then-merge wins over a single 2*n stable sort on CUDA within this range;
# outside it (small blocks, >131,072 blocks, or non-CUDA targets), one stable sort is faster.
_SORT_BEFORE_MERGE_MIN_BATCH = 8_192
_SORT_BEFORE_MERGE_MAX_BATCH = 131_072


def _prepare_batch_payload(val: Any, pad_after: int, *, op_name: str) -> Any:
    """Validate payload leaves and pad only when the incoming block is shorter than batch_size."""
    leaves, treedef = require_non_empty_payload(val, op_name)
    prepared: list[Any] = []
    for leaf in leaves:
        if leaf is None:
            raise TypeError(f"`{op_name}` does not support `None` payload leaves.")
        if isinstance(leaf, Xtructurable):
            if pad_after == 0:
                # Preserve Xtructurable invariant validation without running a zero-width pad.
                _ = leaf.structured_type
                prepared.append(leaf)
            else:
                prepared.append(pad(leaf, (0, pad_after)))
        else:
            arr = jnp.asarray(leaf)
            if arr.ndim < 1:
                raise ValueError(
                    f"`{op_name}` array leaf must be at least 1D, got shape {arr.shape}."
                )
            if pad_after == 0:
                prepared.append(arr)
            else:
                pad_spec = ((0, pad_after),) + ((0, 0),) * (arr.ndim - 1)
                prepared.append(jnp.pad(arr, pad_spec, mode="constant", constant_values=0))
    return jax.tree_util.tree_unflatten(treedef, prepared)


def _supports_mosaic_cuda(dtype: Any) -> bool:
    """Return True when the active trace target supports the CUDA Mosaic merge kernel."""
    if jnp.dtype(dtype) not in _MOSAIC_SUPPORTED_DTYPES:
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


def _use_mosaic_block(block_size: int, dtype: Any) -> bool:
    """Select the merge backend once for two nonempty equal-length, equal-dtype heap blocks."""
    return 2 * block_size >= _MOSAIC_MIN_ELEMENTS and _supports_mosaic_cuda(dtype)


def _use_mosaic(a: jax.Array, b: jax.Array) -> bool:
    """Select the merge backend for arbitrary-length external key arrays."""
    if a.size + b.size < _MOSAIC_MIN_ELEMENTS or a.dtype != b.dtype:
        return False
    return _supports_mosaic_cuda(a.dtype)


def _merge_sorted_keys_with_backend(
    a: jax.Array, b: jax.Array, *, use_mosaic: bool
) -> tuple[jax.Array, jax.Array]:
    if use_mosaic:
        from ._mosaic import merge_mosaic

        # Inputs can be committed to CPU even when CUDA is the default device.
        return jax.lax.platform_dependent(a, b, cuda=merge_mosaic, default=_merge_xla)
    return _merge_xla(a, b)


@jax.jit
def merge_sorted_keys(a: jax.Array, b: jax.Array) -> tuple[jax.Array, jax.Array]:
    """Preserve A-before-B ties, including +inf padding, on every backend."""
    size = a.size + b.size
    if not a.size or not b.size:
        return jnp.concatenate((a, b)), jnp.arange(size, dtype=jnp.int32)
    return _merge_sorted_keys_with_backend(a, b, use_mosaic=_use_mosaic(a, b))


def _merge_xla(a: jax.Array, b: jax.Array) -> tuple[jax.Array, jax.Array]:
    return _stable_order(jnp.concatenate((a, b)))


def _stable_order(keys: jax.Array) -> tuple[jax.Array, jax.Array]:
    return jax.lax.sort_key_val(keys, jnp.arange(keys.size, dtype=jnp.int32), is_stable=True)


def sort_arrays(k: jax.Array, v: _Value) -> tuple[jax.Array, _Value]:
    keys, order = _stable_order(k)
    return keys, tree_index(v, order)


def _merge_fixed_block_arrays(
    ak: jax.Array, av: _Value, bk: jax.Array, bv: _Value, *, use_mosaic: bool
) -> tuple[jax.Array, _Value]:
    keys, order = _merge_sorted_keys_with_backend(ak, bk, use_mosaic=use_mosaic)
    return keys, tree_index(tree_concatenate(av, bv, axis=0), order)


def _merge_fixed_block_split(
    ak: jax.Array, av: _Value, bk: jax.Array, bv: _Value, *, use_mosaic: bool
) -> tuple[jax.Array, _Value, jax.Array, _Value]:
    keys, values = _merge_fixed_block_arrays(ak, av, bk, bv, use_mosaic=use_mosaic)
    n = ak.shape[0]
    return keys[:n], tree_slice(values, 0, n), keys[n:], tree_slice(values, n, 2 * n)


def merge_arrays(ak: jax.Array, av: _Value, bk: jax.Array, bv: _Value) -> tuple[jax.Array, _Value]:
    """Keep A before B for equal keys, including +inf padding."""
    keys, order = merge_sorted_keys(ak, bk)
    return keys, tree_index(tree_concatenate(av, bv, axis=0), order)


@jax.jit
def merge_sort_split(
    ak: jax.Array, av: _Value, bk: jax.Array, bv: _Value
) -> tuple[jax.Array, _Value, jax.Array, _Value]:
    """Split the merged block at the original width of A."""
    if ak.ndim == 1 and ak.shape == bk.shape and ak.size > 0 and ak.dtype == bk.dtype:
        return _merge_fixed_block_split(
            ak, av, bk, bv, use_mosaic=_use_mosaic_block(ak.shape[0], ak.dtype)
        )
    keys, values = merge_arrays(ak, av, bk, bv)
    n = ak.shape[0]
    return keys[:n], tree_slice(values, 0, n), keys[n:], tree_slice(values, n, 2 * n)


def _row_depth(row: jax.Array) -> jax.Array:
    """The bits after the leading one in row + 1 encode the path from the root."""
    return (jnp.iinfo(SIZE_DTYPE).bits - 1 - jax.lax.clz(SIZE_DTYPE(row + 1))).astype(jnp.int32)


@jax.jit
def _next(current, target):
    # 0-indexed binary heap navigation via clz on 1-based indices.
    current_1based = current.astype(SIZE_DTYPE) + SIZE_DTYPE(1)
    target_1based = target.astype(SIZE_DTYPE) + SIZE_DTYPE(1)
    has_step = current_1based < target_1based

    clz_current = jax.lax.clz(current_1based)
    clz_target = jax.lax.clz(target_1based)
    shift_amount = jnp.where(has_step, clz_current - clz_target - SIZE_DTYPE(1), SIZE_DTYPE(0))

    next_index_1based = target_1based >> shift_amount
    return jnp.where(has_step, next_index_1based - SIZE_DTYPE(1), target.astype(SIZE_DTYPE))


@jax.jit
def _bgpq_merge_buffer_jit(heap: Any, blockk: jax.Array, blockv: Any):
    n = int(heap.batch_size)
    blockk = jnp.asarray(blockk, dtype=heap.key_store.dtype)
    blockv = tree_cast_like(blockv, heap.val_buffer)
    sorted_key, val = _merge_fixed_block_arrays(
        blockk,
        blockv,
        heap.key_buffer,
        heap.val_buffer,
        use_mosaic=_use_mosaic_block(n, blockk.dtype),
    )

    # Check for active elements (non-infinity)
    n_filled = jnp.sum(jnp.isfinite(sorted_key), dtype=SIZE_DTYPE)
    buffer_overflow = n_filled >= n

    # Pure half-selection on the 2 * n sorted arrays: overflowed keeps the small
    # front half as the block, otherwise the trailing +inf half becomes the block
    # and the front half stays in the buffer (preserving at least one +inf tail).
    front_val = tree_slice(val, 0, n)
    back_val = tree_slice(val, n, 2 * n)
    blockk = jnp.where(buffer_overflow, sorted_key[:n], sorted_key[n:])
    blockv = tree_where(buffer_overflow, front_val, back_val)
    key_buffer = jnp.where(buffer_overflow, sorted_key[n:], sorted_key[:n])
    val_buffer = tree_where(buffer_overflow, back_val, front_val)

    buffer_size = jnp.where(buffer_overflow, n_filled - n, n_filled).astype(SIZE_DTYPE)
    heap = heap.replace(key_buffer=key_buffer, val_buffer=val_buffer, buffer_size=buffer_size)
    return heap, blockk, blockv, buffer_overflow


@partial(jax.jit, static_argnums=(2, 3))
def _bgpq_make_batched_jit(
    key: chex.Array,
    val: Any,
    batch_size: int,
    op_name: str = "BGPQ.make_batched",
):
    key = jnp.asarray(key)
    if key.ndim != 1:
        raise ValueError(f"`{op_name}` expects 1D keys, got shape {key.shape}.")
    n = key.shape[0]
    pad_after = batch_size - n
    if pad_after < 0:
        raise ValueError(f"`{op_name}` key length {n} exceeds batch_size {batch_size}.")
    val = _prepare_batch_payload(val, pad_after, op_name=op_name)
    if pad_after > 0:
        key = jnp.pad(key, (0, pad_after), mode="constant", constant_values=jnp.inf)
    return key, val


def _heapify_rounds(branch_size: int) -> int:
    """Interior levels on any root->leaf path: root is merged before heapify and
    the target node after it, so only depth-2 rounds can ever be active."""
    return max(int(branch_size).bit_length() - 2, 0)


def _bgpq_insert_heapify_internal(
    heap: Any,
    block_key: jax.Array,
    block_val: Any,
    active: jax.Array,
    *,
    use_mosaic: bool,
):
    """Sift toward a free leaf or the eviction row. The root was already merged."""
    full = heap.heap_size >= heap.branch_size - 1
    added = active & ~full

    def _heapify(_, current):
        # Return only the scalar index so lax.cond never copies key_store across branches.
        last = jax.lax.cond(
            full,
            lambda ks: jnp.argmax(ks[:, -1]).astype(SIZE_DTYPE),
            lambda _: current.heap_size + SIZE_DTYPE(1),
            current.key_store,
        )

        def sink(_, carry):
            h, node, keys, values = carry
            head, head_values, tail, tail_values = _merge_fixed_block_split(
                h.key_store[node],
                tree_index(h.val_store, node),
                keys,
                values,
                use_mosaic=use_mosaic,
            )
            h = h.replace(
                key_store=h.key_store.at[node].set(head, mode="drop"),
                val_store=jax.tree.map(
                    lambda store, value: store.at[node].set(value, mode="drop"),
                    h.val_store,
                    head_values,
                ),
            )
            return h, _next(node, last), tail, tail_values

        if current.branch_size <= 3:
            current, _, _, _ = sink(0, (current, last, block_key, block_val))
            return current

        depth = _row_depth(last)
        first = jnp.where(last == 0, SIZE_DTYPE(0), _next(SIZE_DTYPE(0), last))
        current, _, _, _ = jax.lax.fori_loop(
            0, jnp.maximum(depth, 1), sink, (current, first, block_key, block_val)
        )
        return current

    heap = jax.lax.fori_loop(0, active.astype(jnp.int32), _heapify, heap)
    return heap, added


def _store_insert(
    heap: Any,
    block_val: Any,
    root: jax.Array,
    order: jax.Array,
    *,
    use_mosaic: bool,
):
    n = heap.batch_size
    # Compose the root and buffer permutations before gathering large payloads.
    # Sources are the old root, the incoming block, then the n buffer slots.
    remainder, tails = _merge_sorted_keys_with_backend(
        root[n:], heap.key_buffer, use_mosaic=use_mosaic
    )
    sources = jnp.concatenate((order[n:], jnp.arange(2 * n, 3 * n, dtype=jnp.int32)))
    permutation = sources[tails]
    count = jnp.sum(jnp.isfinite(remainder), dtype=SIZE_DTYPE)
    overflow = count >= n
    buffer = jnp.where(overflow, permutation[n:], permutation[:n])
    candidates = tree_concatenate(tree_index(heap.val_store, 0), block_val, axis=0)
    values = tree_concatenate(candidates, heap.val_buffer, axis=0)

    def update(store, head):
        if heap.branch_size > 3:
            return store.at[0].set(head)
        return jnp.concatenate((head.astype(store.dtype)[None], store[1:]), axis=0)

    heap = heap.replace(
        key_store=update(heap.key_store, root[:n]),
        val_store=jax.tree.map(update, heap.val_store, tree_index(candidates, order[:n])),
        key_buffer=jnp.where(overflow, remainder[n:], remainder[:n]),
        val_buffer=tree_index(values, buffer),
        buffer_size=jnp.where(overflow, count - n, count),
    )
    heap, added = _bgpq_insert_heapify_internal(
        heap,
        remainder[:n],
        tree_index(values, permutation[:n]),
        overflow,
        use_mosaic=use_mosaic,
    )
    return heap.replace(heap_size=SIZE_DTYPE(heap.heap_size + added))


@jax.jit
def _bgpq_insert_jit(heap: Any, block_key: jax.Array, block_val: Any):
    n = heap.batch_size
    old_root = heap.key_store[0]
    block_key = jnp.asarray(block_key, dtype=old_root.dtype)
    block_val = tree_cast_like(block_val, heap.val_buffer)
    use_mosaic = _use_mosaic_block(n, old_root.dtype)
    if _SORT_BEFORE_MERGE_MIN_BATCH <= n <= _SORT_BEFORE_MERGE_MAX_BATCH and use_mosaic:
        # Sort only the incoming block. Original positions break ties and keep
        # the sort in the same GPU command buffer as the subsequent merges.
        positions = jnp.arange(n, dtype=jnp.int32)
        keys, order = jax.lax.sort((block_key, positions), num_keys=2, is_stable=False)
        root, ranks = _merge_sorted_keys_with_backend(old_root, keys, use_mosaic=True)
        sources = jnp.concatenate((positions, order + n))
        return _store_insert(heap, block_val, root, sources[ranks], use_mosaic=True)

    # A single stable sort handles small sizes, >131,072 blocks, and non-CUDA backends.
    return _store_insert(
        heap,
        block_val,
        *_stable_order(jnp.concatenate((old_root, block_key))),
        use_mosaic=use_mosaic,
    )


@jax.jit
def _bgpq_insert_sorted_jit(heap: Any, block_key: jax.Array, block_val: Any):
    block_key = jnp.asarray(block_key, dtype=heap.key_store.dtype)
    block_val = tree_cast_like(block_val, heap.val_buffer)
    use_mosaic = _use_mosaic_block(heap.batch_size, block_key.dtype)
    return _store_insert(
        heap,
        block_val,
        *_merge_sorted_keys_with_backend(heap.key_store[0], block_key, use_mosaic=use_mosaic),
        use_mosaic=use_mosaic,
    )


@jax.jit
def _bgpq_insert_sorted_masked_jit(
    heap: Any, block_key: jax.Array, block_val: Any, mask: jax.Array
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
    block_val = tree_cast_like(block_val, heap.val_buffer)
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
        default_val = allocate_like_payload(
            h.val_buffer,
            (n,),
            current_batch_ndim=1,
            op_name="BGPQ.insert_sorted_masked",
        )
        packed_val = jax.tree_util.tree_map(
            lambda d, v: d.at[out_idx].set(v, mode="drop", unique_indices=True),
            default_val,
            block_val,
        )
        return _bgpq_insert_sorted_jit(h, packed_key, packed_val)

    return jax.lax.fori_loop(0, has_any.astype(jnp.int32), _compact_and_insert, heap)


def _insert_rows_wavefront(heap: Any, block_keys: jax.Array, block_vals: Any, n_rows):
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
            heap.key_store[0],
            tree_index(heap.val_store, 0),
            block_keys[j],
            tree_index(block_vals, j),
        )
        merged, key, val, buffer_overflow = _bgpq_merge_buffer_jit(heap, key, val)
        heap = heap.replace(
            key_store=heap.key_store.at[0].set(root_key),
            val_store=jax.tree_util.tree_map(lambda s, r: s.at[0].set(r), heap.val_store, root_val),
            key_buffer=merged.key_buffer,
            val_buffer=merged.val_buffer,
            buffer_size=merged.buffer_size,
        )
        overflow = overflow.at[j].set(buffer_overflow)
        return (
            heap,
            keys.at[j].set(key),
            jax.tree_util.tree_map(lambda vs, v: vs.at[j].set(v), vals, val),
            overflow,
        )

    heap, keys, vals, active = jax.lax.fori_loop(
        0, n_rows, root_and_buffer, (heap, block_keys, block_vals, jnp.zeros((k,), jnp.bool_))
    )
    rounds = _heapify_rounds(heap.branch_size)
    width = min(k, rounds + 1)
    last = heap.heap_size + jnp.cumsum(active, dtype=SIZE_DTYPE)
    lane_where = jax.vmap(tree_where)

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
            tree_index(heap.val_store, w_node),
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
    depth = _row_depth(last[-1])
    steps = jnp.where(last_active >= 0, last_active + depth, 0)
    carry = (heap, keys, vals, _next(jnp.zeros((k,), SIZE_DTYPE), last), active)
    heap = jax.lax.fori_loop(0, steps, sink, carry)[0]
    return heap.replace(heap_size=last[-1])


@jax.jit
def _bgpq_insert_sorted_rows_jit(
    heap: Any, block_keys: jax.Array, block_vals: Any, n_rows: jax.Array
):
    if block_keys.shape[0] == 0:  # no rows: a no-op (the reductions below need k > 0)
        return heap
    n_rows = jnp.clip(n_rows, 0, block_keys.shape[0]).astype(jnp.int32)

    # Normalize inputs to the heap store dtypes so key_buffer/key_store stay dtype-consistent
    # and the wavefront/fallback loop carries keep matching types.
    block_keys = jnp.asarray(block_keys, dtype=heap.key_store.dtype)
    block_vals = tree_cast_like(block_vals, heap.val_store)
    # Rows only see a full heap if heap_size can reach branch_size - 1 during the call;
    # those calls take the sequential row loop instead.
    fits = heap.heap_size + n_rows.astype(SIZE_DTYPE) < heap.branch_size
    # Both paths always run, the unused one with zero trips: a lax.cond here makes XLA
    # copy the whole store into and out of its branches (~1 ms per call measured).
    heap = _insert_rows_wavefront(heap, block_keys, block_vals, jnp.where(fits, n_rows, 0))
    return jax.lax.fori_loop(
        0,
        jnp.where(fits, 0, n_rows),
        lambda j, h: _bgpq_insert_sorted_jit(h, block_keys[j], tree_index(block_vals, j)),
        heap,
    )


@jax.jit
def _bgpq_insert_rows_jit(heap: Any, block_keys: jax.Array, block_vals: Any, n_rows: jax.Array):
    if block_keys.shape[0] == 0:
        return heap
    n_rows = jnp.clip(n_rows, 0, block_keys.shape[0]).astype(jnp.int32)

    block_keys = jnp.asarray(block_keys, dtype=heap.key_store.dtype)
    block_vals = tree_cast_like(block_vals, heap.val_store)

    def _sort_and_insert(_, h):
        sorted_keys, sorted_vals = jax.vmap(sort_arrays)(block_keys, block_vals)
        return _bgpq_insert_sorted_rows_jit(h, sorted_keys, sorted_vals, n_rows)

    # 0/1-trip fori_loop skips vmap(sort_arrays) on empty calls without lax.cond store copy.
    return jax.lax.fori_loop(0, (n_rows > 0).astype(jnp.int32), _sort_and_insert, heap)
