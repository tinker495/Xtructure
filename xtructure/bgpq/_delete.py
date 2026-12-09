"""Delete path for BGPQ."""

from typing import Any

import chex
import jax
import jax.numpy as jnp

from ..core.dtype_facts import SIZE_DTYPE
from ..core.xtructure_numpy import where as xnp_where
from ._backend import merge_array_backend
from ._merge import merge_sort_split


def _bgpq_delete_heapify_internal(heap: Any, empty: chex.Array):
    """Pop the root row and restore the heap property.

    `empty` (heap_size == 0) used to select a separate lax.cond branch that
    refilled the root from the buffer; on GPU that conditional is a host
    predicate readback plus pass-through copies of the whole store. Instead
    the empty case merges an all-inf "last node" with the buffer, which yields
    the same root keys / cleared buffer, and the sift-down rounds stay masked.
    """
    last = jnp.where(empty, SIZE_DTYPE(0), heap.heap_size)
    heap = heap.replace(
        heap_size=jnp.where(empty, SIZE_DTYPE(0), SIZE_DTYPE(heap.heap_size - 1)),
    )

    # Move last node to root and clear last position
    inf_row = jnp.full_like(heap.key_store[0], jnp.inf)
    last_key = jnp.where(empty, inf_row, heap.key_store[last])
    last_val = heap.val_store[last]
    # Order these reads before `.at[last].set(inf_row)` below (else XLA copies the key store).
    last_key, last_val, heap = jax.lax.optimization_barrier((last_key, last_val, heap))

    root_key, root_val, key_buffer, val_buffer = merge_sort_split(
        last_key, last_val, heap.key_buffer, heap.val_buffer
    )
    # The buffer is drained into the root when the heap was empty.
    heap = heap.replace(
        key_buffer=key_buffer,
        val_buffer=val_buffer,
        buffer_size=jnp.where(empty, SIZE_DTYPE(0), heap.buffer_size),
    )

    # last != 0 whenever the heap was non-empty; when empty both writes hit row 0
    # and the root write below wins.
    key_store = heap.key_store.at[last].set(inf_row)
    heap = heap.replace(
        key_store=key_store.at[0].set(root_key),
        val_store=heap.val_store.at[0].set(root_val),
    )

    def _lr(n):
        """Get left and right child indices"""
        left_child = n * 2 + 1
        right_child = n * 2 + 2
        return left_child, right_child

    def _violated(heap, c, left, r):
        """Heap property broken between node c and its smaller child?"""
        max_c = heap.key_store[c][-1]
        min_lr = jnp.minimum(heap.key_store[left][0], heap.key_store[r][0])
        return max_c > min_lr

    def _round(var):
        """Sift one level while a child still violates the heap property."""
        heap, current_node, left_child, right_child, active = var
        active = jnp.logical_and(active, _violated(heap, current_node, left_child, right_child))
        max_left_child = heap.key_store[left_child][-1]
        max_right_child = heap.key_store[right_child][-1]

        # Choose child with smaller key
        swap = max_left_child > max_right_child
        x = jnp.where(swap, left_child, right_child)
        y = jnp.where(swap, right_child, left_child)

        # Compose the two stable merge orders before reading the payload leaves.
        # Both key merges need only keys and their source positions.
        width = heap.batch_size
        children, child_order = merge_array_backend(
            heap.key_store[left_child], heap.key_store[right_child]
        )
        merged, parent_order = merge_array_backend(heap.key_store[current_node], children[:width])
        source = jnp.concatenate((jnp.arange(width), width + child_order[:width]))[parent_order]
        source = jnp.stack((source[width:], source[:width], width + child_order[width:]))
        source_rows = jnp.stack((current_node, left_child, right_child))[source // width]
        source_cols = source % width
        val_updates = jax.tree.map(lambda store: store[source_rows, source_cols], heap.val_store)
        key_indices = jnp.stack((y, current_node, x)).astype(jnp.int32)
        key_updates = jnp.stack((merged[width:], merged[:width], children[width:]), axis=0)
        if heap.branch_size <= jnp.iinfo(jnp.int32).max:
            # Drop stopped sifts instead of reading three rows to write them back.
            write_rows = jnp.where(active, key_indices, heap.branch_size)
            heap = heap.replace(
                key_store=heap.key_store.at[write_rows].set(key_updates, mode="drop"),
                val_store=jax.tree.map(
                    lambda store, values: store.at[write_rows].set(values, mode="drop"),
                    heap.val_store,
                    val_updates,
                ),
            )
        else:
            # The out-of-bounds row does not fit the original signed index type.
            heap = heap.replace(
                key_store=heap.key_store.at[key_indices].set(
                    jnp.where(active, key_updates, heap.key_store[key_indices])
                ),
                val_store=heap.val_store.at[key_indices].set(
                    xnp_where(active, val_updates, heap.val_store[key_indices])
                ),
            )

        nc = jnp.where(active, y, current_node)
        nl, nr = _lr(nc)
        return heap, nc, nl, nr, active

    c = SIZE_DTYPE(0)
    left, right = _lr(c)
    var = (heap, c, left, right, jnp.logical_not(empty))
    # After removing the tail, heap_size is the last live zero-based row index.
    live_rows = jnp.asarray(heap.heap_size + 1, dtype=SIZE_DTYPE)
    levels = (jnp.iinfo(SIZE_DTYPE).bits - 1 - jax.lax.clz(live_rows)).astype(jnp.int32)
    var = jax.lax.fori_loop(0, levels, lambda _, v: _round(v), var)
    heap = var[0]
    return heap


@jax.jit
def _bgpq_delete_mins_jit(heap: Any):
    # Materialize the root row before the in-place sift-down: without the barrier XLA may
    # schedule these reads after the store's dynamic-update-slice and copy the whole store.
    min_keys, min_values, heap = jax.lax.optimization_barrier(
        (heap.key_store[0], heap.val_store[0], heap)
    )
    heap = _bgpq_delete_heapify_internal(heap, heap.heap_size == 0)
    return heap, min_keys, min_values
