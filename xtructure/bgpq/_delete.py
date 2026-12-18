"""Delete path for BGPQ."""

from typing import Any

import chex
import jax
import jax.numpy as jnp

from ..core.dtype_facts import SIZE_DTYPE
from ..core.pytree_ops import tree_cast_like, tree_index, tree_stack
from ._insert import merge_sort_split


def _bgpq_delete_heapify_internal(heap: Any, empty: chex.Array):
    """Pop the root, using an all-inf tail when the root was the only live row."""
    last = heap.heap_size
    heap = heap.replace(heap_size=jnp.where(empty, SIZE_DTYPE(0), last - SIZE_DTYPE(1)))
    inf_row = jnp.full_like(heap.key_store[0], jnp.inf)
    last_key = jnp.where(empty, inf_row, heap.key_store[last])
    last_val = tree_index(heap.val_store, last)
    # Read the tail before clearing its row so XLA need not copy the store.
    last_key, last_val, heap = jax.lax.optimization_barrier((last_key, last_val, heap))

    def place(keys, values, key_buffer, val_buffer):
        if heap.branch_size == 3:
            # Only the left child can survive. A stable merge with the cleared right
            # child would leave every key and payload in place, including padding.
            left = jnp.where(heap.heap_size > 0, heap.key_store[1], inf_row)
            head, head_values, child, child_values = merge_sort_split(
                keys.astype(heap.key_store.dtype),
                tree_cast_like(values, heap.val_store),
                left,
                tree_index(heap.val_store, 1),
            )
            key_store = jnp.stack((head, child, inf_row))
            val_store = tree_stack((head_values, child_values, tree_index(heap.val_store, 2)))
        else:
            # For a single live row both writes target the root. Refill it last.
            key_store = heap.key_store.at[last].set(inf_row).at[0].set(keys)
            val_store = jax.tree_util.tree_map(lambda s, v: s.at[0].set(v), heap.val_store, values)
        return heap.replace(
            key_store=key_store,
            val_store=val_store,
            key_buffer=key_buffer,
            val_buffer=val_buffer,
            buffer_size=jnp.where(empty, SIZE_DTYPE(0), heap.buffer_size),
        )

    # Removing one row leaves at most branch_size - 1 live rows. For short, narrow
    # heaps keep the remaining levels in one command instead of checking each trip.
    levels = max((heap.branch_size - 1).bit_length() - 1, 0)
    unroll = levels <= 3 and heap.batch_size <= 4096

    def restore():
        moved = place(*merge_sort_split(last_key, last_val, heap.key_buffer, heap.val_buffer))
        if heap.branch_size <= 3:
            return moved
        return _sift_down(moved, empty, levels if unroll else None)

    if heap.branch_size > 3 and not unroll:
        # Avoid an extra predicate read on deep paths.
        return restore()

    # The buffer follows the tail even on ties when it contains only +inf.
    # A populated buffer must be merged with the original tail before any sift.
    moved = place(last_key, last_val, heap.key_buffer, heap.val_buffer)
    needs_work = heap.buffer_size > 0
    if heap.branch_size > 3:
        needs_work |= heap.heap_size > 0
    return jax.lax.fori_loop(0, needs_work.astype(jnp.int32), lambda _, unused: restore(), moved)


def _sift_down(heap: Any, empty: chex.Array, static_levels: int | None):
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

        # Merge and swap nodes
        ky, vy, kx, vx = merge_sort_split(
            heap.key_store[left_child],
            tree_index(heap.val_store, left_child),
            heap.key_store[right_child],
            tree_index(heap.val_store, right_child),
        )
        kc, vc, ky, vy = merge_sort_split(
            heap.key_store[current_node], tree_index(heap.val_store, current_node), ky, vy
        )
        key_indices = jnp.stack((y, current_node, x)).astype(jnp.int32)
        key_updates = jnp.stack((ky, kc, kx), axis=0)
        val_updates = tree_stack((vy, vc, vx), axis=0)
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
                val_store=jax.tree_util.tree_map(
                    lambda store, updates: store.at[key_indices].set(
                        jnp.where(active, updates, store[key_indices])
                    ),
                    heap.val_store,
                    val_updates,
                ),
            )

        nc = jnp.where(active, y, current_node)
        nl, nr = _lr(nc)
        return heap, nc, nl, nr, active

    c = SIZE_DTYPE(0)
    left, right = _lr(c)
    var = (heap, c, left, right, jnp.logical_not(empty))
    if static_levels is not None:
        for _ in range(static_levels):
            var = _round(var)
        return var[0]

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
        (heap.key_store[0], tree_index(heap.val_store, 0), heap)
    )
    heap = _bgpq_delete_heapify_internal(heap, heap.heap_size == 0)
    return heap, min_keys, min_values
