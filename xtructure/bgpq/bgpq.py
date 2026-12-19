"""
Batched GPU Priority Queue (BGPQ) Implementation
This module provides a JAX-compatible priority queue optimized for GPU operations.
Key features:
- Fully batched operations for GPU efficiency
- Supports custom value specs through ``Xtructurable`` subclasses, ``jax.ShapeDtypeStruct``, or PyTrees
- Uses infinity padding for unused slots
- Maintains sorted order for efficient min/max operations
"""

import dataclasses
from functools import partial
from typing import Any, Self

import chex
import jax
import jax.numpy as jnp

from ..core.array_ops import _where_no_broadcast
from ..core.dataclass import base_dataclass
from ..core.dtype_facts import SIZE_DTYPE
from ..core.protocol import Xtructurable
from ..core.pytree_ops import ItemSpec, parse_item_spec
from ._delete import _bgpq_delete_mins_jit
from ._insert import (
    _bgpq_insert_jit,
    _bgpq_insert_rows_jit,
    _bgpq_insert_sorted_jit,
    _bgpq_insert_sorted_masked_jit,
    _bgpq_insert_sorted_rows_jit,
    _bgpq_make_batched_jit,
    _bgpq_merge_buffer_jit,
)


@partial(jax.jit, static_argnums=(0, 1, 2, 3))
def _bgpq_build_jit(
    total_size: int,
    batch_size: int,
    value_spec: ItemSpec,
    key_dtype: Any = jnp.float32,
):
    # Calculate branch size, rounding up if total_size not divisible by batch_size
    branch_size = (
        total_size // batch_size if total_size % batch_size == 0 else total_size // batch_size + 1
    )
    max_size = branch_size * batch_size
    heap_size = jnp.zeros((), dtype=SIZE_DTYPE)
    buffer_size = jnp.zeros((), dtype=SIZE_DTYPE)

    # Initialize storage arrays with infinity for unused slots.
    # Keep buffer length at batch_size with buffer_size <= batch_size - 1 so
    # merges stay 2 * batch_size aligned while retaining at least one +inf tail slot.
    key_store = jnp.full((branch_size, batch_size), jnp.inf, dtype=key_dtype)
    val_store = value_spec.allocate((branch_size, batch_size))
    key_buffer = jnp.full((batch_size,), jnp.inf, dtype=key_dtype)
    val_buffer = value_spec.allocate((batch_size,))

    return BGPQ(
        max_size=max_size,
        heap_size=heap_size,
        buffer_size=buffer_size,
        branch_size=branch_size,
        batch_size=batch_size,
        key_store=key_store,
        val_store=val_store,
        key_buffer=key_buffer,
        val_buffer=val_buffer,
    )


@base_dataclass(static_fields=("max_size", "branch_size", "batch_size"))
class BGPQ:
    """
    Batched GPU Priority Queue implementation.
    Optimized for parallel operations on GPU using JAX.

    Attributes:
        max_size: Maximum number of elements the queue can hold
        size: Current number of elements in the queue
        branch_size: Number of branches in the heap tree
        batch_size: Size of batched operations
        key_store: Array storing keys in a binary heap structure
        val_store: Array storing associated values
        key_buffer: Buffer for keys waiting to be inserted
        val_buffer: Buffer for values waiting to be inserted
    """

    max_size: int
    heap_size: jax.Array
    buffer_size: jax.Array
    branch_size: int
    batch_size: int
    key_store: jax.Array  # shape = (branch_size, batch_size)
    val_store: Any  # shape = (branch_size, batch_size, ...) across all payload leaves
    key_buffer: jax.Array  # shape = (batch_size,), <= batch_size - 1 active items + >= 1 +inf tail
    val_buffer: Any  # shape = (batch_size, ...) across all payload leaves

    def replace(self, **changes: Any) -> Self:
        """Return a copy with the given fields replaced (bound by @base_dataclass at runtime)."""
        return dataclasses.replace(self, **changes)

    @staticmethod
    def build(
        total_size: int,
        batch_size: int,
        value_class: Any = Xtructurable,
        key_dtype: Any = jnp.float32,
    ) -> "BGPQ":
        """
        Create a new BGPQ instance with specified capacity.

        Args:
            total_size: Total number of elements the queue can store
            batch_size: Size of batched operations (``batch_size % 128 == 0`` is
                recommended for 128-lane GPU/TPU alignment)
            value_class: Value specification — an ``Xtructurable`` subclass, a
                ``jax.ShapeDtypeStruct``, or an arbitrary non-empty PyTree of both
            key_dtype: Floating-point key dtype (defaults to ``jnp.float32`` for
                native 32-bit VPU arithmetic and 2^24 integer precision)

        Returns:
            BGPQ: A new priority queue instance initialized with empty storage
        """
        # Normalize PyTree containers such as dict/list into a hashable ItemSpec
        # before entering jit(static_argnums=...).
        value_spec = parse_item_spec(value_class, op_name="BGPQ.build")
        return _bgpq_build_jit(total_size, batch_size, value_spec, key_dtype)

    @property
    def size(self):
        cond = jnp.asarray(self.heap_size == 0, dtype=jnp.bool_)
        empty_branch = jnp.asarray(jnp.sum(jnp.isfinite(self.key_store[0])) + self.buffer_size)
        non_empty_branch = jnp.asarray((self.heap_size + 1) * self.batch_size + self.buffer_size)
        target_dtype = jnp.result_type(empty_branch.dtype, non_empty_branch.dtype)
        return _where_no_broadcast(
            cond,
            empty_branch.astype(target_dtype),
            non_empty_branch.astype(target_dtype),
        )

    @property
    def min_key(self) -> jax.Array:
        """Smallest key currently stored in the queue, or ``+inf`` when empty."""
        # Root row stays sorted nondecreasing and <= key_buffer across insert/delete.
        return self.key_store[0, 0]

    def merge_buffer(self, blockk: chex.Array, blockv: Any):
        """
        Merge buffer contents with block contents, handling overflow conditions.

        This method is crucial for maintaining the heap property when inserting new elements.
        It handles the case where the buffer might overflow into the main storage.

        Args:
            blockk: Block keys array
            blockv: Block values

        Returns:
            tuple containing:
                - Updated block keys
                - Updated block values
                - Updated buffer keys
                - Updated buffer values
                - Boolean indicating if buffer overflow occurred
        """
        return _bgpq_merge_buffer_jit(self, blockk, blockv)

    @staticmethod
    def make_batched(key: chex.Array, val: Any, batch_size: int):
        """
        Convert unbatched arrays into batched format suitable for the queue.

        Args:
            key: Array of keys to batch
            val: Value payload (Xtructurable, array, or PyTree) to batch
            batch_size: Desired batch size

        Returns:
            tuple containing:
                - Batched key array
                - Batched value payload
        """
        return _bgpq_make_batched_jit(key, val, batch_size, "BGPQ.make_batched")

    def make_batched_like(self, key: chex.Array, val: Any):
        """Pad `key`/`val` to this heap's `batch_size` (a `static_fields` config)."""
        return _bgpq_make_batched_jit(key, val, int(self.batch_size), "BGPQ.make_batched_like")

    def insert(self, block_key: chex.Array, block_val: Any) -> "BGPQ":
        """
        Insert new elements into the priority queue.
        Maintains heap property through merge operations and heapification.

        Args:
            block_key: Keys to insert
            block_val: Values to insert
            added_size: Optional size of insertion (calculated if None)

        Returns:
            Updated heap instance
        """
        return _bgpq_insert_jit(self, block_key, block_val)

    def insert_sorted(self, block_key: chex.Array, block_val: Any) -> "BGPQ":
        """Insert a stable, nondecreasing key/value block without sorting again."""
        return _bgpq_insert_sorted_jit(self, block_key, block_val)

    def insert_sorted_masked(
        self, block_key: chex.Array, block_val: Any, mask: chex.Array
    ) -> "BGPQ":
        """Insert entries where ``mask`` is True from an already-nondecreasing block.

        Active finite entries must be nondecreasing (``+inf`` holes are ignored).
        Packs active entries to a sorted prefix in O(batch_size) without a full sort
        and skips compaction and heap mutation when no entries are active.
        """
        return _bgpq_insert_sorted_masked_jit(self, block_key, block_val, mask)

    def insert_rows(self, block_keys: chex.Array, block_vals: Any, n_rows) -> "BGPQ":
        """Insert rows ``block_keys[:n_rows]`` (shape ``[k, batch_size]``, ``n_rows <= k``).

        Same result as one ``insert`` per row, but the rows' heapify passes run as
        one batched wavefront while the heap cannot fill during the call.
        """
        return _bgpq_insert_rows_jit(self, block_keys, block_vals, n_rows)

    def insert_sorted_rows(self, block_keys: chex.Array, block_vals: Any, n_rows) -> "BGPQ":
        """``insert_rows`` for rows that are each a stable, nondecreasing block."""
        return _bgpq_insert_sorted_rows_jit(self, block_keys, block_vals, n_rows)

    def delete_mins(self):
        """
        Remove and return the minimum elements from the queue.

        Returns:
            tuple containing:
                - Updated heap instance
                - Array of minimum keys removed
                - Corresponding values (matching stored payload PyTree structure)
        """
        return _bgpq_delete_mins_jit(self)
