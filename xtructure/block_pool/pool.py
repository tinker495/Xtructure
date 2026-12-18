"""Fixed-capacity batched slot/block pool backed by 1D-flattened SoA storage."""

from __future__ import annotations

import operator
from dataclasses import replace
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
from jax.typing import ArrayLike

from ..core.array_ops import _compact_array, _update_array_on_condition
from ..core.dataclass import base_dataclass
from ..core.dtype_facts import SIZE_DTYPE
from ..core.protocol import Xtructurable
from ..core.structuredtype import StructuredType

INVALID_BLOCK_ID = SIZE_DTYPE(jnp.iinfo(SIZE_DTYPE).max)
_MAX_INDEX = int(np.iinfo(np.int32).max)


def _in_bounds_handles(handles: jax.Array, num_blocks: int) -> jax.Array:
    """Return boolean mask of handles within ``[0, num_blocks)`` without uint wraparound."""
    if jnp.issubdtype(handles.dtype, jnp.signedinteger):
        cmp_dtype = handles.dtype if handles.dtype == jnp.int64 else jnp.int32
        widened = handles.astype(cmp_dtype)
        return (widened >= jnp.asarray(0, dtype=cmp_dtype)) & (
            widened < jnp.asarray(num_blocks, dtype=cmp_dtype)
        )
    if jnp.issubdtype(handles.dtype, jnp.unsignedinteger):
        cmp_dtype = handles.dtype if handles.dtype == jnp.uint64 else SIZE_DTYPE
        return handles.astype(cmp_dtype) < jnp.asarray(num_blocks, dtype=cmp_dtype)
    raise TypeError(f"Block handles must have an integer dtype, got {handles.dtype}.")


@partial(jax.jit, static_argnums=(0, 1, 2))
def _block_pool_build_jit(
    num_blocks: int, block_size: int, value_class: type[Xtructurable]
) -> "BlockPool":
    val_store = value_class.default((num_blocks * block_size,))
    free_ids = jnp.arange(num_blocks - 1, -1, -1, dtype=SIZE_DTYPE)
    free_count = SIZE_DTYPE(num_blocks)
    allocated_mask = jnp.zeros((num_blocks,), dtype=jnp.bool_)
    return BlockPool(
        num_blocks=num_blocks,
        block_size=block_size,
        value_class=value_class,
        val_store=val_store,
        free_ids=free_ids,
        free_count=free_count,
        allocated_mask=allocated_mask,
    )


@partial(jax.jit, static_argnums=(1,))
def _block_pool_alloc_jit(
    pool: "BlockPool", num_items: int
) -> tuple["BlockPool", jax.Array, jax.Array]:
    if num_items == 0:
        return (
            pool,
            jnp.zeros((0,), dtype=SIZE_DTYPE),
            jnp.zeros((0,), dtype=jnp.bool_),
        )
    avail = jnp.minimum(pool.free_count, SIZE_DTYPE(pool.num_blocks))
    grant = jnp.minimum(avail, SIZE_DTYPE(min(num_items, pool.num_blocks)))
    new_free_count = avail - grant
    positions = jnp.arange(num_items, dtype=SIZE_DTYPE)
    valid = positions < grant
    pop_idx = (avail.astype(jnp.int32) - jnp.int32(1)) - positions.astype(jnp.int32)
    safe_pop_idx = jnp.where(valid, pop_idx, jnp.int32(0))
    raw_handles = pool.free_ids[safe_pop_idx]
    handles = jnp.where(valid, raw_handles, INVALID_BLOCK_ID)
    mark_idx = jnp.where(valid, raw_handles.astype(jnp.int32), jnp.int32(pool.num_blocks))
    new_allocated = pool.allocated_mask.at[mark_idx].set(True, unique_indices=True, mode="drop")
    return replace(pool, free_count=new_free_count, allocated_mask=new_allocated), handles, valid


@jax.jit
def _block_pool_free_jit(
    pool: "BlockPool", handles: jax.Array, valid: jax.Array | None = None
) -> "BlockPool":
    b = handles.shape[0]
    if b == 0:
        return pool
    in_bounds = _in_bounds_handles(handles, pool.num_blocks)
    h = jnp.where(in_bounds, handles.astype(SIZE_DTYPE), INVALID_BLOCK_ID)
    safe_idx = jnp.where(in_bounds, h.astype(jnp.int32), jnp.int32(0))
    is_live = in_bounds & pool.allocated_mask[safe_idx]
    if valid is not None:
        is_live = is_live & jnp.asarray(valid, dtype=jnp.bool_)

    # Deduplicate intra-batch live handles so repeated frees in one batch remain idempotent.
    sort_keys = jnp.where(is_live, h, INVALID_BLOCK_ID)
    perm = jnp.argsort(sort_keys, stable=True)
    sorted_keys = sort_keys[perm]
    first_sorted = jnp.concatenate(
        [jnp.ones((1,), dtype=jnp.bool_), sorted_keys[1:] != sorted_keys[:-1]]
    )
    first_in_batch = jnp.zeros((b,), dtype=jnp.bool_).at[perm].set(first_sorted)
    unique_live = is_live & first_in_batch

    compacted, n_freed = _compact_array(h, unique_live, fill_value=INVALID_BLOCK_ID)
    avail = jnp.minimum(pool.free_count, SIZE_DTYPE(pool.num_blocks))
    pos = jnp.arange(b, dtype=jnp.int32)
    push_active = pos < n_freed
    dst = jnp.where(push_active, avail.astype(jnp.int32) + pos, jnp.int32(pool.num_blocks))
    new_free_ids = pool.free_ids.at[dst].set(compacted, unique_indices=True, mode="drop")
    new_free_count = jnp.minimum(avail + n_freed.astype(SIZE_DTYPE), SIZE_DTYPE(pool.num_blocks))
    clear_idx = jnp.where(unique_live, h.astype(jnp.int32), jnp.int32(pool.num_blocks))
    new_allocated = pool.allocated_mask.at[clear_idx].set(False, unique_indices=True, mode="drop")
    return replace(
        pool,
        free_ids=new_free_ids,
        free_count=new_free_count,
        allocated_mask=new_allocated,
    )


@jax.jit
def _block_pool_read_jit(pool: "BlockPool", handles: jax.Array) -> Xtructurable:
    in_bounds = _in_bounds_handles(handles, pool.num_blocks)
    safe_h = jnp.where(in_bounds, handles.astype(jnp.int32), jnp.int32(0))
    live = in_bounds & pool.allocated_mask[safe_h]
    default_item = pool.value_class.default()

    if pool.block_size == 1:
        gathered = pool.val_store._map_data(lambda x: x[safe_h])
        return gathered._map_data(
            lambda g, d: jnp.where(live.reshape(live.shape + (1,) * (g.ndim - live.ndim)), g, d),
            default_item,
        )

    offsets = jnp.arange(pool.block_size, dtype=jnp.int32)
    flat_idx = safe_h[..., None] * jnp.int32(pool.block_size) + offsets
    gathered = pool.val_store._map_data(lambda x: x[flat_idx])
    live_block = live[..., None]
    return gathered._map_data(
        lambda g, d: jnp.where(
            live_block.reshape(live_block.shape + (1,) * (g.ndim - live_block.ndim)), g, d
        ),
        default_item,
    )


@partial(jax.jit, static_argnums=(3,))
def _block_pool_write_jit(
    pool: "BlockPool",
    handles: jax.Array,
    values: Xtructurable,
    unique_indices: bool,
    valid: jax.Array | None = None,
) -> "BlockPool":
    b = handles.shape[0]
    if b == 0:
        return pool
    in_bounds = _in_bounds_handles(handles, pool.num_blocks)
    safe_h = jnp.where(in_bounds, handles.astype(jnp.int32), jnp.int32(0))
    eff_valid = in_bounds & pool.allocated_mask[safe_h]
    if valid is not None:
        eff_valid = eff_valid & jnp.asarray(valid, dtype=jnp.bool_)

    if pool.block_size == 1:
        new_store = pool.val_store._map_data(
            lambda s, v: _update_array_on_condition(
                s, safe_h, eff_valid, v, unique_indices=unique_indices
            ),
            values,
        )
        return replace(pool, val_store=new_store)

    if not unique_indices:
        # Elect the first active writer per block handle before flattening slots so
        # concurrent writes to the same block cannot interleave fields/slots.
        sort_keys = jnp.where(eff_valid, safe_h, jnp.int32(pool.num_blocks))
        perm = jnp.argsort(sort_keys, stable=True)
        sorted_keys = sort_keys[perm]
        first_sorted = jnp.concatenate(
            [jnp.ones((1,), dtype=jnp.bool_), sorted_keys[1:] != sorted_keys[:-1]]
        )
        first_in_batch = jnp.zeros((b,), dtype=jnp.bool_).at[perm].set(first_sorted)
        eff_valid = eff_valid & first_in_batch

    offsets = jnp.arange(pool.block_size, dtype=jnp.int32)[None, :]
    flat_idx = (safe_h[:, None] * jnp.int32(pool.block_size) + offsets).reshape(-1)
    flat_valid = jnp.repeat(eff_valid, pool.block_size)
    flat_values = values.reshape((b * pool.block_size,))
    new_store = pool.val_store._map_data(
        lambda s, v: _update_array_on_condition(s, flat_idx, flat_valid, v, unique_indices=True),
        flat_values,
    )
    return replace(pool, val_store=new_store)


@jax.jit
def _block_pool_clear_jit(pool: "BlockPool") -> "BlockPool":
    free_ids = jnp.arange(pool.num_blocks - 1, -1, -1, dtype=SIZE_DTYPE)
    free_count = SIZE_DTYPE(pool.num_blocks)
    allocated_mask = jnp.zeros((pool.num_blocks,), dtype=jnp.bool_)
    return replace(
        pool,
        free_ids=free_ids,
        free_count=free_count,
        allocated_mask=allocated_mask,
    )


@base_dataclass(static_fields=("num_blocks", "block_size", "value_class"))
class BlockPool:
    """Fixed-capacity batched slot/block arena backed by 1D-flattened SoA storage.

    Stores ``val_store`` as a 1D batch of length ``num_blocks * block_size`` to avoid
    TPU 2D short-minor-axis padding while preserving ``jax.grad`` differentiability
    and SoA field access. Tracks ``allocated_mask`` for idempotent ``free``.
    """

    INVALID_ID = INVALID_BLOCK_ID

    num_blocks: int
    block_size: int
    value_class: type[Xtructurable]
    val_store: Xtructurable
    free_ids: jax.Array
    free_count: jax.Array
    allocated_mask: jax.Array

    @property
    def used(self) -> jax.Array:
        return SIZE_DTYPE(self.num_blocks) - self.available

    @property
    def available(self) -> jax.Array:
        return jnp.minimum(self.free_count, SIZE_DTYPE(self.num_blocks))

    @property
    def is_full(self) -> jax.Array:
        return self.available == SIZE_DTYPE(0)

    @staticmethod
    def build(
        num_blocks: int, value_class: type[Xtructurable], *, block_size: int = 1
    ) -> "BlockPool":
        """Build a new fixed-capacity ``BlockPool``."""
        if isinstance(num_blocks, bool):
            raise TypeError(f"`num_blocks` must be an integer, got {num_blocks!r}.")
        if isinstance(block_size, bool):
            raise TypeError(f"`block_size` must be an integer, got {block_size!r}.")
        nb = operator.index(num_blocks)
        bs = operator.index(block_size)
        if nb <= 0:
            raise ValueError(f"`num_blocks` must be positive, got {nb}.")
        if bs < 1:
            raise ValueError(f"`block_size` must be >= 1, got {bs}.")
        if nb * bs > _MAX_INDEX:
            raise ValueError(f"`num_blocks * block_size` ({nb * bs}) exceeds int32 index limit.")
        if not (isinstance(value_class, type) and issubclass(value_class, Xtructurable)):
            raise TypeError("`value_class` must be an Xtructurable subclass.")
        return _block_pool_build_jit(nb, bs, value_class)

    def alloc(self, num_items: int) -> tuple["BlockPool", jax.Array, jax.Array]:
        """Allocate up to ``num_items`` blocks, returning ``(pool, handles, valid)``."""
        if isinstance(num_items, bool):
            raise TypeError(f"`num_items` must be an integer, got {num_items!r}.")
        n = operator.index(num_items)
        if n < 0:
            raise ValueError(f"`num_items` must be non-negative, got {n}.")
        return _block_pool_alloc_jit(self, n)

    def free(self, handles: ArrayLike, valid: ArrayLike | None = None) -> "BlockPool":
        """Idempotently release ``handles`` back to the free-list."""
        h_arr = jnp.asarray(handles)
        if h_arr.ndim > 1:
            raise ValueError(f"`handles` must be scalar or 1D, got shape {h_arr.shape}.")
        if h_arr.ndim == 0:
            h_arr = h_arr[None]
            v_arr = None if valid is None else jnp.asarray(valid, dtype=jnp.bool_).reshape((1,))
        else:
            v_arr = None if valid is None else jnp.asarray(valid, dtype=jnp.bool_)
        if v_arr is not None and v_arr.shape != h_arr.shape:
            raise ValueError(
                f"`valid` shape {v_arr.shape} must match `handles` shape {h_arr.shape}."
            )
        return _block_pool_free_jit(self, h_arr, v_arr)

    def read(self, handles: ArrayLike) -> Xtructurable:
        """Read payload slots/blocks for ``handles``, masking inactive/OOB slots to defaults."""
        h_arr = jnp.asarray(handles)
        return _block_pool_read_jit(self, h_arr)

    def write(
        self,
        handles: ArrayLike,
        values: Xtructurable,
        valid: ArrayLike | None = None,
        *,
        unique_indices: bool = False,
    ) -> "BlockPool":
        """Write ``values`` into live ``handles`` with deterministic first-True-wins semantics."""
        if type(values) is not self.value_class:
            raise TypeError(
                f"Expected values of type {self.value_class.__name__}, got {type(values).__name__}."
            )
        h_arr = jnp.asarray(handles)
        if h_arr.ndim > 1:
            raise ValueError(f"`handles` must be scalar or 1D, got shape {h_arr.shape}.")
        if h_arr.ndim == 0:
            h_arr = h_arr[None]
            v_arr = None if valid is None else jnp.asarray(valid, dtype=jnp.bool_).reshape((1,))
            if self.block_size == 1:
                if values.structured_type == StructuredType.SINGLE:
                    vals = values._map_data(lambda x: x[None, ...])
                elif values.shape == (1,):
                    vals = values
                else:
                    raise ValueError(
                        f"Expected SINGLE or shape (1,) values for scalar handle, got {values.shape}."
                    )
            else:
                if values.shape == (self.block_size,):
                    vals = values._map_data(lambda x: x[None, ...])
                elif values.shape == (1, self.block_size):
                    vals = values
                else:
                    raise ValueError(
                        f"Expected shape ({self.block_size},) for scalar block handle, got {values.shape}."
                    )
        else:
            b = h_arr.shape[0]
            expected_shape = (b,) if self.block_size == 1 else (b, self.block_size)
            if values.shape != expected_shape:
                raise ValueError(
                    f"`values` shape {values.shape} must match {expected_shape} for handles shape {h_arr.shape}."
                )
            vals = values
            v_arr = None if valid is None else jnp.asarray(valid, dtype=jnp.bool_)
        if v_arr is not None and v_arr.shape != h_arr.shape:
            raise ValueError(
                f"`valid` shape {v_arr.shape} must match `handles` shape {h_arr.shape}."
            )
        return _block_pool_write_jit(self, h_arr, vals, unique_indices, v_arr)

    def clear(self) -> "BlockPool":
        """Reset allocation state so all blocks become free without rewriting storage."""
        return _block_pool_clear_jit(self)
