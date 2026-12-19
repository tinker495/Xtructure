"""Tests for BlockPool fixed-capacity batched slot/block arena.

Author: tinker495.

Why: Issue #167 introduces BlockPool as a static-shape, 1D-flattened SoA arena
with uint32 handles and allocated_mask tracking. These tests verify lazy public
export without duplicate aliases, partial allocation on exhaustion, idempotent
free under double-free/intra-batch duplicates/negative OOB handles, block_size>1
reads and first-True-wins writes, jax.grad differentiability, and jax.jit.
"""

import jax
import jax.numpy as jnp
import pytest

import xtructure
from tests.testdata import SimpleData, VectorData
from xtructure import BlockPool


def test_block_pool_lazy_export_and_no_aliases():
    # Author: tinker495. Ensure BlockPool is the sole canonical export without aliases.
    assert "BlockPool" in xtructure.__all__
    assert not hasattr(xtructure, "SlotPool")
    assert not hasattr(xtructure, "SlabArena")


def test_block_pool_alloc_write_read_free_and_clear_slot_mode():
    # Author: tinker495. Verify lifecycle for block_size=1 including partial alloc,
    # masked defaults for unallocated slots, clear, and slot reuse.
    pool = BlockPool.build(4, SimpleData, block_size=1)
    assert int(pool.used) == 0
    assert int(pool.available) == 4
    assert not bool(pool.is_full)

    pool, h1, v1 = jax.jit(lambda p: p.alloc(3))(pool)
    assert jnp.array_equal(h1, jnp.array([0, 1, 2], dtype=jnp.uint32))
    assert jnp.array_equal(v1, jnp.array([True, True, True]))
    assert int(pool.used) == 3
    assert int(pool.available) == 1

    # Partial allocation when capacity is nearly exhausted.
    pool, h2, v2 = pool.alloc(3)
    assert jnp.array_equal(
        h2, jnp.array([3, BlockPool.INVALID_ID, BlockPool.INVALID_ID], dtype=jnp.uint32)
    )
    assert jnp.array_equal(v2, jnp.array([True, False, False]))
    assert bool(pool.is_full)

    vals = SimpleData(
        id=jnp.array([10, 20, 30, 40], dtype=jnp.uint32),
        value=jnp.array([1.5, 2.5, 3.5, 4.5], dtype=jnp.float32),
    )
    pool = jax.jit(lambda p, h, v: p.write(h, v))(
        pool, jnp.array([0, 1, 2, 3], dtype=jnp.uint32), vals
    )
    read_back = jax.jit(lambda p, h: p.read(h))(pool, jnp.array([2, 0], dtype=jnp.uint32))
    assert jnp.array_equal(read_back.id, jnp.array([30, 10], dtype=jnp.uint32))
    assert jnp.array_equal(read_back.value, jnp.array([3.5, 1.5], dtype=jnp.float32))

    # Scalar handle read/write.
    pool = pool.write(1, SimpleData(id=jnp.uint32(99), value=jnp.float32(9.0)))
    single = pool.read(1)
    assert int(single.id) == 99 and float(single.value) == 9.0

    # Free two handles, then allocate again.
    pool = jax.jit(lambda p, h: p.free(h))(pool, jnp.array([1, 3], dtype=jnp.uint32))
    assert int(pool.used) == 2
    assert int(pool.available) == 2

    # Unallocated slots mask to value_class.default().
    masked = pool.read(jnp.array([0, 1, 99, -1], dtype=jnp.int32))
    assert int(masked.id[0]) == 10
    assert int(masked.id[1]) == int(jnp.iinfo(jnp.uint32).max)
    assert int(masked.id[2]) == int(jnp.iinfo(jnp.uint32).max)
    assert int(masked.id[3]) == int(jnp.iinfo(jnp.uint32).max)

    pool, h3, v3 = pool.alloc(2)
    assert jnp.array_equal(v3, jnp.array([True, True]))
    assert set(int(x) for x in h3.tolist()) == {1, 3}

    cleared = pool.clear()
    assert int(cleared.used) == 0
    assert int(cleared.available) == 4
    assert int(cleared.read(0).id) == int(jnp.iinfo(jnp.uint32).max)


def test_block_pool_idempotent_free_and_duplicate_write_resolution():
    # Author: tinker495. Verify double-free, intra-batch duplicate free, negative/OOB
    # handle guards, and first-True-wins write resolution for block_size=1 and block_size=4.
    pool = BlockPool.build(6, SimpleData, block_size=1)
    pool, handles, _ = pool.alloc(3)

    # Free handle 1 twice across calls, duplicate within batch, plus -1 / 99 / INVALID_ID / valid=False.
    pool = pool.free(
        jnp.array([1, 1, -1, 99, 0], dtype=jnp.int32),
        valid=jnp.array([True, True, True, True, False]),
    )
    assert int(pool.used) == 2
    assert int(pool.available) == 4

    # Double-free on already freed handle 1 must be a strict no-op.
    pool_again = pool.free(jnp.array([1, 1], dtype=jnp.uint32))
    assert int(pool_again.used) == 2
    assert int(pool_again.available) == 4

    # First-True-wins duplicate writes on block_size=1.
    dup_vals = SimpleData(
        id=jnp.array([111, 222, 333], dtype=jnp.uint32),
        value=jnp.array([1.0, 2.0, 3.0], dtype=jnp.float32),
    )
    pool_w = pool.write(
        jnp.array([0, 0, 2], dtype=jnp.uint32),
        dup_vals,
        valid=jnp.array([False, True, True]),
        unique_indices=False,
    )
    assert int(pool_w.read(0).id) == 222
    assert int(pool_w.read(2).id) == 333

    # Multi-slot block_size=4 tests.
    bpool = BlockPool.build(4, VectorData, block_size=4)
    bpool, bhandles, bvalid = bpool.alloc(2)
    assert jnp.array_equal(bvalid, jnp.array([True, True]))

    bvals = VectorData.default((2, 4)).replace(
        position=jnp.arange(2 * 4 * 3, dtype=jnp.float32).reshape(2, 4, 3),
        velocity=jnp.ones((2, 4, 3), dtype=jnp.float32),
    )
    # Two writes to bhandles[0]: first active writer must win across all 4 slots.
    bpool = bpool.write(
        jnp.array([bhandles[0], bhandles[0]], dtype=jnp.uint32),
        bvals,
        unique_indices=False,
    )
    read_blocks = bpool.read(jnp.array([int(bhandles[0]), 3], dtype=jnp.int32))
    assert read_blocks.shape == (2, 4)
    assert jnp.array_equal(read_blocks.position[0], bvals.position[0])
    assert jnp.all(jnp.isinf(read_blocks.position[1]))

    # unique_indices=True fast path on distinct handles.
    bpool = bpool.write(bhandles, bvals, unique_indices=True)
    assert jnp.array_equal(bpool.read(bhandles[1]).position, bvals.position[1])

    with pytest.raises(ValueError):
        BlockPool.build(0, SimpleData)
    with pytest.raises(ValueError):
        BlockPool.build(4, SimpleData, block_size=0)


def test_block_pool_jax_grad_on_float_leaves():
    # Author: tinker495. Verify BlockPool's flattened SoA storage preserves jax.grad
    # through write and read on continuous float fields.
    base_pool = BlockPool.build(4, SimpleData, block_size=1)
    base_pool, handles, _ = base_pool.alloc(2)

    def loss_fn(x: jax.Array) -> jax.Array:
        vals = SimpleData(id=jnp.array([1, 2], dtype=jnp.uint32), value=x)
        updated = base_pool.write(handles, vals, unique_indices=True)
        out = updated.read(handles)
        return jnp.sum(out.value**2)

    x_in = jnp.array([3.0, -4.0], dtype=jnp.float32)
    grad_x = jax.jit(jax.grad(loss_fn))(x_in)
    assert jnp.allclose(grad_x, jnp.array([6.0, -8.0], dtype=jnp.float32))
