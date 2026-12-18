import jax
import jax.numpy as jnp
import pytest

from tests.testdata import HeapValueABC
from xtructure import BGPQ


def test_bgpq_build_defaults_to_float32_and_aligned_buffer():
    # Author: tinker495. BGPQ.build defaults to float32 keys for TPU/GPU native 32-bit
    # arithmetic and sizes key_buffer/val_buffer to (batch_size,) with +inf padding.
    batch_size = 4
    heap = BGPQ.build(16, batch_size, HeapValueABC)

    assert heap.key_store.dtype == jnp.float32
    assert heap.key_buffer.dtype == jnp.float32
    assert heap.key_buffer.shape == (batch_size,)
    assert heap.val_buffer.shape == (batch_size,)
    assert jnp.all(jnp.isinf(heap.key_buffer))

    def _step(h: BGPQ, k: jax.Array, v: HeapValueABC) -> BGPQ:
        return h.insert(k, v)

    keys = jnp.array([4.0, 2.0, jnp.inf, jnp.inf], dtype=jnp.float32)
    vals = HeapValueABC.default((batch_size,))
    updated = jax.jit(_step)(heap, keys, vals)
    assert updated.size == 2
    assert float(updated.min_key) == 2.0

    batched_heap = jax.tree_util.tree_map(lambda x: jnp.stack([x, x]), heap)
    batched_keys = jnp.stack([keys, keys + 1.0])
    batched_vals = jax.tree_util.tree_map(lambda x: jnp.stack([x, x]), vals)
    vmapped = jax.vmap(_step)(batched_heap, batched_keys, batched_vals)
    assert jnp.array_equal(
        jax.vmap(lambda h: h.min_key)(vmapped),
        jnp.array([2.0, 3.0], dtype=jnp.float32),
    )


def test_bgpq_mixed_key_dtype_normalized_across_entrypoints():
    # Author: tinker495. Public BGPQ insert and merge entrypoints normalize incoming
    # block_key to heap.key_store.dtype so key_buffer never mutates its dtype in loops.
    batch_size = 4
    for store_dtype, input_dtype in ((jnp.float16, jnp.float32), (jnp.float32, jnp.float16)):
        heap = BGPQ.build(16, batch_size, HeapValueABC, key_dtype=store_dtype)
        vals = HeapValueABC.default((batch_size,))
        keys = jnp.array([1.0, 3.0, 2.0, jnp.inf], dtype=input_dtype)
        sorted_keys = jnp.array([1.0, 2.0, 3.0, jnp.inf], dtype=input_dtype)
        mask = jnp.array([True, True, False, False])

        for candidate in (
            heap.insert(keys, vals),
            heap.insert_sorted(sorted_keys, vals),
            heap.insert_sorted_masked(sorted_keys, vals, mask),
            heap.insert_rows(
                jnp.stack([keys, keys]),
                jax.tree_util.tree_map(lambda x: jnp.stack([x, x]), vals),
                jnp.array(2, dtype=jnp.int32),
            ),
            heap.insert_sorted_rows(
                jnp.stack([sorted_keys, sorted_keys]),
                jax.tree_util.tree_map(lambda x: jnp.stack([x, x]), vals),
                jnp.array(2, dtype=jnp.int32),
            ),
            heap.merge_buffer(keys, vals)[0],
        ):
            assert candidate.key_store.dtype == store_dtype
            assert candidate.key_buffer.dtype == store_dtype


def test_bgpq_batch_size_one_and_branch_size_one_edge_cases():
    # Author: tinker495. Verify (batch_size,) buffer invariants and _next(0, 0) guard
    # when batch_size=1 and branch_size=1 (single-row full heap eviction).
    heap = BGPQ.build(1, 1, HeapValueABC)
    assert heap.branch_size == 1
    assert heap.batch_size == 1
    assert heap.key_buffer.shape == (1,)

    v1 = HeapValueABC.default((1,)).replace(a=jnp.array([10], dtype=jnp.uint8))
    v2 = HeapValueABC.default((1,)).replace(a=jnp.array([20], dtype=jnp.uint8))
    heap = heap.insert(jnp.array([5.0], dtype=jnp.float32), v1)
    assert heap.size == 1
    assert float(heap.min_key) == 5.0

    # Full single-row heap keeps the smaller key on eviction and avoids shift UB.
    heap = heap.insert(jnp.array([2.0], dtype=jnp.float32), v2)
    assert heap.size == 1
    assert float(heap.min_key) == 2.0
    assert int(heap.val_store.a[0, 0]) == 20

    heap, min_k, min_v = heap.delete_mins()
    assert heap.size == 0
    assert float(min_k[0]) == 2.0
    assert int(min_v.a[0]) == 20


def test_bgpq_full_buffer_overflow_preserves_tail_inf():
    # Author: tinker495. Filling batch_size - 1 buffer entries and inserting 1 more
    # active element overflows the buffer into the heap while keeping a +inf tail slot.
    batch_size = 4
    heap = BGPQ.build(16, batch_size, HeapValueABC)
    vals = HeapValueABC.default((batch_size,))

    heap = heap.insert(jnp.array([1.0, 2.0, 3.0, 4.0], dtype=jnp.float32), vals)
    heap = heap.insert(jnp.array([5.0, 6.0, 7.0, jnp.inf], dtype=jnp.float32), vals)
    assert heap.buffer_size == 3
    assert jnp.isposinf(heap.key_buffer[-1])

    heap = heap.insert(jnp.array([8.0, jnp.inf, jnp.inf, jnp.inf], dtype=jnp.float32), vals)
    assert heap.heap_size == 1
    assert heap.buffer_size == 0
    assert heap.size == 8
    assert jnp.all(jnp.isinf(heap.key_buffer))


def test_bgpq_pytree_and_array_values():
    # Author: tinker495. Verify BGPQ supports single jax.ShapeDtypeStruct and mixed
    # dict/tuple PyTree value specs across build, batch padding, insert variants, and delete_mins.
    batch_size = 4

    # 1. Single ShapeDtypeStruct array payload
    arr_spec = jax.ShapeDtypeStruct((2,), jnp.int32)
    arr_heap = BGPQ.build(16, batch_size, arr_spec)
    assert arr_heap.val_store.shape == (4, batch_size, 2)
    assert arr_heap.val_buffer.shape == (batch_size, 2)

    k1, v1 = BGPQ.make_batched(
        jnp.array([4.0, 1.0, 3.0], dtype=jnp.float32),
        jnp.array([[40, 41], [10, 11], [30, 31]], dtype=jnp.int32),
        batch_size,
    )
    arr_heap = arr_heap.insert(k1, v1)
    k2, v2 = arr_heap.make_batched_like(
        jnp.array([2.0, 5.0], dtype=jnp.float32),
        jnp.array([[20, 21], [50, 51]], dtype=jnp.int32),
    )
    arr_heap = arr_heap.insert_sorted_masked(
        k2, v2, jnp.array([True, False, False, False], dtype=jnp.bool_)
    )
    arr_heap, min_k, min_v = arr_heap.delete_mins()
    assert jnp.array_equal(min_k, jnp.array([1.0, 2.0, 3.0, 4.0], dtype=jnp.float32))
    assert jnp.array_equal(
        min_v, jnp.array([[10, 11], [20, 21], [30, 31], [40, 41]], dtype=jnp.int32)
    )

    # 2. Mixed dict/tuple PyTree combining Xtructurable and ShapeDtypeStruct leaves
    mixed_spec = {
        "item": HeapValueABC,
        "meta": (
            jax.ShapeDtypeStruct((), jnp.int32),
            jax.ShapeDtypeStruct((2,), jnp.float32),
        ),
    }
    mixed_heap = BGPQ.build(12, batch_size, mixed_spec)
    assert mixed_heap.branch_size == 3

    items = HeapValueABC.default((batch_size,)).replace(a=jnp.array([9, 2, 7, 5], dtype=jnp.uint8))
    payload = {
        "item": items,
        "meta": (
            jnp.array([90, 20, 70, 50], dtype=jnp.int32),
            jnp.array([[9.0, 0.1], [2.0, 0.2], [7.0, 0.3], [5.0, 0.4]], dtype=jnp.float32),
        ),
    }
    keys = jnp.array([9.0, 2.0, 7.0, 5.0], dtype=jnp.float32)
    mixed_heap = mixed_heap.insert(keys, payload)

    sorted_keys = jnp.array([1.0, 6.0, 8.0, 10.0], dtype=jnp.float32)
    sorted_payload = {
        "item": HeapValueABC.default((batch_size,)).replace(
            a=jnp.array([1, 6, 8, 10], dtype=jnp.uint8)
        ),
        "meta": (
            jnp.array([10, 60, 80, 100], dtype=jnp.int32),
            jnp.array([[1.0, 1.1], [6.0, 1.2], [8.0, 1.3], [10.0, 1.4]], dtype=jnp.float32),
        ),
    }
    mixed_heap = mixed_heap.insert_rows(
        jnp.stack([sorted_keys, sorted_keys]),
        jax.tree_util.tree_map(lambda x: jnp.stack([x, x]), sorted_payload),
        jnp.array(1, dtype=jnp.int32),
    )
    mixed_heap, out_k, out_v = mixed_heap.delete_mins()
    assert jnp.array_equal(out_k, jnp.array([1.0, 2.0, 5.0, 6.0], dtype=jnp.float32))
    assert jnp.array_equal(out_v["item"].a, jnp.array([1, 2, 5, 6], dtype=jnp.uint8))
    assert jnp.array_equal(out_v["meta"][0], jnp.array([10, 20, 50, 60], dtype=jnp.int32))
    assert jnp.allclose(
        out_v["meta"][1],
        jnp.array([[1.0, 1.1], [2.0, 0.2], [5.0, 0.4], [6.0, 1.2]], dtype=jnp.float32),
    )

    # 3. Direct coverage of insert_sorted, insert_sorted_rows, merge_buffer, and tie ordering
    tie_heap = BGPQ.build(16, batch_size, jax.ShapeDtypeStruct((), jnp.int32))
    tie_heap = tie_heap.insert_sorted(
        jnp.array([2.0, 2.0, jnp.inf, jnp.inf], dtype=jnp.float32),
        jnp.array([101, 102, 0, 0], dtype=jnp.int32),
    )
    tie_heap = tie_heap.insert_sorted_rows(
        jnp.array([[1.0, 2.0, 3.0, jnp.inf]], dtype=jnp.float32),
        jnp.array([[201, 202, 203, 0]], dtype=jnp.int32),
        jnp.array(1, dtype=jnp.int32),
    )
    merged_heap, mb_k, mb_v, mb_overflow = tie_heap.merge_buffer(
        jnp.array([2.0, jnp.inf, jnp.inf, jnp.inf], dtype=jnp.float32),
        jnp.array([301, 0, 0, 0], dtype=jnp.int32),
    )
    assert not bool(mb_overflow)
    assert jnp.isinf(mb_k[0])
    assert int(mb_v[0]) == 0
    assert int(merged_heap.buffer_size) == 2
    tie_heap, tk, tv = tie_heap.delete_mins()
    assert jnp.array_equal(tk, jnp.array([1.0, 2.0, 2.0, 2.0], dtype=jnp.float32))
    assert jnp.array_equal(tv, jnp.array([201, 101, 102, 202], dtype=jnp.int32))

    with pytest.raises(ValueError, match="non-empty"):
        BGPQ.build(8, batch_size, {})
    with pytest.raises(ValueError, match="non-empty"):
        BGPQ.build(8, batch_size, {"a": HeapValueABC, "b": {}})
    with pytest.raises(ValueError, match="non-negative"):
        BGPQ.build(8, batch_size, jax.ShapeDtypeStruct((-1,), jnp.float32))
    with pytest.raises(TypeError, match="Xtructurable subclasses or jax.ShapeDtypeStruct"):
        BGPQ.build(8, batch_size, (HeapValueABC, None))
    with pytest.raises(TypeError, match="Xtructurable subclasses or jax.ShapeDtypeStruct"):
        BGPQ.build(8, batch_size, {"value": 123})
    with pytest.raises(TypeError, match="Xtructurable subclasses or jax.ShapeDtypeStruct"):
        BGPQ.build(8, batch_size, jnp.zeros((2,), dtype=jnp.float32))
