"""Tests for xnp.compact, xnp.sort_by_key, and xnp.topk primitives.

Author: tinker495.

Why: Issue #165 adds static-shape stream compaction, single-permutation key-value
sorting, and overflow-safe top-k selection across both Xtructurable dataclasses
and standard JAX arrays, along with separating Xtructure extensions from
NumPy/jax.numpy mirrors. These tests verify relative-order stability, size/fill
boundaries, batch-axis normalization for negative axes, extreme dtypes, and JIT
compatibility.
"""

import jax
import jax.numpy as jnp
import pytest

from tests.xnp.shared_data import NestedData, SimpleData, VectorData
from xtructure import FieldDescriptor, Xtructurable
from xtructure import numpy as xnp


class _BitpackedRow(Xtructurable):
    tag: FieldDescriptor.scalar(dtype=jnp.uint8, bits=3, default=0)
    flag: FieldDescriptor.scalar(dtype=jnp.bool_, bits=1, default=False)
    payload: FieldDescriptor.packed_tensor(unpacked_dtype=jnp.uint8, shape=(2,), packed_bits=4)


def test_compact_array_sizes_and_boundaries():
    # Author: tinker495. Verify static-shape compaction for arrays across size=None,
    # truncating size<valid, padding size>valid, all-False, all-True, and empty inputs.
    arr = jnp.array([10, 20, 30, 40, 50], dtype=jnp.int32)
    mask = jnp.array([False, True, False, True, True])

    out_same, count_same = xnp.compact(arr, mask)
    assert out_same.shape == (5,)
    assert jnp.array_equal(out_same, jnp.array([20, 40, 50, 0, 0], dtype=jnp.int32))
    assert int(count_same) == 3

    out_small, count_small = xnp.compact(arr, mask, size=2, fill_value=-1)
    assert out_small.shape == (2,)
    assert jnp.array_equal(out_small, jnp.array([20, 40], dtype=jnp.int32))
    assert int(count_small) == 2

    out_large, count_large = xnp.compact(arr, mask, size=7, fill_value=-9)
    assert out_large.shape == (7,)
    assert jnp.array_equal(out_large, jnp.array([20, 40, 50, -9, -9, -9, -9], dtype=jnp.int32))
    assert int(count_large) == 3

    out_none, count_none = xnp.compact(arr, jnp.zeros((5,), dtype=jnp.bool_), fill_value=-1)
    assert jnp.array_equal(out_none, jnp.full((5,), -1, dtype=jnp.int32))
    assert int(count_none) == 0

    out_all, count_all = xnp.compact(arr, jnp.ones((5,), dtype=jnp.bool_))
    assert jnp.array_equal(out_all, arr)
    assert int(count_all) == 5

    empty = jnp.zeros((0, 2), dtype=jnp.float32)
    out_empty, count_empty = xnp.compact(empty, jnp.zeros((0,), dtype=jnp.bool_), size=3)
    assert out_empty.shape == (3, 2)
    assert jnp.all(out_empty == 0.0)
    assert int(count_empty) == 0


def test_compact_xtructurable_nested_bitpacked_jit_vmap():
    # Author: tinker495. Verify compact on SimpleData, NestedData, packed fields,
    # explicit SINGLE fill_value, jax.jit, and jax.vmap over batched rows.
    items = SimpleData(
        id=jnp.array([10, 20, 30, 40], dtype=jnp.uint32),
        value=jnp.array([1.0, 2.0, 3.0, 4.0], dtype=jnp.float32),
    )
    mask = jnp.array([True, False, False, True])

    compacted, count = jax.jit(lambda x, m: xnp.compact(x, m))(items, mask)
    assert int(count) == 2
    assert jnp.array_equal(compacted.id[:2], jnp.array([10, 40], dtype=jnp.uint32))
    assert jnp.array_equal(compacted.value[:2], jnp.array([1.0, 4.0], dtype=jnp.float32))
    # Default uint32 fill is UINT32_MAX and float32 fill is +inf.
    assert jnp.all(compacted.id[2:] == jnp.uint32(jnp.iinfo(jnp.uint32).max))
    assert jnp.all(jnp.isinf(compacted.value[2:]))

    fill_single = SimpleData(
        id=jnp.array(99, dtype=jnp.uint32), value=jnp.array(-1.0, dtype=jnp.float32)
    )
    compacted_custom, count_custom = xnp.compact(items, mask, size=5, fill_value=fill_single)
    assert compacted_custom.shape == (5,)
    assert int(count_custom) == 2
    assert jnp.array_equal(compacted_custom.id, jnp.array([10, 40, 99, 99, 99], dtype=jnp.uint32))
    assert jnp.array_equal(
        compacted_custom.value, jnp.array([1.0, 4.0, -1.0, -1.0, -1.0], dtype=jnp.float32)
    )

    nested = NestedData(
        simple=items,
        vector=VectorData.default((4,)).replace(
            position=jnp.arange(12, dtype=jnp.float32).reshape(4, 3),
        ),
    )
    nested_out, nested_cnt = xnp.compact(nested, mask, size=3)
    assert int(nested_cnt) == 2
    assert jnp.array_equal(nested_out.simple.id[:2], jnp.array([10, 40], dtype=jnp.uint32))
    assert jnp.array_equal(
        nested_out.vector.position[1], jnp.array([9.0, 10.0, 11.0], dtype=jnp.float32)
    )

    packed = _BitpackedRow.default((3,)).replace(
        tag=jnp.array([1, 2, 3], dtype=jnp.uint8),
        flag=jnp.array([False, True, True]),
    )
    packed_out, packed_cnt = xnp.compact(packed, jnp.array([False, True, False]))
    assert int(packed_cnt) == 1
    assert int(packed_out.tag[0]) == 2
    assert bool(packed_out.flag[0]) is True

    vmapped_in = xnp.stack([items, items])
    vmapped_masks = jnp.array([[True, False, True, False], [False, True, True, True]])
    v_out, v_cnt = jax.vmap(lambda x, m: xnp.compact(x, m))(vmapped_in, vmapped_masks)
    assert jnp.array_equal(v_cnt, jnp.array([2, 3], dtype=jnp.int32))
    assert jnp.array_equal(v_out.id[0, :2], jnp.array([10, 30], dtype=jnp.uint32))
    assert jnp.array_equal(v_out.id[1, :3], jnp.array([20, 30, 40], dtype=jnp.uint32))


def test_sort_by_key_stability_negative_axis_and_extreme_dtypes():
    # Author: tinker495. Verify single-permutation sort_by_key across 1D/2D VectorData
    # (negative axis normalized by batch ndim, not leaf ndim), stable ties, and extreme dtypes.
    data = SimpleData(
        id=jnp.array([0, 1, 2, 3, 4], dtype=jnp.uint32),
        value=jnp.array([10.0, 20.0, 30.0, 40.0, 50.0], dtype=jnp.float32),
    )
    keys = jnp.array([2, 1, 2, 1, 3], dtype=jnp.int32)

    s_keys, s_data = jax.jit(lambda k, d: xnp.sort_by_key(k, d, stable=True))(keys, data)
    assert jnp.array_equal(s_keys, jnp.array([1, 1, 2, 2, 3], dtype=jnp.int32))
    assert jnp.array_equal(s_data.id, jnp.array([1, 3, 0, 2, 4], dtype=jnp.uint32))

    _, s_desc = xnp.sort_by_key(keys, data, descending=True, stable=True)
    assert jnp.array_equal(s_desc.id, jnp.array([4, 0, 2, 1, 3], dtype=jnp.uint32))

    # 2D batch shape (2, 3) with intrinsic leaf shape (3,): axis=-1 must select batch axis 1.
    vec = VectorData.default((2, 3)).replace(
        position=jnp.arange(18, dtype=jnp.float32).reshape(2, 3, 3),
        velocity=jnp.arange(18, dtype=jnp.float32).reshape(2, 3, 3) + 100.0,
    )
    keys_2d = jnp.array([[3.0, 1.0, 2.0], [10.0, 30.0, 20.0]], dtype=jnp.float32)
    sk_2d, svec_2d = xnp.sort_by_key(keys_2d, vec, axis=-1)
    assert jnp.array_equal(
        sk_2d, jnp.array([[1.0, 2.0, 3.0], [10.0, 20.0, 30.0]], dtype=jnp.float32)
    )
    assert jnp.array_equal(svec_2d.position[0, :, 0], jnp.array([3.0, 6.0, 0.0], dtype=jnp.float32))
    assert jnp.array_equal(
        svec_2d.position[1, :, 0], jnp.array([9.0, 15.0, 12.0], dtype=jnp.float32)
    )

    # Extreme signed/unsigned/float/bool keys on raw arrays and dataclasses.
    for dt, kvals in (
        (jnp.int32, [-2147483648, 0, 2147483647, -1]),
        (jnp.uint32, [0, 4294967295, 1, 10]),
        (jnp.float32, [-jnp.inf, -1.0, jnp.inf, 0.0]),
        (jnp.bool_, [False, True, False, True]),
    ):
        k_arr = jnp.array(kvals, dtype=dt)
        payload = jnp.arange(8, dtype=jnp.float32).reshape(4, 2)
        sk, sd = xnp.sort_by_key(k_arr, payload, descending=True)
        assert sk.dtype == dt
        assert jnp.array_equal(sd, payload[jnp.argsort(k_arr, descending=True, stable=True)])

    empty_keys = jnp.zeros((0,), dtype=jnp.int32)
    empty_dc = SimpleData.default((0,))
    ek, ed = xnp.sort_by_key(empty_keys, empty_dc)
    assert ek.shape == (0,) and ed.shape == (0,)


def test_topk_largest_smallest_negative_axis_and_validation():
    # Author: tinker495. Verify xnp.topk preserves original extreme key values,
    # normalizes negative axis against batch ndim, supports k=0/k=N, and rejects bad k.
    data = SimpleData(
        id=jnp.array([100, 101, 102, 103], dtype=jnp.uint32),
        value=jnp.array([0.0, 1.0, 2.0, 3.0], dtype=jnp.float32),
    )
    for dt, kvals, exp_small in (
        (jnp.int32, [-2147483648, 5, 2147483647, -1], [-2147483648, -1]),
        (jnp.uint32, [10, 4294967295, 0, 5], [0, 5]),
        (jnp.float32, [1.0, jnp.inf, -jnp.inf, -2.0], [-jnp.inf, -2.0]),
        (jnp.bool_, [True, False, True, False], [False, False]),
    ):
        k_arr = jnp.array(kvals, dtype=dt)
        tk_sm, td_sm = jax.jit(lambda k, d: xnp.topk(k, d, 2, largest=False))(k_arr, data)
        assert tk_sm.dtype == dt
        assert jnp.array_equal(tk_sm, jnp.array(exp_small, dtype=dt))
        assert td_sm.shape == (2,)

        tk_lg, td_lg = xnp.topk(k_arr, data, 2, largest=True)
        assert tk_lg.dtype == dt
        assert td_lg.shape == (2,)

    vec = VectorData.default((2, 3)).replace(
        position=jnp.arange(18, dtype=jnp.float32).reshape(2, 3, 3),
        velocity=jnp.arange(18, dtype=jnp.float32).reshape(2, 3, 3),
    )
    keys_2d = jnp.array([[3.0, 1.0, 2.0], [10.0, 30.0, 20.0]], dtype=jnp.float32)
    tk2, tv2 = xnp.topk(keys_2d, vec, 2, axis=-1, largest=False)
    assert tk2.shape == (2, 2)
    assert tv2.shape == (2, 2)
    assert jnp.array_equal(tk2, jnp.array([[1.0, 2.0], [10.0, 20.0]], dtype=jnp.float32))
    assert jnp.array_equal(tv2.position[0, :, 0], jnp.array([3.0, 6.0], dtype=jnp.float32))

    # Raw array with trailing payload dimensions and axis=0
    raw_keys = jnp.array([5.0, 1.0, 4.0], dtype=jnp.float32)
    raw_data = jnp.arange(6, dtype=jnp.int32).reshape(3, 2)
    rk, rd = xnp.topk(raw_keys, raw_data, 2, axis=0, largest=True)
    assert jnp.array_equal(rk, jnp.array([5.0, 4.0], dtype=jnp.float32))
    assert jnp.array_equal(rd, jnp.array([[0, 1], [4, 5]], dtype=jnp.int32))

    tk0, td0 = xnp.topk(raw_keys, data[:3], 0, axis=0)
    assert tk0.shape == (0,) and td0.shape == (0,)

    with pytest.raises(ValueError):
        xnp.topk(raw_keys, raw_data, -1, axis=0)
    with pytest.raises(ValueError):
        xnp.topk(raw_keys, raw_data, 4, axis=0)


def test_sort_by_key_single_pass_ir_and_pytree_payloads():
    # Author: tinker495. Verify X-1 (#176): xnp.sort_by_key eliminates extra key-gather
    # ops by using a single jax.lax.sort pass, preserves exact NaN/descending/stable
    # semantics, and supports nested mixed PyTrees (Xtructurable + jax.Array).
    raw_keys = jnp.array([2.0, 1.0, jnp.nan, 2.0, -0.0, 0.0, jnp.inf, -jnp.inf], dtype=jnp.float32)
    raw_payload = jnp.arange(8, dtype=jnp.int32)
    lowered_ir = (
        jax.jit(lambda k, v: xnp.sort_by_key(k, v, descending=True, stable=True))
        .lower(raw_keys, raw_payload)
        .as_text()
    )
    # 1D array payload needs 1 "stablehlo.gather" op for raw_payload and 0 gathers on raw_keys.
    assert lowered_ir.count('"stablehlo.gather"') == 1

    for desc in (False, True):
        expected_perm = jnp.argsort(raw_keys, descending=desc, stable=True)
        sk, sp = xnp.sort_by_key(raw_keys, raw_payload, descending=desc, stable=True)
        assert jnp.array_equal(sp, raw_payload[expected_perm])
        assert jnp.array_equal(sk, raw_keys[expected_perm], equal_nan=True)

    # Nested mixed PyTree (1D and 2D axis=-1) sorted once across all payloads.
    dc = SimpleData(
        id=jnp.array([10, 20, 30, 40], dtype=jnp.uint32),
        value=jnp.array([1.0, 2.0, 3.0, 4.0], dtype=jnp.float32),
    )
    extra = jnp.arange(8, dtype=jnp.int32).reshape(4, 2)
    keys = jnp.array([3, 1, 3, 2], dtype=jnp.int32)
    sk_tree, sorted_dict = jax.jit(
        lambda k, p: xnp.sort_by_key(k, p, descending=False, stable=True)
    )(keys, {"dc": dc, "extra": extra})
    assert jnp.array_equal(sk_tree, jnp.array([1, 2, 3, 3], dtype=jnp.int32))
    assert jnp.array_equal(sorted_dict["dc"].id, jnp.array([20, 40, 10, 30], dtype=jnp.uint32))
    assert jnp.array_equal(
        sorted_dict["extra"], jnp.array([[2, 3], [6, 7], [0, 1], [4, 5]], dtype=jnp.int32)
    )

    keys_2d = jnp.array([[3.0, 1.0, 2.0], [10.0, 30.0, 20.0]], dtype=jnp.float32)
    vec = VectorData.default((2, 3)).replace(
        position=jnp.arange(18, dtype=jnp.float32).reshape(2, 3, 3),
    )
    arr_2d = jnp.arange(6, dtype=jnp.int32).reshape(2, 3)
    _, (svec_2d, sarr_2d) = xnp.sort_by_key(keys_2d, (vec, arr_2d), axis=-1)
    assert jnp.array_equal(svec_2d.position[0, :, 0], jnp.array([3.0, 6.0, 0.0], dtype=jnp.float32))
    assert jnp.array_equal(sarr_2d, jnp.array([[1, 2, 0], [3, 5, 4]], dtype=jnp.int32))

    # Empty PyTree must fail fast.
    with pytest.raises(ValueError):
        xnp.sort_by_key(keys, ())


def test_compact_pytree_payloads_and_fill_validation():
    # Author: tinker495. Verify X-1 (#176): xnp.compact compacts mixed PyTrees of
    # Xtructurable and arrays using a shared prefix sum, handles full and partial None
    # fill_value PyTrees, and rejects mismatched fill_value or empty payloads.
    dc = SimpleData(
        id=jnp.array([10, 20, 30, 40], dtype=jnp.uint32),
        value=jnp.array([1.0, 2.0, 3.0, 4.0], dtype=jnp.float32),
    )
    arr = jnp.array([[1, 2], [3, 4], [5, 6], [7, 8]], dtype=jnp.int32)
    mask = jnp.array([False, True, False, True])

    (c_dc, c_arr), cnt = jax.jit(lambda p, m: xnp.compact(p, m))((dc, arr), mask)
    assert int(cnt) == 2
    assert jnp.array_equal(c_dc.id[:2], jnp.array([20, 40], dtype=jnp.uint32))
    assert jnp.array_equal(c_arr, jnp.array([[3, 4], [7, 8], [0, 0], [0, 0]], dtype=jnp.int32))

    fill_single = SimpleData(
        id=jnp.array(77, dtype=jnp.uint32), value=jnp.array(-5.0, dtype=jnp.float32)
    )
    # Partial None fill_value selects array default (0) while filling Xtructurable with SINGLE.
    out_dict, cnt2 = xnp.compact(
        {"dc": dc, "arr": arr},
        mask,
        size=3,
        fill_value={"dc": fill_single, "arr": None},
    )
    assert int(cnt2) == 2
    assert jnp.array_equal(out_dict["dc"].id, jnp.array([20, 40, 77], dtype=jnp.uint32))
    assert jnp.array_equal(out_dict["arr"], jnp.array([[3, 4], [7, 8], [0, 0]], dtype=jnp.int32))

    with pytest.raises(ValueError):
        xnp.compact((dc, arr), mask, fill_value=fill_single)
    with pytest.raises(ValueError):
        xnp.compact((), mask)


def test_topk_pytree_payloads_and_validation():
    # Author: tinker495. Verify xnp.topk selects top-k indices once across mixed PyTree
    # payloads (dict/tuple mixing Xtructurable, arrays, and None leaves), handles
    # 2D batch axes with axis=-1, largest=False, k=0, jax.jit, and rejects invalid trees.
    dc = SimpleData(
        id=jnp.array([10, 20, 30, 40, 50], dtype=jnp.uint32),
        value=jnp.array([1.0, 2.0, 3.0, 4.0, 5.0], dtype=jnp.float32),
    )
    arr = jnp.arange(10, dtype=jnp.int32).reshape(5, 2)
    keys = jnp.array([2.0, 5.0, 1.0, 4.0, 3.0], dtype=jnp.float32)

    lowered_ir = (
        jax.jit(lambda k, p: xnp.topk(k, p, 3, largest=True)).lower(keys, (dc, arr, None)).as_text()
    )
    assert lowered_ir.count("chlo.top_k") == 1

    tk_hi, (tdc_hi, tarr_hi, topt_hi) = jax.jit(lambda k, p: xnp.topk(k, p, 3, largest=True))(
        keys, (dc, arr, None)
    )
    assert jnp.array_equal(tk_hi, jnp.array([5.0, 4.0, 3.0], dtype=jnp.float32))
    assert jnp.array_equal(tdc_hi.id, jnp.array([20, 40, 50], dtype=jnp.uint32))
    assert jnp.array_equal(tarr_hi, jnp.array([[2, 3], [6, 7], [8, 9]], dtype=jnp.int32))
    assert topt_hi is None

    tk_lo, out_dict = xnp.topk(keys, {"dc": dc, "arr": arr, "opt": None}, 2, largest=False)
    assert jnp.array_equal(tk_lo, jnp.array([1.0, 2.0], dtype=jnp.float32))
    assert jnp.array_equal(out_dict["dc"].id, jnp.array([30, 10], dtype=jnp.uint32))
    assert jnp.array_equal(out_dict["arr"], jnp.array([[4, 5], [0, 1]], dtype=jnp.int32))
    assert out_dict["opt"] is None

    keys_2d = jnp.array([[3.0, 1.0, 2.0], [10.0, 30.0, 20.0]], dtype=jnp.float32)
    vec = VectorData.default((2, 3)).replace(
        position=jnp.arange(18, dtype=jnp.float32).reshape(2, 3, 3),
    )
    arr_2d = jnp.arange(6, dtype=jnp.int32).reshape(2, 3)
    tk2, (tvec2, tarr2) = xnp.topk(keys_2d, (vec, arr_2d), 2, axis=-1, largest=False)
    assert jnp.array_equal(tk2, jnp.array([[1.0, 2.0], [10.0, 20.0]], dtype=jnp.float32))
    assert jnp.array_equal(tvec2.position[0, :, 0], jnp.array([3.0, 6.0], dtype=jnp.float32))
    assert jnp.array_equal(tarr2, jnp.array([[1, 2], [3, 5]], dtype=jnp.int32))

    tk0, (tdc0, tarr0) = xnp.topk(keys, (dc, arr), 0, axis=0)
    assert tk0.shape == (0,) and tdc0.shape == (0,) and tarr0.shape == (0, 2)

    with pytest.raises(ValueError):
        xnp.topk(keys, (), 1)
    with pytest.raises(ValueError):
        xnp.topk(keys, (dc, jnp.zeros((4, 2), dtype=jnp.int32)), 2)
