"""Tests for xnp.segment_sum/min/max, xnp.segmented_scan, and xnp.segmented_sort.

Author: tinker495.

Why: Issue #166 adds XLA-portable segmented reductions, O(log N) segmented
associative scans, and single-pass lexicographic segmented sorting across both
arrays and multi-leaf Xtructurable dataclasses. These tests verify empty
segments, out-of-bounds sentinel dropping, forward/reverse scan isolation across
segment boundaries, stable sorting within segments, and extreme key dtypes.
"""

import jax
import jax.numpy as jnp
import pytest

from tests.xnp.shared_data import SimpleData, VectorData
from xtructure import numpy as xnp


def test_segment_reductions_array_and_xtructurable():
    # Author: tinker495. Verify segment_sum/min/max across arrays and Xtructurable leaves,
    # including empty segments, negative/high sentinel segment_ids, num_segments=0, and N=0.
    vals = jnp.array([10.0, 20.0, 30.0, 40.0, 50.0], dtype=jnp.float32)
    # Segment 1 is empty; index 3 (seg=3) and index 4 (seg=-1) are OOB sentinels.
    seg_ids = jnp.array([0, 2, 0, 3, -1], dtype=jnp.int32)

    s_sum = jax.jit(lambda x, s: xnp.segment_sum(x, s, 3))(vals, seg_ids)
    s_min = jax.jit(lambda x, s: xnp.segment_min(x, s, 3))(vals, seg_ids)
    s_max = jax.jit(lambda x, s: xnp.segment_max(x, s, 3))(vals, seg_ids)
    assert jnp.array_equal(s_sum, jnp.array([40.0, 0.0, 20.0], dtype=jnp.float32))
    assert jnp.array_equal(s_min, jnp.array([10.0, jnp.inf, 20.0], dtype=jnp.float32))
    assert jnp.array_equal(s_max, jnp.array([30.0, -jnp.inf, 20.0], dtype=jnp.float32))

    dc = SimpleData(
        id=jnp.array([1, 2, 3, 99, 88], dtype=jnp.uint32),
        value=vals,
    )
    dc_sum = jax.jit(lambda d, s: xnp.segment_sum(d, s, 3))(dc, seg_ids)
    assert jnp.array_equal(dc_sum.id, jnp.array([4, 0, 2], dtype=jnp.uint32))
    assert jnp.array_equal(dc_sum.value, jnp.array([40.0, 0.0, 20.0], dtype=jnp.float32))

    vec = VectorData.default((5,)).replace(
        position=jnp.arange(15, dtype=jnp.float32).reshape(5, 3),
        velocity=jnp.ones((5, 3), dtype=jnp.float32),
    )
    vec_max = xnp.segment_max(vec, seg_ids, 3)
    assert vec_max.shape == (3,)
    assert jnp.array_equal(vec_max.position[0], jnp.array([6.0, 7.0, 8.0], dtype=jnp.float32))
    assert jnp.all(jnp.isneginf(vec_max.position[1]))
    assert jnp.array_equal(vec_max.position[2], jnp.array([3.0, 4.0, 5.0], dtype=jnp.float32))

    assert xnp.segment_sum(vals, seg_ids, 0).shape == (0,)
    empty_dc = SimpleData.default((0,))
    empty_seg = jnp.zeros((0,), dtype=jnp.int32)
    assert jnp.array_equal(
        xnp.segment_sum(empty_dc, empty_seg, 2).id, jnp.zeros((2,), dtype=jnp.uint32)
    )


def test_segmented_scan_forward_reverse_and_boundaries():
    # Author: tinker495. Verify Blelloch head-flag segmented_scan resets cleanly at
    # segment boundaries for forward/reverse, non-contiguous repeats, N<=1, and dataclasses.
    arr = jnp.array([1, 2, 3, 10, 20], dtype=jnp.int32)
    seg = jnp.array([0, 0, 0, 1, 1], dtype=jnp.int32)

    fwd = jax.jit(lambda x, s: xnp.segmented_scan(x, s, lambda a, b: a + b, reverse=False))(
        arr, seg
    )
    rev = jax.jit(lambda x, s: xnp.segmented_scan(x, s, lambda a, b: a + b, reverse=True))(arr, seg)
    assert jnp.array_equal(fwd, jnp.array([1, 3, 6, 10, 30], dtype=jnp.int32))
    assert jnp.array_equal(rev, jnp.array([6, 5, 3, 30, 20], dtype=jnp.int32))

    # Non-contiguous repeated segment IDs must still reset at every boundary change.
    non_contig = jnp.array([0, 0, 1, 0, 0], dtype=jnp.int32)
    assert jnp.array_equal(
        xnp.segmented_scan(arr, non_contig, lambda a, b: a + b, reverse=False),
        jnp.array([1, 3, 3, 10, 30], dtype=jnp.int32),
    )

    dc = SimpleData(
        id=jnp.array([1, 2, 3, 4, 5], dtype=jnp.uint32),
        value=jnp.array([1.0, 2.0, 3.0, 10.0, 20.0], dtype=jnp.float32),
    )
    dc_fwd = jax.jit(
        lambda d, s: xnp.segmented_scan(
            d, s, lambda a, b: a.replace(id=a.id + b.id, value=a.value + b.value)
        )
    )(dc, seg)
    assert jnp.array_equal(dc_fwd.id, jnp.array([1, 3, 6, 4, 9], dtype=jnp.uint32))
    assert jnp.array_equal(dc_fwd.value, jnp.array([1.0, 3.0, 6.0, 10.0, 30.0], dtype=jnp.float32))

    # Single-element and empty inputs preserve shape/values without errors.
    assert jnp.array_equal(xnp.segmented_scan(arr[:1], seg[:1], lambda a, b: a + b), arr[:1])
    assert xnp.segmented_scan(
        SimpleData.default((0,)), jnp.zeros((0,), dtype=jnp.int32), lambda a, b: a
    ).shape == (0,)


def test_segmented_sort_isolation_stability_and_extreme_dtypes():
    # Author: tinker495. Verify 2-key segmented_sort keeps segments isolated, preserves
    # tie order within segments, and handles descending int32.min, uint32, float32, and bool.
    seg = jnp.array([2, 0, 2, 0, 0, 1], dtype=jnp.int32)
    keys = jnp.array([5.0, 3.0, 5.0, 1.0, 3.0, 9.0], dtype=jnp.float32)
    dc = SimpleData(
        id=jnp.array([0, 1, 2, 3, 4, 5], dtype=jnp.uint32),
        value=keys,
    )

    sk, sd = jax.jit(lambda k, d, s: xnp.segmented_sort(k, d, s, stable=True))(keys, dc, seg)
    assert jnp.array_equal(sk, jnp.array([1.0, 3.0, 3.0, 9.0, 5.0, 5.0], dtype=jnp.float32))
    assert jnp.array_equal(sd.id, jnp.array([3, 1, 4, 5, 0, 2], dtype=jnp.uint32))

    sk_desc, sd_desc = xnp.segmented_sort(keys, dc, seg, descending=True, stable=True)
    assert jnp.array_equal(sk_desc, jnp.array([3.0, 3.0, 1.0, 9.0, 5.0, 5.0], dtype=jnp.float32))
    assert jnp.array_equal(sd_desc.id, jnp.array([1, 4, 3, 5, 0, 2], dtype=jnp.uint32))

    for dt, kvals, exp in (
        (jnp.int32, [-2147483648, 0, 2147483647, -1], [0, -2147483648, 2147483647, -1]),
        (jnp.uint32, [0, 4294967295, 10, 1], [4294967295, 0, 10, 1]),
        (jnp.float32, [-jnp.inf, jnp.inf, -1.0, 2.0], [jnp.inf, -jnp.inf, 2.0, -1.0]),
        (jnp.bool_, [False, True, False, True], [True, False, True, False]),
    ):
        k_arr = jnp.array(kvals, dtype=dt)
        s_arr = jnp.array([0, 0, 1, 1], dtype=jnp.int32)
        payload = jnp.arange(4, dtype=jnp.int32)
        res_k, res_p = xnp.segmented_sort(k_arr, payload, s_arr, descending=True)
        assert res_k.dtype == dt
        assert jnp.array_equal(res_k, jnp.array(exp, dtype=dt))
        assert res_p.shape == (4,)

    ek, ed = xnp.segmented_sort(
        jnp.zeros((0,), dtype=jnp.float32),
        SimpleData.default((0,)),
        jnp.zeros((0,), dtype=jnp.int32),
    )
    assert ek.shape == (0,) and ed.shape == (0,)


def test_segment_reductions_pytree_payloads():
    # Author: tinker495. Verify xnp.segment_sum/min/max accept mixed PyTrees
    # (Xtructurable + arrays + None) using shared segment_ids validation and
    # preserve sentinel OOB dropping, empty-segment identities, and num_segments=0.
    vals = jnp.array([10.0, 20.0, 30.0, 40.0, 50.0], dtype=jnp.float32)
    seg_ids = jnp.array([0, 2, 0, 3, -1], dtype=jnp.int32)
    dc = SimpleData(id=jnp.array([1, 2, 3, 99, 88], dtype=jnp.uint32), value=vals)
    vec = jnp.arange(10, dtype=jnp.float32).reshape(5, 2)
    payload = {"dc": dc, "vec": vec, "opt": None}

    res_sum = jax.jit(lambda p, s: xnp.segment_sum(p, s, 3))(payload, seg_ids)
    assert jnp.array_equal(res_sum["dc"].id, jnp.array([4, 0, 2], dtype=jnp.uint32))
    assert jnp.array_equal(
        res_sum["vec"], jnp.array([[4.0, 6.0], [0.0, 0.0], [2.0, 3.0]], dtype=jnp.float32)
    )
    assert res_sum["opt"] is None

    res_min = xnp.segment_min(payload, seg_ids, 3)
    assert jnp.array_equal(res_min["dc"].value, jnp.array([10.0, jnp.inf, 20.0], dtype=jnp.float32))
    assert jnp.all(jnp.isinf(res_min["vec"][1]))

    res_max = xnp.segment_max(payload, seg_ids, 3)
    assert jnp.array_equal(
        res_max["dc"].value, jnp.array([30.0, -jnp.inf, 20.0], dtype=jnp.float32)
    )
    assert res_max["vec"].shape == (3, 2)

    empty_res = xnp.segment_sum(payload, seg_ids, 0)
    assert empty_res["dc"].shape == (0,) and empty_res["vec"].shape == (0, 2)

    with pytest.raises(ValueError):
        xnp.segment_sum((), seg_ids, 3)
    with pytest.raises(ValueError):
        xnp.segment_sum((dc, jnp.zeros((4, 2), dtype=jnp.float32)), seg_ids, 3)


def test_segmented_scan_pytree_payloads():
    # Author: tinker495. Verify xnp.segmented_scan runs associative scans over mixed
    # PyTrees (Xtructurable + arrays + None) in forward/reverse order and rejects mismatches.
    seg = jnp.array([0, 0, 0, 1, 1], dtype=jnp.int32)
    dc = SimpleData(
        id=jnp.array([1, 2, 3, 4, 5], dtype=jnp.uint32),
        value=jnp.array([1.0, 2.0, 3.0, 10.0, 20.0], dtype=jnp.float32),
    )
    weights = jnp.array([1, 10, 100, 1, 2], dtype=jnp.int32)
    payload = (dc, weights, None)

    def _combine(a, b):
        return (
            a[0].replace(id=a[0].id + b[0].id, value=a[0].value + b[0].value),
            a[1] + b[1],
            None,
        )

    fwd_dc, fwd_w, fwd_opt = jax.jit(lambda p, s: xnp.segmented_scan(p, s, _combine))(payload, seg)
    assert jnp.array_equal(fwd_dc.id, jnp.array([1, 3, 6, 4, 9], dtype=jnp.uint32))
    assert jnp.array_equal(fwd_w, jnp.array([1, 11, 111, 1, 3], dtype=jnp.int32))
    assert fwd_opt is None

    rev_dc, rev_w, rev_opt = xnp.segmented_scan(payload, seg, _combine, reverse=True)
    assert jnp.array_equal(rev_dc.value, jnp.array([6.0, 5.0, 3.0, 30.0, 20.0], dtype=jnp.float32))
    assert jnp.array_equal(rev_w, jnp.array([111, 110, 100, 3, 2], dtype=jnp.int32))
    assert rev_opt is None

    s1_dc, s1_w, _ = xnp.segmented_scan((dc[:1], weights[:1], None), seg[:1], _combine)
    assert jnp.array_equal(s1_dc.id, dc[:1].id) and jnp.array_equal(s1_w, weights[:1])

    with pytest.raises(ValueError):
        xnp.segmented_scan((), seg, lambda a, b: a)
    with pytest.raises(ValueError):
        xnp.segmented_scan((dc, weights[:4]), seg, lambda a, b: a)


def test_segmented_sort_pytree_payloads():
    # Author: tinker495. Verify xnp.segmented_sort sorts mixed PyTrees once with a
    # single two-key stablehlo.sort, supports ascending/descending and N=0, and validates inputs.
    seg = jnp.array([2, 0, 2, 0, 0, 1], dtype=jnp.int32)
    keys = jnp.array([5.0, 3.0, 5.0, 1.0, 3.0, 9.0], dtype=jnp.float32)
    dc = SimpleData(id=jnp.array([0, 1, 2, 3, 4, 5], dtype=jnp.uint32), value=keys)
    extra = jnp.arange(12, dtype=jnp.int32).reshape(6, 2)
    payload = {"dc": dc, "extra": extra, "opt": None}

    lowered_ir = (
        jax.jit(lambda k, p, s: xnp.segmented_sort(k, p, s, stable=True))
        .lower(keys, payload, seg)
        .as_text()
    )
    assert lowered_ir.count('"stablehlo.sort"') == 1

    sk, sp = jax.jit(lambda k, p, s: xnp.segmented_sort(k, p, s, stable=True))(keys, payload, seg)
    assert jnp.array_equal(sk, jnp.array([1.0, 3.0, 3.0, 9.0, 5.0, 5.0], dtype=jnp.float32))
    assert jnp.array_equal(sp["dc"].id, jnp.array([3, 1, 4, 5, 0, 2], dtype=jnp.uint32))
    assert jnp.array_equal(sp["extra"][0], jnp.array([6, 7], dtype=jnp.int32))
    assert sp["opt"] is None

    sk_desc, sp_desc = xnp.segmented_sort(keys, payload, seg, descending=True, stable=True)
    assert jnp.array_equal(sk_desc, jnp.array([3.0, 3.0, 1.0, 9.0, 5.0, 5.0], dtype=jnp.float32))
    assert jnp.array_equal(sp_desc["dc"].id, jnp.array([1, 4, 3, 5, 0, 2], dtype=jnp.uint32))

    ek, ep = xnp.segmented_sort(
        jnp.zeros((0,), dtype=jnp.float32),
        (SimpleData.default((0,)), jnp.zeros((0, 2), dtype=jnp.int32)),
        jnp.zeros((0,), dtype=jnp.int32),
    )
    assert ek.shape == (0,) and ep[0].shape == (0,) and ep[1].shape == (0, 2)

    with pytest.raises(ValueError):
        xnp.segmented_sort(keys, (), seg)
    with pytest.raises(ValueError):
        xnp.segmented_sort(keys, (dc, jnp.zeros((5, 2), dtype=jnp.int32)), seg)
