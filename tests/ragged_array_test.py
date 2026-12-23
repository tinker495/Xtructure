"""Tests for RaggedArray variable-length SoA container.

Author: tinker495.

Why: Issue #168 adds RaggedArray as a 1D-SoA variable-length container with
int32 offsets/sizes/total_size aligned with jax.lax.ragged_all_to_all and
ragged_dot. These tests verify lazy export without aliases, CSR construction
from padded and segment_ids inputs, truncation on max_nnz overflow, ordered
non-overlapping gaps across segment_ids/to_padded/slice_segment/gather_segments/
compact/sort/scan/reduce, and JIT execution.
"""

import jax
import jax.numpy as jnp
import pytest

import xtructure
from tests.testdata import SimpleData, VectorData
from xtructure import RaggedArray


def test_ragged_array_lazy_export_dtypes_and_build():
    # Author: tinker495. Verify RaggedArray is the sole canonical export with int32
    # index metadata and 1D (max_nnz,) values storage.
    assert "RaggedArray" in xtructure.__all__
    assert not hasattr(xtructure, "CSRBatch")

    ra = RaggedArray.build(12, 4, SimpleData)
    assert ra.values.shape == (12,)
    assert ra.offsets.dtype == jnp.int32 and ra.offsets.shape == (4,)
    assert ra.sizes.dtype == jnp.int32 and ra.sizes.shape == (4,)
    assert ra.total_size.dtype == jnp.int32 and int(ra.total_size) == 0

    padded, valid = jax.jit(lambda r: r.to_padded(3))(ra)
    assert padded.shape == (4, 3)
    assert not bool(jnp.any(valid))


def test_ragged_array_from_padded_and_from_segment_ids_roundtrip():
    # Author: tinker495. Verify dense CSR construction from padded batches and
    # unordered segment_ids, including empty segments, OOB filtering, and max_nnz caps.
    padded_in = VectorData.default((4, 3)).replace(
        position=jnp.arange(36, dtype=jnp.float32).reshape(4, 3, 3),
        velocity=jnp.ones((4, 3, 3), dtype=jnp.float32),
    )
    lengths = jnp.array([2, 0, 3, 1], dtype=jnp.int32)
    ra = jax.jit(lambda p, lens: RaggedArray.from_padded(p, lens, max_nnz=8))(padded_in, lengths)

    assert jnp.array_equal(ra.offsets, jnp.array([0, 2, 2, 5], dtype=jnp.int32))
    assert jnp.array_equal(ra.sizes, jnp.array([2, 0, 3, 1], dtype=jnp.int32))
    assert int(ra.total_size) == 6
    assert jnp.array_equal(
        ra.segment_ids(),
        jnp.array([0, 0, 2, 2, 2, 3, 4, 4], dtype=jnp.int32),
    )

    out_pad, out_valid = ra.to_padded(3)
    expected_valid = jnp.array(
        [
            [True, True, False],
            [False, False, False],
            [True, True, True],
            [True, False, False],
        ]
    )
    assert jnp.array_equal(out_valid, expected_valid)
    assert jnp.array_equal(out_pad.position[0, :2], padded_in.position[0, :2])
    assert jnp.array_equal(out_pad.position[2, :3], padded_in.position[2, :3])
    assert jnp.array_equal(out_pad.position[3, :1], padded_in.position[3, :1])
    assert jnp.all(jnp.isinf(out_pad.position[1]))

    # Overflow truncation when total length exceeds max_nnz.
    ra_cap = RaggedArray.from_padded(padded_in, lengths, max_nnz=4)
    assert jnp.array_equal(ra_cap.offsets, jnp.array([0, 2, 2, 4], dtype=jnp.int32))
    assert jnp.array_equal(ra_cap.sizes, jnp.array([2, 0, 2, 0], dtype=jnp.int32))
    assert int(ra_cap.total_size) == 4

    # Unordered segment_ids + valid mask + negative/OOB segment filtering.
    items = SimpleData(
        id=jnp.array([10, 20, 30, 40, 50, 60], dtype=jnp.uint32),
        value=jnp.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0], dtype=jnp.float32),
    )
    seg_ids = jnp.array([2, 0, 4, 2, -1, 0], dtype=jnp.int32)
    valid = jnp.array([True, True, True, True, True, False])
    ra_seg = jax.jit(lambda v, s, m: RaggedArray.from_segment_ids(v, s, 4, valid=m, max_nnz=6))(
        items, seg_ids, valid
    )
    assert jnp.array_equal(ra_seg.offsets, jnp.array([0, 1, 1, 3], dtype=jnp.int32))
    assert jnp.array_equal(ra_seg.sizes, jnp.array([1, 0, 2, 0], dtype=jnp.int32))
    assert int(ra_seg.total_size) == 3
    assert jnp.array_equal(ra_seg.values.id[:3], jnp.array([20, 10, 40], dtype=jnp.uint32))


def test_ragged_array_gaps_slice_gather_compact_and_segment_ops():
    # Author: tinker495. Verify gapped non-overlapping RaggedArray (with empty segments
    # at start, middle, and end) keeps gaps isolated across all operations and under JIT.
    # Layout (max_nnz=10, num_segments=5):
    #   seg 0: empty at offset 0
    #   seg 1: [1, 3) -> ids [10, 20], values [5.0, 2.0]
    #   seg 2: empty at offset 4
    #   seg 3: [5, 8) -> ids [30, 40, 50], values [9.0, 1.0, 4.0]
    #   seg 4: empty at offset 9
    raw_vals = SimpleData(
        id=jnp.array([999, 10, 20, 888, 777, 30, 40, 50, 666, 555], dtype=jnp.uint32),
        value=jnp.array(
            [100.0, 5.0, 2.0, 200.0, 300.0, 9.0, 1.0, 4.0, 400.0, 500.0], dtype=jnp.float32
        ),
    )
    offsets = jnp.array([0, 1, 4, 5, 9], dtype=jnp.int32)
    sizes = jnp.array([0, 2, 0, 3, 0], dtype=jnp.int32)
    ra = RaggedArray.from_parts(raw_vals, offsets, sizes)

    assert int(ra.total_size) == 5
    # Every gap/inactive slot must map to num_segments sentinel (5).
    assert jnp.array_equal(
        ra.segment_ids(),
        jnp.array([5, 1, 1, 5, 5, 3, 3, 3, 5, 5], dtype=jnp.int32),
    )

    # slice_segment handles active, empty, and OOB segment indices.
    s3, v3 = ra.slice_segment(3, 4)
    assert jnp.array_equal(v3, jnp.array([True, True, True, False]))
    assert jnp.array_equal(s3.id[:3], jnp.array([30, 40, 50], dtype=jnp.uint32))
    s_oob, v_oob = ra.slice_segment(-1, 2)
    assert not bool(jnp.any(v_oob))
    assert jnp.all(s_oob.id == jnp.uint32(jnp.iinfo(jnp.uint32).max))

    # gather_segments with reordering, duplication, and OOB index.
    gathered = jax.jit(lambda r, idx: r.gather_segments(idx, max_nnz=8))(
        ra, jnp.array([3, 0, 1, 99, 1], dtype=jnp.int32)
    )
    assert jnp.array_equal(gathered.sizes, jnp.array([3, 0, 2, 0, 2], dtype=jnp.int32))
    assert jnp.array_equal(
        gathered.values.id[:7], jnp.array([30, 40, 50, 10, 20, 10, 20], dtype=jnp.uint32)
    )

    # compact removes internal gaps while preserving segment order and empty segments.
    compacted = jax.jit(lambda r: r.compact())(ra)
    assert jnp.array_equal(compacted.offsets, jnp.array([0, 0, 2, 2, 5], dtype=jnp.int32))
    assert jnp.array_equal(compacted.sizes, jnp.array([0, 2, 0, 3, 0], dtype=jnp.int32))
    assert jnp.array_equal(
        compacted.values.id[:5], jnp.array([10, 20, 30, 40, 50], dtype=jnp.uint32)
    )

    # reduce drops gap slots automatically via sentinel segment_ids.
    red_sum = jax.jit(lambda r: r.reduce("sum"))(ra)
    red_min = ra.reduce("min")
    red_max = ra.reduce("max")
    assert jnp.array_equal(red_sum.value, jnp.array([0.0, 7.0, 0.0, 14.0, 0.0], dtype=jnp.float32))
    assert float(red_min.value[1]) == 2.0 and float(red_min.value[3]) == 1.0
    assert float(red_max.value[1]) == 5.0 and float(red_max.value[3]) == 9.0

    # scan resets at segment boundaries and masks gaps to defaults.
    scanned_fwd = jax.jit(
        lambda r: r.scan(lambda a, b: a.replace(id=a.id + b.id, value=a.value + b.value))
    )(ra)
    assert jnp.array_equal(scanned_fwd.values.value[1:3], jnp.array([5.0, 7.0], dtype=jnp.float32))
    assert jnp.array_equal(
        scanned_fwd.values.value[5:8], jnp.array([9.0, 10.0, 14.0], dtype=jnp.float32)
    )
    assert jnp.isinf(scanned_fwd.values.value[0]) and jnp.isinf(scanned_fwd.values.value[3])

    scanned_rev = ra.scan(
        lambda a, b: a.replace(id=a.id + b.id, value=a.value + b.value), reverse=True
    )
    assert jnp.array_equal(
        scanned_rev.values.value[5:8], jnp.array([14.0, 5.0, 4.0], dtype=jnp.float32)
    )

    # sort packs active elements densely and updates offsets/sizes consistently.
    _, sorted_ra = jax.jit(lambda r: r.sort(r.values.value, descending=True))(ra)
    assert jnp.array_equal(sorted_ra.offsets, jnp.array([0, 0, 2, 2, 5], dtype=jnp.int32))
    assert jnp.array_equal(sorted_ra.sizes, jnp.array([0, 2, 0, 3, 0], dtype=jnp.int32))
    assert jnp.array_equal(
        sorted_ra.values.id[:5], jnp.array([10, 20, 30, 50, 40], dtype=jnp.uint32)
    )

    with pytest.raises(ValueError):
        ra.reduce("mean")  # type: ignore[arg-type]
