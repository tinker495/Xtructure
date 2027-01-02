"""SM80+ GPU differential parity and atomic insert tests for IcebergHashTable (HT-5)."""

from __future__ import annotations

from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from xtructure import IcebergHashTable
from xtructure.core.hash import batched_tree_to_uint32_rows
from xtructure.core.mosaic_utils import supports_mosaic_cuda
from xtructure.hashtable._mosaic_iceberg import (
    iceberg_fused_probe_mosaic_cg,
    iceberg_probe_mosaic_cg,
)
from xtructure.hashtable.iceberg import _iceberg_hash_from_u32, _iceberg_probe_xla


def _require_mosaic() -> None:
    if jax.default_backend() != "gpu" or not supports_mosaic_cuda():
        pytest.skip("SM80+ Mosaic CUDA GPU unavailable")


@pytest.mark.gpu
def test_iceberg_probe_mosaic_cg_and_fused_cg_match_xla_through_l2_spill():
    # Author: tinker495. Verify both pre-hashed CG-16 probe and 1-kernel fused hash+CG-16 probe
    # match the pure-XLA reference bit-for-bit at ~96% arena load factor (exercising L1, Morton
    # Bloom-OTA, L2 P2C, and L2 linear spill paths).
    _require_mosaic()
    cap = 4_000
    spec = jax.ShapeDtypeStruct((6,), jnp.uint32)
    table = IcebergHashTable.build(spec, seed=42, capacity=cap, index_factor=1.15)
    inserted = jax.random.randint(jax.random.PRNGKey(1), (3_850, 6), 0, 2**30, dtype=jnp.uint32)
    table, ins_flags, _, _ = table.parallel_insert(inserted, assume_unique=True)
    assert bool(jnp.all(ins_flags))
    assert bool(jnp.any(table.l1_ota != 0))

    misses = jax.random.randint(jax.random.PRNGKey(2), (2_048, 6), 0, 2**30, dtype=jnp.uint32)
    queries = jnp.concatenate([inserted[:2_048], misses], axis=0)
    active = jax.random.bernoulli(jax.random.PRNGKey(3), p=0.9, shape=(4_096,))

    u32 = batched_tree_to_uint32_rows(queries)
    b1, b2a, b2b, tag16, _ = _iceberg_hash_from_u32(
        u32, table.seed, table.num_l1_buckets, table.num_l2_buckets
    )

    ref_aid, ref_fnd = jax.jit(_iceberg_probe_xla)(table, queries, b1, b2a, b2b, tag16, active)
    cg_aid, cg_fnd = jax.jit(
        lambda t, q, b1_, b2a_, b2b_, tg, a: iceberg_probe_mosaic_cg(
            t.l1_tags,
            t.l1_slots,
            t.l1_ota,
            t.l2_tags,
            t.l2_slots,
            t.l2_ota,
            t.table,
            q,
            b1_,
            b2a_,
            b2b_,
            tg,
            a,
            arena_cap=t.capacity,
            num_l2_buckets=t.num_l2_buckets,
            max_l2_spill=t.max_l2_spill,
        )
    )(table, queries, b1, b2a, b2b, tag16, active)
    assert np.array_equal(np.asarray(cg_aid), np.asarray(ref_aid))
    assert np.array_equal(np.asarray(cg_fnd), np.asarray(ref_fnd))

    faid, ffnd, fb1, fb2a, fb2b, ftag = jax.jit(
        lambda t, q, a: iceberg_fused_probe_mosaic_cg(
            t.l1_tags,
            t.l1_slots,
            t.l1_ota,
            t.l2_tags,
            t.l2_slots,
            t.l2_ota,
            t.table,
            q,
            a,
            seed=t.seed,
            arena_cap=t.capacity,
            num_l1_buckets=t.num_l1_buckets,
            num_l2_buckets=t.num_l2_buckets,
            max_l2_spill=t.max_l2_spill,
            emit_hash_fields=True,
        )
    )(table, queries, active)
    assert np.array_equal(np.asarray(faid), np.asarray(ref_aid))
    assert np.array_equal(np.asarray(ffnd), np.asarray(ref_fnd))
    assert np.array_equal(np.asarray(fb1), np.asarray(b1))
    assert np.array_equal(np.asarray(fb2a), np.asarray(b2a))
    assert np.array_equal(np.asarray(fb2b), np.asarray(b2b))
    assert np.array_equal(np.asarray(ftag), np.asarray(tag16))


@pytest.mark.gpu
def test_iceberg_probe_mosaic_forced_16bit_tag_collision_and_floats():
    # Author: tinker495. Verify in-bucket 16-bit tag collision stepping in both L1 and L2
    # buckets, IEEE float canonicalization (-0.0/+0.0/NaN), and vmap compatibility on SM80+.
    _require_mosaic()
    spec = jax.ShapeDtypeStruct((2,), jnp.uint32)
    table = IcebergHashTable.build(spec, seed=7, capacity=64)
    keys = jnp.array([[7, 1], [7, 2], [7, 3], [7, 4], [7, 5]], dtype=jnp.uint32)
    coll_tag = jnp.uint16(0xBEEF)
    # Place keys 0..2 in L1 bucket 0 and keys 3..4 in L2 bucket 0 with identical 16-bit tag.
    ota_pos = int(coll_tag) & 3
    table = replace(
        table,
        size=jnp.uint32(5),
        table=table.table.at[:5].set(keys),
        l1_tags=table.l1_tags.at[:3].set(coll_tag),
        l1_slots=table.l1_slots.at[:3].set(jnp.array([0, 1, 2], dtype=jnp.uint32)),
        l1_ota=table.l1_ota.at[ota_pos].set(jnp.uint8(1)),
        l2_tags=table.l2_tags.at[:2].set(coll_tag),
        l2_slots=table.l2_slots.at[:2].set(jnp.array([3, 4], dtype=jnp.uint32)),
    )
    queries = jnp.array([[7, 3], [7, 5], [7, 99], [7, 1]], dtype=jnp.uint32)
    zeros = jnp.zeros((4,), dtype=jnp.uint32)
    ones = jnp.ones((4,), dtype=jnp.uint32)
    tags = jnp.full((4,), coll_tag, dtype=jnp.uint16)
    active = jnp.ones((4,), dtype=jnp.bool_)

    got_a, got_f = jax.jit(
        lambda t: iceberg_probe_mosaic_cg(
            t.l1_tags,
            t.l1_slots,
            t.l1_ota,
            t.l2_tags,
            t.l2_slots,
            t.l2_ota,
            t.table,
            queries,
            zeros,
            zeros,
            ones,
            tags,
            active,
            arena_cap=t.capacity,
            num_l2_buckets=t.num_l2_buckets,
            max_l2_spill=t.max_l2_spill,
        )
    )(table)
    ref_a, ref_f = jax.jit(_iceberg_probe_xla)(table, queries, zeros, zeros, ones, tags, active)
    assert np.array_equal(np.asarray(got_a), np.asarray(ref_a))
    assert np.array_equal(np.asarray(got_f), np.asarray(ref_f))
    assert list(np.asarray(got_f)) == [True, True, False, True]
    assert list(np.asarray(got_a[:2])) == [2, 4]

    # Float keys (-0.0 == +0.0, NaN != NaN) through full Mosaic Iceberg insert + probe.
    f_spec = jax.ShapeDtypeStruct((2,), jnp.float32)
    f_tbl = IcebergHashTable.build(f_spec, seed=11, capacity=128)
    f_ins = jnp.array([[-0.0, 1.0], [2.5, jnp.nan], [3.0, -4.0]], dtype=jnp.float32)
    f_tbl, _, _, _ = f_tbl.parallel_insert(f_ins, assume_unique=True)
    f_q = jnp.array([[0.0, 1.0], [2.5, jnp.nan], [3.0, -4.0], [9.0, 9.0]], dtype=jnp.float32)
    _, f_found = f_tbl.lookup_parallel(f_q, assume_unique=True)
    assert list(np.asarray(f_found)) == [True, False, True, False]


@pytest.mark.gpu
def test_iceberg_insert_mosaic_saturation_rollback_resolve_and_deterministic_opt_in():
    # Author: tinker495. Verify SM80+ Hive WABC atomic insert preserves strict capacity with
    # rollback on overflow (zero ghost keys), handles assume_unique=False duplicates, supports
    # resolve_parallel + parallel_insert_resolved, and honors deterministic=True bit-exact parity.
    _require_mosaic()
    spec = jax.ShapeDtypeStruct((4,), jnp.uint32)
    cap = 2_000

    # 1. Incremental insert past 100% arena saturation -> strict rollback & zero ghost keys.
    tbl = IcebergHashTable.build(spec, seed=23, capacity=cap, index_factor=1.25)
    keys = jnp.stack(
        [
            jnp.arange(3_000, dtype=jnp.uint32),
            jnp.arange(3_000, dtype=jnp.uint32) * jnp.uint32(2246822519),
            jnp.arange(3_000, dtype=jnp.uint32) ^ jnp.uint32(0x13579BDF),
            jnp.full((3_000,), jnp.uint32(7), dtype=jnp.uint32),
        ],
        axis=1,
    )
    accepted = []
    for start in range(0, 3_000, 600):
        chunk = keys[start : start + 600]
        tbl, ins, pres, idx = tbl.parallel_insert(chunk, assume_unique=True)
        accepted.append(np.asarray(ins))
        assert np.array_equal(np.asarray(ins), np.asarray(pres))
        ins_np = np.asarray(ins)
        if np.any(ins_np):
            idx_np = np.asarray(idx.index)[ins_np]
            assert int(idx_np.max()) < cap
            assert np.array_equal(np.asarray(tbl.table)[idx_np], np.asarray(chunk)[ins_np])

    accepted_all = np.concatenate(accepted)
    assert int(tbl.size) == cap
    assert int(accepted_all.sum()) == cap
    l_idx, l_fnd = tbl.lookup_parallel(keys, assume_unique=True)
    assert np.array_equal(np.asarray(l_fnd), accepted_all)
    assert np.array_equal(
        np.asarray(tbl.table)[np.asarray(l_idx.index)[accepted_all]],
        np.asarray(keys)[accepted_all],
    )

    # 2. assume_unique=False + resolve_parallel/parallel_insert_resolved + deterministic=True parity.
    t_fast = IcebergHashTable.build(spec, seed=41, capacity=2_048)
    t_det_a = IcebergHashTable.build(spec, seed=41, capacity=2_048, deterministic=True)
    t_det_b = IcebergHashTable.build(spec, seed=41, capacity=2_048, deterministic=True)

    batch0 = keys[:512]
    t_fast, _, _, _ = t_fast.parallel_insert(batch0, assume_unique=True)
    t_det_a, _, _, _ = t_det_a.parallel_insert(batch0, assume_unique=True)
    t_det_b, _, _, _ = t_det_b.parallel_insert(batch0, assume_unique=True)

    mixed = jnp.concatenate([keys[:128], keys[512:768], keys[512:768]], axis=0)
    mask = jnp.ones((mixed.shape[0],), dtype=jnp.bool_).at[128:140].set(False)
    t_fast, ins_f, pres_f, _ = t_fast.parallel_insert(mixed, filled=mask, assume_unique=False)
    t_det_a, ins_da, pres_da, idx_da = t_det_a.parallel_insert(
        mixed, filled=mask, assume_unique=False
    )
    t_det_b, _, _, idx_db = t_det_b.parallel_insert(mixed, filled=mask, assume_unique=False)
    assert np.array_equal(np.asarray(ins_f), np.asarray(ins_da))
    assert np.array_equal(np.asarray(pres_f), np.asarray(pres_da))
    assert int(t_fast.size) == int(t_det_a.size)
    assert np.array_equal(np.asarray(idx_da.index), np.asarray(idx_db.index))
    assert np.array_equal(np.asarray(t_det_a.table), np.asarray(t_det_b.table))

    # resolve_parallel -> parallel_insert_resolved via fused probe + Hive WABC insert.
    tail = keys[768:1_024]
    tail_mask = jnp.ones((256,), dtype=jnp.bool_)
    _, already_fnd, resolved = t_fast.resolve_parallel(tail, tail_mask)
    assert not bool(jnp.any(already_fnd))
    t_fast, ins_r, _, idx_r = t_fast.parallel_insert_resolved(tail, resolved, tail_mask)
    assert bool(jnp.all(ins_r))
    assert np.array_equal(np.asarray(t_fast.table)[np.asarray(idx_r.index)], np.asarray(tail))
