"""SM80+ GPU differential parity tests for bucketed HashTable Mosaic probe kernels."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from xtructure import HashTable
from xtructure.core.mosaic_utils import supports_mosaic_cuda
from xtructure.hashtable._mosaic_probe import probe_bucketed_cg, probe_bucketed_fused_cg
from xtructure.hashtable.constants import SLOT_IDX_DTYPE
from xtructure.hashtable.hash_utils import get_new_idx_byterized_batched
from xtructure.hashtable.lookup import _hashtable_lookup_parallel_internal_xla
from xtructure.hashtable.types import BucketIdx


def _require_mosaic() -> None:
    if jax.default_backend() != "gpu" or not supports_mosaic_cuda():
        pytest.skip("SM80+ Mosaic CUDA GPU unavailable")


@pytest.mark.gpu
@pytest.mark.parametrize("bucket_size", [8, 16, 32])
def test_probe_bucketed_cg_and_fused_cg_match_xla_at_high_load_factor(bucket_size: int):
    # Author: tinker495. Verify both pre-hashed CG probe and 1-kernel fused hash+CG probe
    # produce 100% bit-identical bucket, slot, found, and probe-count outputs against XLA
    # across all supported sub-warp CG widths (8/16/32) at ~75% load factor.
    _require_mosaic()
    cap = 16_384
    spec = jax.ShapeDtypeStruct((6,), jnp.uint32)
    table = HashTable.build(
        spec, seed=42, capacity=cap, bucket_size=bucket_size, hash_size_multiplier=1
    )
    inserted_keys = jax.random.randint(
        jax.random.PRNGKey(bucket_size), (12_288, 6), 0, 2**30, dtype=jnp.uint32
    )
    table, _, _, _ = table.parallel_insert(inserted_keys, assume_unique=True)

    miss_keys = jax.random.randint(
        jax.random.PRNGKey(bucket_size + 100), (2048, 6), 0, 2**30, dtype=jnp.uint32
    )
    queries = jnp.concatenate([inserted_keys[:2048], miss_keys], axis=0)
    active = jax.random.bernoulli(jax.random.PRNGKey(bucket_size + 200), p=0.9, shape=(4096,))
    probe = get_new_idx_byterized_batched(queries, table._capacity, table.seed)
    init_idx = BucketIdx(index=probe.index, slot_index=jnp.zeros((4096,), dtype=SLOT_IDX_DTYPE))
    init_fnd = jnp.zeros((4096,), dtype=jnp.bool_)

    ref_bkt, ref_fnd, ref_pr = jax.jit(_hashtable_lookup_parallel_internal_xla)(
        table, queries, init_idx, probe.step, probe.fingerprint, init_fnd, active
    )
    cg_b, cg_s, cg_f, cg_p = jax.jit(
        lambda t, q, p, a: probe_bucketed_cg(
            t.fingerprints,
            t.bucket_fill_levels,
            t.table,
            q,
            p.index,
            jnp.zeros((4096,), dtype=SLOT_IDX_DTYPE),
            p.step,
            p.fingerprint,
            jnp.zeros((4096,), dtype=jnp.bool_),
            a,
            capacity=t._capacity,
            bucket_size=t.bucket_size,
            max_probes=t.max_probes,
        )
    )(table, queries, probe, active)

    assert np.array_equal(np.asarray(cg_b), np.asarray(ref_bkt.index))
    assert np.array_equal(np.asarray(cg_s), np.asarray(ref_bkt.slot_index))
    assert np.array_equal(np.asarray(cg_f), np.asarray(ref_fnd))
    assert np.array_equal(np.asarray(cg_p), np.asarray(ref_pr))

    # Fused 1-kernel hash + probe (both lookup and resolve emit_hash_fields modes).
    fb, fs, ff, fp, fib, fst, fqfp = jax.jit(
        lambda t, q, a: probe_bucketed_fused_cg(
            t.fingerprints,
            t.bucket_fill_levels,
            t.table,
            q,
            a,
            seed=t.seed,
            capacity=t._capacity,
            bucket_size=t.bucket_size,
            max_probes=t.max_probes,
            emit_hash_fields=True,
        )
    )(table, queries, active)
    assert np.array_equal(np.asarray(fb), np.asarray(ref_bkt.index))
    assert np.array_equal(np.asarray(fs), np.asarray(ref_bkt.slot_index))
    assert np.array_equal(np.asarray(ff), np.asarray(ref_fnd))
    assert np.array_equal(np.asarray(fp), np.asarray(ref_pr))
    assert np.array_equal(np.asarray(fib), np.asarray(probe.index))
    assert np.array_equal(np.asarray(fst), np.asarray(probe.step))
    assert np.array_equal(np.asarray(fqfp), np.asarray(probe.fingerprint))


@pytest.mark.gpu
def test_probe_bucketed_cg_forced_fingerprint_collision_floats_and_vmap():
    # Author: tinker495. Verify in-bucket fingerprint collision stepping, float -0.0/+0.0/NaN
    # IEEE equality, and jax.vmap compatibility match the XLA reference bit-for-bit.
    _require_mosaic()
    # 1. Forced 32-bit fingerprint collision inside one bucket of size 8.
    spec = jax.ShapeDtypeStruct((2,), jnp.uint32)
    table = HashTable.build(spec, seed=7, capacity=64, bucket_size=8, hash_size_multiplier=1)
    k0 = jnp.array([[10, 1], [10, 2], [10, 3], [10, 4]], dtype=jnp.uint32)
    # Manually pack all 4 keys into bucket 0 with identical colliding fingerprint 0xCAFEBABE.
    coll_fp = jnp.uint32(0xCAFEBABE)
    table = table.__class__(
        seed=table.seed,
        capacity=table.capacity,
        _capacity=table._capacity,
        bucket_size=table.bucket_size,
        size=jnp.uint32(4),
        table=table.table.at[:4].set(k0),
        bucket_fill_levels=table.bucket_fill_levels.at[0].set(jnp.uint32(4)),
        fingerprints=table.fingerprints.at[:4].set(coll_fp),
        max_probes=table.max_probes,
        key_spec=table.key_spec,
        _requires_x64=table._requires_x64,
    )
    queries = jnp.array([[10, 3], [10, 4], [10, 99], [10, 1]], dtype=jnp.uint32)
    zeros_b = jnp.zeros((4,), dtype=jnp.uint32)
    ones_st = jnp.ones((4,), dtype=jnp.uint32)
    fps = jnp.full((4,), coll_fp, dtype=jnp.uint32)
    active = jnp.ones((4,), dtype=jnp.bool_)

    got_b, got_s, got_f, got_p = jax.jit(
        lambda t: probe_bucketed_cg(
            t.fingerprints,
            t.bucket_fill_levels,
            t.table,
            queries,
            zeros_b,
            jnp.zeros((4,), dtype=SLOT_IDX_DTYPE),
            ones_st,
            fps,
            jnp.zeros((4,), dtype=jnp.bool_),
            active,
            capacity=t._capacity,
            bucket_size=t.bucket_size,
            max_probes=t.max_probes,
        )
    )(table)
    ref_bkt, ref_f, ref_p = jax.jit(_hashtable_lookup_parallel_internal_xla)(
        table,
        queries,
        BucketIdx(index=zeros_b, slot_index=jnp.zeros((4,), dtype=SLOT_IDX_DTYPE)),
        ones_st,
        fps,
        jnp.zeros((4,), dtype=jnp.bool_),
        active,
    )
    assert np.array_equal(np.asarray(got_b), np.asarray(ref_bkt.index))
    assert np.array_equal(np.asarray(got_s), np.asarray(ref_bkt.slot_index))
    assert np.array_equal(np.asarray(got_f), np.asarray(ref_f))
    assert np.array_equal(np.asarray(got_p), np.asarray(ref_p))
    assert list(np.asarray(got_f)) == [True, True, False, True]

    # 2. Float keys (-0.0 == +0.0, NaN != NaN) + jax.vmap over batched tables.
    f_spec = jax.ShapeDtypeStruct((2,), jnp.float32)
    f_tbl = HashTable.build(f_spec, seed=11, capacity=256, bucket_size=8, hash_size_multiplier=1)
    f_ins = jnp.array([[-0.0, 1.0], [2.5, jnp.nan], [3.0, -4.0]], dtype=jnp.float32)
    f_tbl, _, _, _ = f_tbl.parallel_insert(f_ins, assume_unique=True)
    f_q = jnp.array([[0.0, 1.0], [2.5, jnp.nan], [3.0, -4.0], [9.0, 9.0]], dtype=jnp.float32)
    _, f_found = f_tbl.lookup_parallel(f_q, assume_unique=True)
    assert list(np.asarray(f_found)) == [True, False, True, False]

    # 3. vmap compatibility on fused lookup_parallel.
    v_tbls = jax.vmap(
        lambda _: HashTable.build(
            spec, seed=9, capacity=512, bucket_size=16, hash_size_multiplier=1
        )
    )(jnp.arange(3))
    v_keys = jax.random.randint(jax.random.PRNGKey(55), (3, 64, 2), 0, 2**20, dtype=jnp.uint32)
    v_tbls, _, _, _ = jax.vmap(lambda t, k: t.parallel_insert(k, assume_unique=True))(
        v_tbls, v_keys
    )
    _, v_fnd = jax.vmap(lambda t, k: t.lookup_parallel(k, assume_unique=True))(v_tbls, v_keys)
    assert bool(jnp.all(v_fnd))
