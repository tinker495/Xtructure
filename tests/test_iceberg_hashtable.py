"""Portable pure-XLA contract tests for IcebergHashTable (HT-2 + HT-3 + HT-4)."""

from __future__ import annotations

import jax
import jax.export as jexport
import jax.numpy as jnp
import numpy as np
import pytest

from xtructure import HashIdx, IcebergHashTable
from xtructure.hashtable.iceberg import mulhi_u32_xla


def test_mulhi_u32_xla_matches_64bit_reference():
    # Author: tinker495. Verify x64-safe pure-uint32 mulhi_u32_xla reproduces exact
    # (a * b) >> 32 unsigned high-32-bit products across boundary and non-power-of-2 divisors.
    rng = np.random.default_rng(7)
    a_np = np.concatenate(
        [
            np.array([0, 1, 2, 0xFFFF, 0x10000, 0x7FFFFFFF, 0x80000000, 0xFFFFFFFF], np.uint32),
            rng.integers(0, 2**32, size=512, dtype=np.uint32),
        ]
    )
    for b in (1, 3, 17, 1000, 53_125, 0x7FFFFFFF, 0xFFFFFFFF):
        got = np.asarray(jax.jit(lambda x, d=b: mulhi_u32_xla(x, d))(jnp.asarray(a_np)))
        expected = ((a_np.astype(np.uint64) * np.uint64(b)) >> np.uint64(32)).astype(np.uint32)
        assert np.array_equal(got, expected)


def test_iceberg_build_validation_and_strict_non_power_of_two_capacity():
    # Author: tinker495. Verify IcebergHashTable enforces non-power-of-2 exact Dense Arena
    # geometry (capacity + 1,) and rejects invalid capacity/index_factor at the boundary.
    spec = jax.ShapeDtypeStruct((4,), jnp.uint32)
    with pytest.raises(ValueError, match="capacity"):
        IcebergHashTable.build(spec, seed=1, capacity=0)
    with pytest.raises(ValueError, match="index_factor"):
        IcebergHashTable.build(spec, seed=1, capacity=64, index_factor=0.9)

    table = IcebergHashTable.build(spec, seed=42, capacity=1_000)
    assert table.capacity == 1_000
    assert table.shape == (1_001,)
    assert table.bucket_size == 16
    assert int(table.size) == 0


def test_iceberg_saturation_l2_spill_and_zero_ghost_keys():
    # Author: tinker495. Verify Dense Arena strict capacity enforcement, L1 -> L2 P2C -> L2
    # linear spill placement up to 100% saturation, and zero ghost keys on overflow batches.
    spec = jax.ShapeDtypeStruct((4,), jnp.uint32)
    cap = 1_000
    table = IcebergHashTable.build(spec, seed=17, capacity=cap, index_factor=1.25)

    # Generate 1,500 distinct keys and insert in chunks past 100% arena saturation.
    all_keys = jnp.stack(
        [
            jnp.arange(1_500, dtype=jnp.uint32),
            jnp.arange(1_500, dtype=jnp.uint32) * jnp.uint32(2654435761),
            jnp.arange(1_500, dtype=jnp.uint32) ^ jnp.uint32(0x5A5A5A5A),
            jnp.full((1_500,), jnp.uint32(99), dtype=jnp.uint32),
        ],
        axis=1,
    )
    accepted_flags = []
    for start in range(0, 1_500, 300):
        chunk = all_keys[start : start + 300]
        table, inserted, present, idx = table.parallel_insert(chunk, assume_unique=True)
        accepted_flags.append(np.asarray(inserted))
        assert np.array_equal(np.asarray(inserted), np.asarray(present))
        # Every accepted row has a valid dense arena index < cap and stores its exact key.
        ins_np = np.asarray(inserted)
        if np.any(ins_np):
            idx_np = np.asarray(idx.index)[ins_np]
            assert int(idx_np.max()) < cap
            assert np.array_equal(np.asarray(table.table)[idx_np], np.asarray(chunk)[ins_np])

    accepted_all = np.concatenate(accepted_flags)
    assert int(table.size) == int(accepted_all.sum())
    assert int(table.size) == cap

    # Overflow must leave zero ghost keys: lookup_parallel must match accepted_all exactly.
    q_idx, q_found = table.lookup_parallel(all_keys, assume_unique=True)
    assert np.array_equal(np.asarray(q_found), accepted_all)
    hit_idx = np.asarray(q_idx.index)[accepted_all]
    assert np.array_equal(np.asarray(table.table)[hit_idx], np.asarray(all_keys)[accepted_all])
    # Verify L2 OTA was actually exercised at 100% arena saturation.
    assert bool(jnp.any(table.l1_ota != 0))


def test_iceberg_assume_unique_false_duplicates_masks_and_empty_batches():
    # Author: tinker495. Verify assume_unique=False intra-batch deduplication, existing hits,
    # masked-out rows, scalar filled flags, and zero-length batch handling match HashTable semantics.
    spec = jax.ShapeDtypeStruct((6,), jnp.uint32)
    table = IcebergHashTable.build(spec, seed=29, capacity=512)
    base = jax.random.randint(jax.random.PRNGKey(1), (128, 6), 0, 2**30, dtype=jnp.uint32)
    table, ins0, _, _ = table.parallel_insert(base, assume_unique=True)
    assert bool(jnp.all(ins0))

    # Build a batch with existing keys, repeated new keys, and masked-out rows.
    new_keys = jax.random.randint(jax.random.PRNGKey(2), (64, 6), 0, 2**30, dtype=jnp.uint32)
    mixed = jnp.concatenate([base[:32], new_keys, new_keys[:32]], axis=0)
    mask = jnp.ones((128,), dtype=jnp.bool_).at[32:40].set(False)

    table, inserted, present, idx = table.parallel_insert(mixed, filled=mask, assume_unique=False)
    # Rows 32..39 were masked out, so their duplicates at rows 96..103 become the representatives!
    assert int(jnp.sum(inserted)) == 64
    assert int(table.size) == 128 + 64
    assert not bool(jnp.any(inserted[32:40]))
    assert bool(jnp.all(inserted[96:104]))
    # Duplicate active rows share the same arena index as their representative.
    assert np.array_equal(np.asarray(idx.index[40:64]), np.asarray(idx.index[104:128]))
    assert bool(jnp.all(present[:32]))

    # lookup_parallel with assume_unique=False, scalar masks, and empty batches.
    l_idx, l_fnd = table.lookup_parallel(mixed, filled=mask, assume_unique=False)
    assert np.array_equal(np.asarray(l_fnd), np.asarray(mask))
    assert np.array_equal(np.asarray(l_idx.index[mask]), np.asarray(idx.index[mask]))
    assert not bool(jnp.any(l_fnd[~mask]))

    _, f_false = table.lookup_parallel(base, filled=False)
    assert not bool(jnp.any(f_false))
    _, f_scalar_false = table.lookup_parallel(base, filled=jnp.bool_(False))
    assert not bool(jnp.any(f_scalar_false))
    table_nc, ins_nc, pres_nc, _ = table.parallel_insert(new_keys, filled=jnp.bool_(False))
    assert int(table_nc.size) == int(table.size)
    assert not bool(jnp.any(ins_nc)) and not bool(jnp.any(pres_nc))

    empty_k = jnp.zeros((0, 6), dtype=jnp.uint32)
    _, e_fnd = table.lookup_parallel(empty_k)
    assert e_fnd.shape == (0,)
    _, e_ins, e_pres, _ = table.parallel_insert(empty_k)
    assert e_ins.shape == (0,) and e_pres.shape == (0,)


def test_iceberg_resolve_parallel_reordered_insert_and_read_slots():
    # Author: tinker495. Verify JAxtar's resolve_parallel -> reorder/filter -> parallel_insert_resolved
    # two-phase workflow, single-item lookup/insert, __getitem__, and chunked read_slots.
    spec = jax.ShapeDtypeStruct((4,), jnp.uint32)
    table = IcebergHashTable.build(spec, seed=31, capacity=256)

    # Single-item start-state insert & lookup (loop-free scalar path).
    start_k = jnp.array([11, 22, 33, 44], dtype=jnp.uint32)
    table, ins1, idx1 = table.insert(start_k)
    assert bool(ins1) and int(idx1.index) == 0
    table, ins_dup, idx_dup = table.insert(start_k)
    assert not bool(ins_dup) and int(idx_dup.index) == 0
    lk_idx, lk_fnd = table.lookup(start_k)
    assert bool(lk_fnd) and int(lk_idx.index) == 0
    assert np.array_equal(np.asarray(table[idx1]), np.asarray(start_k))

    # resolve_parallel -> permute rows -> parallel_insert_resolved.
    batch = jax.random.randint(jax.random.PRNGKey(3), (32, 4), 0, 2**30, dtype=jnp.uint32)
    batch = batch.at[0].set(start_k)
    filled = jnp.ones((32,), dtype=jnp.bool_).at[31].set(False)
    r_idx, r_fnd, resolved = table.resolve_parallel(batch, filled)
    assert bool(r_fnd[0]) and int(r_idx.index[0]) == 0
    assert not bool(jnp.any(r_fnd[1:]))

    perm = jnp.arange(31, -1, -1)
    p_batch = batch[perm]
    p_filled = filled[perm]
    p_resolved = jax.tree.map(lambda x: x[perm], resolved)
    table, p_ins, p_pres, p_idx = table.parallel_insert_resolved(p_batch, p_resolved, p_filled)
    assert int(jnp.sum(p_ins)) == 30
    assert int(jnp.sum(p_pres)) == 31
    assert int(table.size) == 31
    # Verify immutable HashIdx for start_k (now at index 31 after reversal).
    assert int(p_idx.index[31]) == 0

    # read_slots: empty, single, >8 chunked, and out-of-bounds guard.
    assert table.read_slots([]) == ()
    single = table.read_slots([0])
    assert len(single) == 1 and np.array_equal(np.asarray(single[0]), np.asarray(start_k))
    many = table.read_slots(list(range(12)))
    assert len(many) == 12
    assert np.array_equal(np.asarray(many[0]), np.asarray(start_k))
    with pytest.raises(IndexError):
        table.read_slots([table.shape[0]])


def test_iceberg_single_item_floats_pytree_and_vmap():
    # Author: tinker495. Verify IEEE float canonicalization (-0.0 == +0.0, NaN != NaN),
    # multi-leaf dict PyTree keys, and jax.vmap over batched IcebergHashTables.
    f_spec = {
        "f": jax.ShapeDtypeStruct((2,), jnp.float32),
        "i": jax.ShapeDtypeStruct((), jnp.int32),
    }
    tbl = IcebergHashTable.build(f_spec, seed=5, capacity=128)
    ins_keys = {
        "f": jnp.array([[-0.0, 1.5], [2.0, jnp.nan], [3.5, -4.0]], dtype=jnp.float32),
        "i": jnp.array([1, 2, 3], dtype=jnp.int32),
    }
    tbl, ins, _, _ = tbl.parallel_insert(ins_keys, assume_unique=True)
    assert bool(jnp.all(ins))

    q_keys = {
        "f": jnp.array([[+0.0, 1.5], [2.0, jnp.nan], [3.5, -4.0], [9.0, 9.0]], dtype=jnp.float32),
        "i": jnp.array([1, 2, 3, 4], dtype=jnp.int32),
    }
    _, found = tbl.lookup_parallel(q_keys, assume_unique=True)
    assert list(np.asarray(found)) == [True, False, True, False]

    # jax.vmap over 3 independent tables.
    v_spec = jax.ShapeDtypeStruct((2,), jnp.uint32)
    v_tbls = jax.vmap(lambda _: IcebergHashTable.build(v_spec, seed=11, capacity=256))(
        jnp.arange(3)
    )
    v_keys = jax.random.randint(jax.random.PRNGKey(9), (3, 48, 2), 0, 2**20, dtype=jnp.uint32)
    v_tbls, v_ins, _, v_idx = jax.vmap(lambda t, k: t.parallel_insert(k, assume_unique=True))(
        v_tbls, v_keys
    )
    assert bool(jnp.all(v_ins))
    v_lidx, v_lfnd = jax.vmap(lambda t, k: t.lookup_parallel(k, assume_unique=True))(v_tbls, v_keys)
    assert bool(jnp.all(v_lfnd))
    assert np.array_equal(np.asarray(v_lidx.index), np.asarray(v_idx.index))


def test_iceberg_pure_xla_zero_sort_insert_and_tpu_export():
    # Author: tinker495. Verify pure-XLA parallel_insert(assume_unique=True) emits zero
    # StableHLO sort ops (HashFight scatter-min placement) and exports cleanly for TPU targets.
    spec = jax.ShapeDtypeStruct((6,), jnp.uint32)
    table = IcebergHashTable.build(spec, seed=42, capacity=4_096)
    keys = jax.ShapeDtypeStruct((256, 6), jnp.uint32)

    fn = jax.jit(lambda t, k: t.parallel_insert(k, assume_unique=True))
    ir_text = fn.lower(table, keys).as_text("stablehlo")
    assert "stablehlo.sort" not in ir_text

    # Offline TPU lowering gate: confirms zero platform-specific barriers on TPU v5e/v6e.
    exported_tpu = jexport.export(fn, platforms=("tpu",))(table, keys)
    assert "stablehlo.sort" not in exported_tpu.mlir_module()
    assert isinstance(HashIdx(index=jnp.uint32(0)), HashIdx)
