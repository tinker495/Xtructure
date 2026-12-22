import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tests.testdata import HashValueAB, OddBytesValue47
from xtructure import FieldDescriptor, HashIdx, HashTable, HashTableProbe, Xtructurable
from xtructure import numpy as xnp
from xtructure.core import hash as hash_adapter
from xtructure.hashtable.hash_utils import (
    _compute_unique_mask_from_uint32eds,
    get_new_idx_byterized_batched,
)


def test_dedupe_reused_hash_collision_falls_back_to_exact_rows():
    rows = jnp.array([[1, 2], [1, 2], [3, 4], [5, 6]], dtype=jnp.uint32)
    filled = jnp.ones((4,), dtype=jnp.bool_)
    unique_key = jnp.array([2.0, 1.0, 0.0, 0.0], dtype=jnp.float32)
    colliding_hash = jnp.zeros((4,), dtype=jnp.uint32)

    unique, representatives = _compute_unique_mask_from_uint32eds(
        rows,
        filled,
        unique_key,
        row_hash=colliding_hash,
    )

    assert jnp.array_equal(unique, jnp.array([False, True, True, True]))
    assert jnp.array_equal(representatives, jnp.array([1, 1, 2, 3]))


def test_hash_table_lookup():
    count = 1000
    sample = HashValueAB.random((count,))
    table: HashTable = HashTable.build(HashValueAB, 1, int(1e4))

    idx, found = table.lookup_parallel(sample)

    assert idx.shape == (count,)
    assert found.shape == (count,)
    assert not jnp.any(found)  # Initially all should be not found


def test_hash_table_insert():
    count = 1000
    batch = 4000
    table: HashTable = HashTable.build(HashValueAB, 1, int(1e4))

    sample = HashValueAB.random((count,))

    # Check initial state
    _, old_found = table.lookup_parallel(sample)
    assert not jnp.any(old_found)

    # Insert states
    batched_sample = sample.padding_as_batch((batch,))
    filled = jnp.zeros((batch,), dtype=jnp.bool_).at[:count].set(True)
    table, inserted, _, _ = table.parallel_insert(batched_sample, filled)

    # Verify insertion
    _, found = table.lookup_parallel(sample)
    assert jnp.all(found)  # All states should be found after insertion
    assert jnp.mean(inserted) > 0  # Some states should have been inserted


def test_same_state_insert_at_batch():
    batch = 5000
    table: HashTable = HashTable.build(HashValueAB, 1, int(1e5))

    num = 10
    counts = 0
    all_samples = []
    for i in range(num):
        key = jax.random.PRNGKey(i)
        samples = HashValueAB.random((batch,))
        cloned_sample_num = jax.random.randint(key, (), 1, batch // 2)
        cloned_sample_idx = jax.random.randint(key, (cloned_sample_num,), 0, batch)
        cloned_sample_idx = jnp.sort(cloned_sample_idx)
        new_clone_idx = jax.random.randint(key, (cloned_sample_num,), 0, batch)

        # Create deliberate duplicates within the batch
        samples = samples.at[new_clone_idx].set(samples[cloned_sample_idx])
        bytesed = jax.vmap(lambda x: x.bytes)(samples)
        unique_count = jnp.unique(bytesed, axis=0).shape[0]
        # after this, some states are duplicated
        all_samples.append(samples)

        table, updatable, unique, idxs = table.parallel_insert(samples)
        counts += jnp.sum(updatable)

        # Verify uniqueness tracking
        bytesed = jax.vmap(lambda x: x.bytes)(idxs)
        unique_idxs = jnp.unique(bytesed, axis=0)
        assert unique_idxs.shape[0] == unique_count, (
            f"unique_idxs.shape: {unique_idxs.shape}, unique_count: {unique_count}"
        )
        assert unique_idxs.shape[0] == jnp.sum(unique), "Unique index mismatch"
        assert jnp.all(jnp.unique(unique_idxs, axis=0) == unique_idxs), (
            "Duplicate indices in unique set"
        )

        # Verify inserted states exist in table
        _, found = table.lookup_parallel(samples)
        assert jnp.all(found), (
            "Inserted states not found in table\n",
            f"unique_count: {unique_count}\n",
            f"unique_idxs.shape: {unique_idxs.shape}, unique: {jnp.sum(unique)}\n",
            f"found: {jnp.sum(found)}\n",
            f"not_found_idxs: {jnp.where(~found)[0]}\n",
            f"cloned_sample_idx: {cloned_sample_idx}\n",
        )

    # Final validation
    assert table.size == counts, f"Size mismatch: {table.size} vs {counts}"

    # Verify cross-batch duplicates
    for samples in all_samples:
        idx, found = table.lookup_parallel(samples)
        assert jnp.all(found), "Cross-batch state missing"
        contents = table[idx]
        assert jnp.all(jax.vmap(lambda x, y: x == y)(contents, samples)), (
            "Inserted states not found in table"
        )


@pytest.mark.slow
def test_large_hash_table():
    # Author: tinker495. 10M-key insert/lookup stress test uses portable JAX ops
    # (no GPU-only kernel), so mark it `slow` only: excluded from fast PR CPU CI
    # (`not slow`) while still executed automatically by slow-tests.yml
    # (`slow and not gpu`).
    count = int(1e7)
    batch = int(1e4)
    table: HashTable = HashTable.build(HashValueAB, 1, count)

    sample = HashValueAB.random((count,))
    hash, bytes = jax.vmap(lambda x: x.hash_with_uint32ed(0))(sample)
    unique_bytes = jnp.unique(bytes, axis=0, return_index=True)[1]
    unique_bytes_len = unique_bytes.shape[0]
    unique_hash = jnp.unique(hash, axis=0, return_index=True)[1]
    unique_hash_len = unique_hash.shape[0]
    print(f"unique_bytes_len: {unique_bytes_len}, unique_hash_len: {unique_hash_len}")

    # Insert in batches
    inserted_count = 0
    for i in range(0, count, batch):
        batch_sample = sample[i : i + batch]
        table, inserted, _, _ = table.parallel_insert(
            batch_sample, jnp.ones(len(batch_sample), dtype=jnp.bool_)
        )
        inserted_count += jnp.sum(inserted)

    assert inserted_count == unique_bytes_len, (
        f"inserted_count: {inserted_count}, unique_bytes_len: {unique_bytes_len}, unique_hash_len: {unique_hash_len}"
    )

    # Verify all states can be found
    _, found = table.lookup_parallel(sample)
    assert jnp.mean(found) == 1.0  # All states should be found


def test_default_value_insertion():
    """Test that default values can be inserted and found correctly."""
    table: HashTable = HashTable.build(HashValueAB, 1, int(1e4))

    # Create a default value instance
    default_value = HashValueAB.default()

    # Insert the default value
    table, inserted, idx = table.insert(default_value)

    # Assert that the insertion was successful
    assert inserted, "Default value should be inserted successfully"

    # Look up the inserted default value
    lookup_idx, found = table.lookup(default_value)

    # Assert that the lookup is successful
    assert found, "Default value should be found after insertion"

    # Verify the retrieved value matches the inserted value
    retrieved_value = table[lookup_idx]
    assert retrieved_value == default_value, (
        "Retrieved value should match the inserted default value"
    )

    # Test with parallel operations as well - use a fresh table
    fresh_table: HashTable = HashTable.build(HashValueAB, 1, int(1e4))
    default_batch = HashValueAB.default((5,))  # Create a batch of default values

    # Insert batch of default values
    fresh_table, updatable, unique_filled, batch_idx = fresh_table.parallel_insert(default_batch)

    # At least one should be updatable (the first unique default value)
    assert jnp.any(updatable), "At least one default value should be updatable in batch"

    # Look up the batch
    batch_lookup_idx, batch_found = fresh_table.lookup_parallel(default_batch)

    # All should be found
    assert jnp.all(batch_found), "All default values should be found after batch insertion"


def test_uint32ed_padding_for_non_multiple_of_four_bytes():
    payload = jnp.asarray(jnp.arange(47, dtype=jnp.uint8).block_until_ready())
    sample = OddBytesValue47(payload=payload)

    uint32ed = sample.uint32ed

    expected_words = (47 + 3) // 4
    assert uint32ed.shape == (expected_words,)
    assert uint32ed.dtype == jnp.uint32


def test_hash_byte_encoding_rejects_unknown_dtype_kind():
    with pytest.raises(TypeError, match="DType Kind"):
        hash_adapter.tree_to_uint32(jnp.asarray([1 + 2j], dtype=jnp.complex64))


def test_hash_decorator_attaches_module_level_functions():
    sample = OddBytesValue47(payload=jnp.asarray(jnp.arange(47, dtype=jnp.uint8)))

    assert OddBytesValue47.bytes.fget is hash_adapter.tree_to_bytes
    assert OddBytesValue47.uint32ed.fget is hash_adapter._uint32ed
    assert OddBytesValue47.hash is hash_adapter._h
    assert OddBytesValue47.hash_with_uint32ed is hash_adapter._h_with_uint32ed

    assert jnp.array_equal(sample.bytes, hash_adapter.tree_to_bytes(sample))
    assert jnp.array_equal(sample.uint32ed, hash_adapter.tree_to_uint32(sample))
    assert sample.hash(0) == hash_adapter._h(sample, 0)


@pytest.mark.parametrize("restore", [False, True])
def test_eager_bytes_accepts_python_value_validator(restore):
    # Author: tinker495. Eager encoding must validate concrete values before JIT,
    # including data restored without a cache by a raw PyTree operation.
    def nonnegative(value):
        if jnp.any(value < 0):
            raise ValueError("negative value")

    class Values(Xtructurable, bitpack="off"):
        value: FieldDescriptor.tensor(dtype=jnp.uint8, shape=(2,), validator=nonnegative)

    sample = Values(value=jnp.array([1, 2], dtype=jnp.uint8))
    if restore:
        sample = jax.tree_util.tree_map(lambda value: value, sample)
    assert jnp.array_equal(sample.bytes, jnp.array([1, 2], dtype=jnp.uint8))


@pytest.mark.parametrize(
    "wrap",
    [
        pytest.param(lambda value: value, id="direct"),
        pytest.param(lambda value: [value], id="list"),
        pytest.param(lambda value: (value,), id="tuple"),
        pytest.param(lambda value: {"items": [value]}, id="dict"),
    ],
)
def test_tree_to_bytes_rejects_invalid_structured_nodes(wrap):
    # Author: tinker495. Containers must not bypass the data contract when raw
    # PyTree reconstruction changes a declared uint8 field to uint16.
    sample = OddBytesValue47(payload=jnp.arange(47, dtype=jnp.uint8))
    invalid = jax.tree_util.tree_map(lambda value: value.astype(jnp.uint16), sample)
    with pytest.raises(TypeError, match="expected dtype"):
        hash_adapter.tree_to_bytes(wrap(invalid))


def test_uint32ed_is_instance_layout_aware():
    expected_words = (47 + 3) // 4  # 12

    single = OddBytesValue47(payload=jnp.arange(47, dtype=jnp.uint8))
    assert single.uint32ed.shape == (expected_words,)

    batched = OddBytesValue47.default((3,))
    assert batched.uint32ed.shape == (3, expected_words)

    vmap_result = jax.vmap(lambda x: x.uint32ed)(batched)
    assert jnp.array_equal(batched.uint32ed, vmap_result)


def test_hash_is_instance_layout_aware():
    single = OddBytesValue47(payload=jnp.arange(47, dtype=jnp.uint8))
    batched = OddBytesValue47.default((3,))

    assert jnp.ndim(single.hash(0)) == 0

    assert batched.hash(0).shape == (3,)

    vmap_result = jax.vmap(lambda x: x.hash(0))(batched)
    assert jnp.array_equal(batched.hash(0), vmap_result)


def test_uint32ed_unstructured_raises():
    # Author: tinker495. Raw PyTree reconstruction can produce mismatched field
    # batch shapes (UNSTRUCTURED); hashing surfaces must fail loudly with ValueError.
    sample = HashValueAB.default((2,))
    leaves, treedef = jax.tree_util.tree_flatten(sample)
    unstructured = jax.tree_util.tree_unflatten(
        treedef,
        [leaves[0], jnp.zeros((3, 1, 2), dtype=jnp.uint32)],
    )
    with pytest.raises(ValueError, match="field batch shapes disagree"):
        _ = unstructured.uint32ed
    with pytest.raises(ValueError, match="field batch shapes disagree"):
        _ = unstructured.hash()
    with pytest.raises(ValueError, match="field batch shapes disagree"):
        _ = unstructured.hash_with_uint32ed()


def _assert_tables_bit_identical(a: HashTable, b: HashTable) -> None:
    assert int(a.size) == int(b.size)
    assert bool(jnp.all(a.fingerprints == b.fingerprints))
    assert bool(jnp.all(a.bucket_fill_levels == b.bucket_fill_levels))
    assert bool(jnp.all(jax.vmap(lambda x, y: x == y)(a.table, b.table)))


def test_parallel_insert_assume_unique_is_bit_identical():
    batch = 4096
    samples = HashValueAB.random((batch,), key=jax.random.PRNGKey(123))
    samples = samples.at[batch // 2 :].set(samples[: batch // 2])
    filled = jnp.ones((batch,), dtype=jnp.bool_)
    unique_key = jax.random.uniform(jax.random.PRNGKey(124), (batch,))

    regular: HashTable = HashTable.build(HashValueAB, 13, int(1e5))
    fast: HashTable = HashTable.build(HashValueAB, 13, int(1e5))
    probe = get_new_idx_byterized_batched(samples, regular._capacity, regular.seed)
    unique, _ = _compute_unique_mask_from_uint32eds(
        probe.uint32ed,
        filled,
        unique_key,
        row_hash=probe.fingerprint,
    )

    regular, inserted_regular, unique_regular, idx_regular = regular.parallel_insert(
        samples, unique, unique_key, probe
    )
    fast, inserted_fast, unique_fast, idx_fast = fast.parallel_insert(
        samples,
        unique,
        unique_key,
        probe,
        assume_unique=True,
    )

    assert bool(jnp.all(inserted_regular == inserted_fast))
    assert bool(jnp.all(unique_regular == unique_fast))
    assert bool(jnp.all(idx_regular.index == idx_fast.index))
    _assert_tables_bit_identical(regular, fast)


def test_lookup_parallel_deduplicates_and_restores_duplicates():
    # Author: tinker495. Parallel lookup must deduplicate active duplicates
    # internally while restoring accurate (HashIdx, found) answers to every
    # active row and returning zeroed results for inactive or empty batches.
    distinct = HashValueAB.default((3,))
    distinct = distinct.replace(
        a=jnp.array([10, 20, 30], dtype=jnp.uint8),
        b=jnp.array([[[1, 2]], [[3, 4]], [[5, 6]]], dtype=jnp.uint32),
    )

    table: HashTable = HashTable.build(HashValueAB, 7, 128)
    table, inserted, _, inserted_idxs = table.parallel_insert(distinct[:2])
    assert bool(jnp.all(inserted))

    # Layout:
    # 0: s0 (inactive)
    # 1..3: s0 (active duplicates, present in table)
    # 4..5: s2 (active duplicates, missing from table)
    # 6: s1 (active singleton, present in table)
    # 7: s1 (inactive)
    order = jnp.array([0, 0, 0, 0, 2, 2, 1, 1], dtype=jnp.int32)
    batch = distinct[order]
    filled = jnp.array([False, True, True, True, True, True, True, False])

    idx, found = table.lookup_parallel(batch, filled)
    assert jnp.array_equal(
        found,
        jnp.array([False, True, True, True, False, False, True, False]),
    )
    assert int(idx.index[1]) == int(inserted_idxs.index[0])
    assert int(idx.index[2]) == int(inserted_idxs.index[0])
    assert int(idx.index[3]) == int(inserted_idxs.index[0])
    assert int(idx.index[4]) == int(idx.index[5])
    assert int(idx.index[6]) == int(inserted_idxs.index[1])
    assert int(idx.index[0]) == 0
    assert int(idx.index[7]) == 0

    for disabled in (False, jnp.bool_(False), jnp.zeros_like(filled)):
        empty_idx, empty_found = table.lookup_parallel(batch, disabled)
        assert jnp.array_equal(empty_idx.index, jnp.zeros((8,), dtype=empty_idx.index.dtype))
        assert not bool(jnp.any(empty_found))

    empty_batch = HashValueAB.default((0,))
    empty_idx, empty_found, empty_probe = table.lookup_parallel_with_probe(empty_batch)
    assert empty_idx.shape == (0,)
    assert empty_found.shape == (0,)
    assert empty_probe.index.shape == (0,)


def test_lookup_parallel_probe_reuse_and_assume_unique_are_bit_identical():
    # Author: tinker495. Search loops thread HashTableProbe from
    # lookup_parallel_with_probe into subsequent lookups and parallel_insert, and
    # set assume_unique=True after upstream xnp.unique_mask deduplication; all
    # paths must stay bit-identical while rejecting mismatched probes at trace time.
    batch = 512
    samples = HashValueAB.random((batch,), key=jax.random.PRNGKey(321))
    samples = samples.at[batch // 2 :].set(samples[: batch // 2])
    filled = jax.random.bernoulli(jax.random.PRNGKey(322), p=0.8, shape=(batch,))

    seed_table: HashTable = HashTable.build(HashValueAB, 17, int(1e4))
    seed_table, _, _, _ = seed_table.parallel_insert(samples[: batch // 4])

    idx_plain, found_plain = seed_table.lookup_parallel(samples, filled)
    idx_probe, found_probe, probe = seed_table.lookup_parallel_with_probe(samples, filled)
    assert isinstance(probe, HashTableProbe)
    assert jnp.array_equal(idx_plain.index, idx_probe.index)
    assert jnp.array_equal(found_plain, found_probe)

    idx_reused, found_reused = seed_table.lookup_parallel(samples, filled, probe=probe)
    assert jnp.array_equal(idx_plain.index, idx_reused.index)
    assert jnp.array_equal(found_plain, found_reused)

    unique, _ = _compute_unique_mask_from_uint32eds(
        probe.uint32ed,
        filled,
        None,
        row_hash=probe.fingerprint,
    )
    idx_dedup_regular, found_dedup_regular = seed_table.lookup_parallel(
        samples,
        unique,
        probe=probe,
    )
    idx_dedup_fast, found_dedup_fast, probe_fast = seed_table.lookup_parallel_with_probe(
        samples,
        unique,
        probe=probe,
        assume_unique=True,
    )
    assert jnp.array_equal(idx_dedup_regular.index, idx_dedup_fast.index)
    assert jnp.array_equal(found_dedup_regular, found_dedup_fast)
    assert jnp.array_equal(probe.uint32ed, probe_fast.uint32ed)

    table_a, ins_a, uniq_a, out_idx_a = seed_table.parallel_insert(samples, filled)
    table_b, ins_b, uniq_b, out_idx_b = seed_table.parallel_insert(
        samples,
        filled,
        probe=probe,
    )
    assert jnp.array_equal(ins_a, ins_b)
    assert jnp.array_equal(uniq_a, uniq_b)
    assert jnp.array_equal(out_idx_a.index, out_idx_b.index)
    _assert_tables_bit_identical(table_a, table_b)

    wrong_probe = probe._replace(index=probe.index[:10])
    with pytest.raises(ValueError, match="HashTableProbe.index shape"):
        seed_table.lookup_parallel(samples, False, probe=wrong_probe)


def test_hash_table_bucket_fill_levels_uint32_and_bucket_size_bounds():
    # Author: tinker495. Enforce 32-bit SIZE_DTYPE bucket_fill_levels across backends
    # and reject bucket_size outside [1, 255] so uint8 BucketIdx.slot_index never wraps.
    table: HashTable = HashTable.build(HashValueAB, 1, 128, bucket_size=8)
    assert table.bucket_fill_levels.dtype == jnp.uint32

    for bad_bucket_size in (0, 256):
        with pytest.raises(ValueError, match="bucket_size must be in \\[1, 255\\]"):
            HashTable.build(HashValueAB, 1, 128, bucket_size=bad_bucket_size)


def test_lookup_parallel_forced_fingerprint_multi_collision_slot_stepping():
    # Author: tinker495. Verify in-bucket slot-stepping finds true keys behind multiple
    # colliding 32-bit fingerprints, preserves resolve_parallel miss slots, and does
    # not charge probes on in-bucket retries when max_probes == bucket_size.
    distinct = HashValueAB.default((5,))
    distinct = distinct.replace(
        a=jnp.array([10, 20, 30, 40, 50], dtype=jnp.uint8),
        b=jnp.array([[[1, 2]], [[3, 4]], [[5, 6]], [[7, 8]], [[9, 10]]], dtype=jnp.uint32),
    )

    bucket_size = 4
    # Part 1: non-full bucket with 2 colliding items followed by a 3rd item and miss.
    table: HashTable = HashTable.build(
        HashValueAB, 7, 16, bucket_size=bucket_size, max_probes=bucket_size
    )
    table, _, _, _ = table.parallel_insert(distinct[:3], assume_unique=True)

    probe_3 = get_new_idx_byterized_batched(distinct[:4], table._capacity, table.seed)
    # Place distinct[0..2] into the same bucket (distinct[3]'s initial bucket)
    # with identical fingerprints so slot 0 and slot 1 are false positives for distinct[2],
    # and all 3 slots are false positives for missing distinct[3].
    target_bucket = int(probe_3.index[3])
    colliding_fp = probe_3.fingerprint[3]
    flat_base = target_bucket * bucket_size

    table = table.replace(
        table=table.table.at[flat_base : flat_base + 3].set(distinct[:3]),
        fingerprints=table.fingerprints.at[flat_base : flat_base + 3].set(colliding_fp),
        bucket_fill_levels=table.bucket_fill_levels.at[target_bucket].set(jnp.uint32(3)),
    )

    # Probe distinct[2] using distinct[3]'s colliding fingerprint and target bucket.
    # Lookup distinct[3] (missing) first: should visit slots 0..2 and return (bucket, 3).
    miss_idx, miss_found, miss_slots = table.resolve_parallel(
        distinct[3:4], jnp.array([True], dtype=jnp.bool_)
    )
    assert not bool(miss_found[0])
    assert int(miss_idx.index[0]) == flat_base + 3
    assert int(miss_slots.bucket.index[0]) == target_bucket
    assert int(miss_slots.bucket.slot_index[0]) == 3

    # Verify parallel_insert_resolved inserts distinct[3] into slot 3 of that bucket.
    inserted_tbl, ins_mask, _, ins_idx = table.parallel_insert_resolved(
        distinct[3:4], miss_slots, jnp.array([True], dtype=jnp.bool_)
    )
    assert bool(ins_mask[0])
    assert int(ins_idx.index[0]) == flat_base + 3
    assert inserted_tbl[HashIdx(index=jnp.uint32(flat_base + 3))] == distinct[3]

    # Now probe distinct[2] via custom HashTableProbe pointing to target_bucket & colliding_fp.
    probe_hit = HashTableProbe(
        index=jnp.array([target_bucket], dtype=jnp.uint32),
        step=jnp.array([1], dtype=jnp.uint32),
        uint32ed=distinct[2:3].uint32ed,
        fingerprint=jnp.array([colliding_fp], dtype=jnp.uint32),
    )
    hit_idx, hit_found = table.lookup_parallel(distinct[2:3], probe=probe_hit, assume_unique=True)
    assert bool(hit_found[0])
    assert int(hit_idx.index[0]) == flat_base + 2

    # Part 2: full bucket (4 colliding slots) with max_probes == bucket_size.
    # Slot-stepping must check all 4 slots (reaching slot 3 hit) without exhausting probes,
    # and on miss must return exhausted slot_index == bucket_size.
    full_tbl = table.replace(
        table=table.table.at[flat_base + 3].set(distinct[3]),
        fingerprints=table.fingerprints.at[flat_base + 3].set(colliding_fp),
        bucket_fill_levels=table.bucket_fill_levels.at[target_bucket].set(jnp.uint32(4)),
    )
    probe_last = probe_hit._replace(uint32ed=distinct[3:4].uint32ed)
    last_idx, last_found = full_tbl.lookup_parallel(
        distinct[3:4], probe=probe_last, assume_unique=True
    )
    assert bool(last_found[0])
    assert int(last_idx.index[0]) == flat_base + 3

    miss_full_idx, miss_full_found, miss_full_slots = full_tbl.resolve_parallel(
        distinct[4:5].replace(a=jnp.array([99], dtype=jnp.uint8)),
        jnp.array([True], dtype=jnp.bool_),
    )
    # Build an explicit probe targeting target_bucket with colliding_fp on full bucket:
    probe_miss_full = probe_hit._replace(uint32ed=distinct[4:5].uint32ed)
    miss_full_idx2, miss_full_found2 = full_tbl.lookup_parallel(
        distinct[4:5], probe=probe_miss_full, assume_unique=True
    )
    assert not bool(miss_full_found2[0])
    assert int(miss_full_idx2.index[0]) == flat_base + bucket_size
    assert miss_full_slots.bucket.slot_index.dtype == jnp.uint8
    assert miss_full_idx.shape == (1,)
    assert not bool(miss_full_found[0])


def test_hashtable_array_keys():
    # Author: tinker495. Item dimensions belong to the key. A pair of coordinates
    # must occupy one slot, and duplicate pairs must resolve to the same item.
    arr_tbl = HashTable.build(jax.ShapeDtypeStruct((2,), jnp.int32), seed=11, capacity=64)
    assert arr_tbl.shape == (136,)
    arr_batch = jnp.array([[1, 2], [3, 4], [1, 2]], dtype=jnp.int32)
    arr_tbl, ins_m, uniq_m, ins_idx = arr_tbl.parallel_insert(arr_batch)
    assert jnp.array_equal(ins_m, jnp.array([True, True, False]))
    assert jnp.array_equal(uniq_m, jnp.array([True, True, False]))
    assert int(arr_tbl.size) == 2

    lu_idx, lu_found = arr_tbl.lookup(jnp.array([3, 4], dtype=jnp.int32))
    assert bool(lu_found)
    assert jnp.array_equal(arr_tbl[lu_idx], jnp.array([3, 4], dtype=jnp.int32))
    assert jnp.array_equal(arr_tbl[ins_idx[0]], jnp.array([1, 2], dtype=jnp.int32))
    slots = arr_tbl.read_slots([int(ins_idx.index[0]), int(lu_idx.index)])
    assert jnp.array_equal(slots[0], jnp.array([1, 2], dtype=jnp.int32))
    assert jnp.array_equal(slots[1], jnp.array([3, 4], dtype=jnp.int32))


def test_read_slots_rejects_ids_outside_the_table():
    # Author: tinker495. Device gathers clip, so an invalid host slot used to read
    # an empty key. A caller that walks parent slots would then rebuild a path
    # through a state that was never stored. Single IDs and padded blocks take
    # separate read paths, and 2**32 must not wrap to slot zero.
    table = HashTable.build(jax.ShapeDtypeStruct((2,), jnp.int32), seed=11, capacity=64)
    end = table.shape[0]
    for slots in ([-1], [-1, 0], [end], [2**32]):
        with pytest.raises(IndexError, match="Slots must be in"):
            table.read_slots(slots)
    assert len(table.read_slots([0, end - 1])) == 2


def test_hashtable_mixed_pytree_probes_and_slots():
    # Author: tinker495. Both kinds of leaf must survive scalar and bulk insertion,
    # shared probes, resolved slot selection, and ordered host-side reads.
    mixed_spec = {
        "val": HashValueAB,
        "coords": jax.ShapeDtypeStruct((2,), jnp.float32),
    }
    mix_tbl = HashTable.build(mixed_spec, seed=19, capacity=64)
    assert mix_tbl.shape == (136,)
    v_batch = HashValueAB.default((3,)).replace(
        a=jnp.array([5, 6, 7], dtype=jnp.uint8),
        b=jnp.zeros((3, 1, 2), dtype=jnp.uint32),
    )
    coords = jnp.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]], dtype=jnp.float32)
    mix_batch = {"val": v_batch, "coords": coords}
    mix_tbl, mix_ins, _, mix_idxs = mix_tbl.parallel_insert(
        {
            "val": v_batch[:2],
            "coords": coords[:2],
        }
    )
    assert jnp.all(mix_ins)

    # Probe reuse across lookup_parallel_with_probe -> parallel_insert and resolve_parallel
    single_third = {
        "val": v_batch[2],
        "coords": coords[2],
    }
    mix_tbl, did_ins, _ = mix_tbl.insert(single_third)
    assert bool(did_ins)
    p_idxs, p_founds, p_probe = mix_tbl.lookup_parallel_with_probe(mix_batch)
    lp_idxs, lp_founds = mix_tbl.lookup_parallel(mix_batch)
    assert jnp.all(p_founds) and jnp.all(lp_founds)
    assert jnp.array_equal(p_idxs.index, lp_idxs.index)
    assert jnp.array_equal(p_idxs.index[:2], mix_idxs.index)
    _, ins_after, _, _ = mix_tbl.parallel_insert(mix_batch, probe=p_probe)
    assert not bool(jnp.any(ins_after))

    # Resolve a new key, then verify old slots are still addressable.
    unseen_batch = {
        "val": HashValueAB.default((1,)).replace(a=jnp.array([8], dtype=jnp.uint8)),
        "coords": jnp.array([[7.0, 8.0]], dtype=jnp.float32),
    }
    res_idx, res_found, res_slots = mix_tbl.resolve_parallel(
        unseen_batch, jnp.array([True], dtype=jnp.bool_)
    )
    assert not bool(res_found[0])
    mix_tbl, res_ins, res_pres, res_out_idx = mix_tbl.parallel_insert_resolved(
        unseen_batch, res_slots, jnp.array([True], dtype=jnp.bool_)
    )
    assert bool(res_ins[0]) and bool(res_pres[0])
    assert int(res_out_idx.index[0]) == int(res_idx.index[0])

    r_idx, r_found, r_slots = mix_tbl.resolve_parallel(mix_batch, jnp.ones((3,), dtype=jnp.bool_))
    assert jnp.all(r_found)
    assert len(r_slots.bucket.index) == 3
    got_single = mix_tbl[r_idx[0]]
    assert int(got_single["val"].a) == 5
    assert jnp.allclose(got_single["coords"], jnp.array([1.0, 2.0], dtype=jnp.float32))
    read_pair = mix_tbl.read_slots([int(r_idx.index[0]), int(r_idx.index[2])])
    assert int(read_pair[1]["val"].a) == 7


def test_hashtable_float_neg_zero_and_nan_lookup():
    # Author: tinker495. Equal signed zeros must reach the same slot through
    # both key representations. Ordinary floating-point lookup must miss NaN.
    class FloatKey(Xtructurable):
        x: FieldDescriptor.scalar(dtype=jnp.float32)

    for flt_dtype in (jnp.float32, jnp.float16, jnp.bfloat16):
        ftbl = HashTable.build(jax.ShapeDtypeStruct((), flt_dtype), seed=23, capacity=32)
        neg_zero = jnp.asarray(-0.0, dtype=flt_dtype)
        pos_zero = jnp.asarray(+0.0, dtype=flt_dtype)
        nan_val = jnp.asarray(jnp.nan, dtype=flt_dtype)
        ftbl, ins0, idx0 = ftbl.insert(neg_zero)
        assert bool(ins0)
        idx_pos, found_pos = ftbl.lookup(pos_zero)
        assert bool(found_pos)
        assert int(idx_pos.index) == int(idx0.index)
        ftbl, ins_nan, _ = ftbl.insert(nan_val)
        assert bool(ins_nan)
        _, found_nan = ftbl.lookup(nan_val)
        assert not bool(found_nan)

    xtbl = HashTable.build(FloatKey, seed=29, capacity=32)
    assert xtbl.shape == (72,)
    xtbl, _, x_idx0 = xtbl.insert(FloatKey(x=jnp.float32(-0.0)))
    x_pos, x_found = xtbl.lookup(FloatKey(x=jnp.float32(+0.0)))
    assert bool(x_found)
    assert int(x_pos.index) == int(x_idx0.index)
    assert jnp.array_equal(hash_adapter.leaf_to_uint32(-0.0), hash_adapter.leaf_to_uint32(+0.0))


def test_hashtable_rejects_mismatched_keys():
    # Author: tinker495. Reinterpreting an item axis as a batch or silently casting
    # the query would allow different hash inputs for lookup and insertion.
    arr_tbl = HashTable.build(jax.ShapeDtypeStruct((2,), jnp.int32), seed=11, capacity=64)
    with pytest.raises(ValueError, match="non-empty"):
        HashTable.build({}, seed=1, capacity=16)
    with pytest.raises(TypeError, match="dtype"):
        arr_tbl.lookup(jnp.array([1, 2], dtype=jnp.float32))
    with pytest.raises(ValueError, match="item shape"):
        arr_tbl.parallel_insert(jnp.zeros((2, 3), dtype=jnp.int32))

    with pytest.raises(ValueError, match="1D batch"):
        arr_tbl.parallel_insert(jnp.zeros((2, 3, 2), dtype=jnp.int32))
    table = HashTable.build((HashValueAB, jax.ShapeDtypeStruct((), jnp.int32)), 1, 16)
    with pytest.raises(TypeError, match="structure"):
        table.lookup({"item": HashValueAB.default(), "id": jnp.int32(0)})
    with pytest.raises(ValueError, match="batch shapes"):
        table.lookup_parallel((HashValueAB.default((2,)), jnp.arange(3, dtype=jnp.int32)))


def test_hashtable_shape_is_independent_of_tuple_item_and_live_size():
    # Author: tinker495. Downstream slot-aligned arrays include the padding bucket.
    # They must retain their shape after an insert, an empty batch, and a duplicate.
    table = HashTable.build(
        (HashValueAB, jax.ShapeDtypeStruct((2,), jnp.int32)), 5, 13, bucket_size=3
    )
    assert table.shape == (27,) and int(table.size) == 0
    key = (HashValueAB.default(), jnp.array([2, 3], dtype=jnp.int32))
    table, inserted, idx = table.insert(key)
    assert bool(inserted)
    table, duplicate, other = table.insert(key)
    assert not bool(duplicate) and int(idx.index) == int(other.index)
    empty = (HashValueAB.default((0,)), jnp.zeros((0, 2), dtype=jnp.int32))
    table, ins, present, empty_idx = table.parallel_insert(empty)
    assert ins.shape == present.shape == empty_idx.shape == (0,)
    assert table.shape == (27,) and int(table.size) == 1
    assert jnp.array_equal(table[idx][1], key[1])


@pytest.mark.parametrize(
    ("dtype", "uint"),
    [
        (jnp.float16, jnp.uint16),
        (jnp.bfloat16, jnp.uint16),
        (jnp.float32, jnp.uint32),
        (jnp.float64, jnp.uint64),
    ],
)
def test_float_hash_encoding_preserves_subnormal_bits(dtype, uint):
    # Author: tinker495. Construct the smallest signed subnormals as integer bits
    # so a device that flushes floating-point comparisons cannot mask a regression.
    with jax.enable_x64():

        class FloatKey(Xtructurable):
            x: FieldDescriptor.scalar(dtype=dtype)

        sign = 1 << (jnp.iinfo(uint).bits - 1)
        keys = FloatKey(x=jnp.array([0, sign, 1, sign | 1], dtype=uint).view(dtype))
        canonical = jnp.array([0, 0, 1, sign | 1], dtype=uint)
        assert jnp.array_equal(keys.bytes, canonical.view(jnp.uint8))
        expected = (
            canonical.view(jnp.uint32).reshape(4, 2)
            if uint == jnp.uint64
            else canonical.astype(jnp.uint32)[:, None]
        )
        assert jnp.array_equal(keys.uint32ed, expected)
        assert jnp.array_equal(jax.vmap(lambda item: item.uint32ed)(keys), expected)
        assert xnp.unique_mask(keys, exact=True).tolist() == [True, False, True, True]
        assert xnp.unique_mask(keys, key_fn=lambda row: row.x).tolist() == [True, False, True, True]
        table = HashTable.build(FloatKey, 7, capacity=16)
        _, _, probe = table.lookup_parallel_with_probe(keys)
        assert jnp.array_equal(probe.uint32ed, expected)
        table, inserted, _, _ = table.parallel_insert(keys, probe=probe)
        assert inserted.tolist() == [True, False, True, True]
        assert int(table.size) == 3


def test_hashtable_nan_deduplication_uses_payload_bits_within_one_batch():
    # Author: tinker495. Bitwise grouping coalesces matching NaN payloads within
    # a batch, while subsequent equality-based lookups and insertions still miss.
    keys = jnp.array([0x7FC00001, 0x7FC00001, 0x7FC00002], dtype=jnp.uint32).view(jnp.float32)
    table = HashTable.build(jax.ShapeDtypeStruct((), jnp.float32), 9, capacity=16)
    table, inserted, present, idx = table.parallel_insert(keys)
    assert inserted.tolist() == present.tolist() == [True, False, True]
    assert int(idx.index[0]) == int(idx.index[1]) != int(idx.index[2])
    assert not bool(jnp.any(table.lookup_parallel(keys)[1]))
    table, inserted_again, _ = table.insert(keys[0])
    assert bool(inserted_again) and int(table.size) == 3


def test_hashtable_checks_array_dtype_before_jit_narrows_keys():
    # Author: tinker495. JAX can truncate host int64 values when x64 is off,
    # causing a different key to be inserted. Validate even when a mask is false.
    with jax.enable_x64(False):
        table = HashTable.build(jax.ShapeDtypeStruct((), jnp.int32), 1, 16)
        wide = np.array([2**32 + 1], dtype=np.int64)
        with pytest.raises(TypeError, match="dtype"):
            table.insert(wide[0])
        for filled in (True, False):
            with pytest.raises(TypeError, match="dtype"):
                table.lookup_parallel(wide, filled=filled)
        with pytest.raises(TypeError, match="dtype"):
            HashTable.build(jax.ShapeDtypeStruct((), jnp.float64), 1, 16)
        with pytest.raises(TypeError, match="DType Kind"):
            HashTable.build(jax.ShapeDtypeStruct((), jnp.complex64), 1, 16)


@pytest.mark.parametrize(
    ("dtype", "canonical"),
    [(jnp.float8_e5m2, 0), (jnp.float8_e4m3fn, 0), (jnp.float8_e4m3fnuz, 128)],
)
def test_float8_byte_encoding_respects_unsigned_zero_formats(dtype, canonical):
    # Author: tinker495. FNUZ uses 0x80 for NaN. Only a signed-zero format
    # can clear that bit pattern, and adjacent subnormals must stay intact.
    class Float8Key(Xtructurable):
        x: FieldDescriptor.scalar(dtype=dtype)

    keys = Float8Key(x=jnp.array([1, 128, 129], dtype=jnp.uint8).view(dtype))
    assert keys.bytes.tolist() == [1, canonical, 129]


def test_mixed_keys_keep_batch_axis_across_zero_leaf_components():
    # Author: tinker495. A metadata-only component contributes no batch axis
    # or key bytes. A full batch still needs one independent slot per data row.
    class Metadata(Xtructurable):
        pass

    spec = (Metadata, jax.ShapeDtypeStruct((), jnp.uint32))
    table = HashTable.build(spec, seed=7, capacity=1024)
    batch = (Metadata(), jnp.arange(1024, dtype=jnp.uint32))
    table, inserted, present, idx = table.parallel_insert(batch)
    assert bool(jnp.all(inserted & present))
    assert int(table.size) == 1024 and table.shape == (2056,)
    assert jnp.array_equal(table[idx][1], batch[1])
    assert bool(jnp.all(table.lookup_parallel(batch)[1]))
    _, found = table.lookup((Metadata(), jnp.uint32(0)))
    assert bool(found)


def test_hashtable_rejects_narrowing_after_x64_mode_change():
    # Author: tinker495. A matching host dtype can still narrow at dispatch if
    # x64 changes after build. The original high bits must remain addressable.
    keys = np.arange(1024, dtype=np.int64) + 2**32
    with jax.enable_x64():
        table = HashTable.build(jax.ShapeDtypeStruct((), jnp.int64), 1, 1024)
        table, inserted, _, idx = table.parallel_insert(keys)
        assert bool(jnp.all(inserted))
    with jax.enable_x64(False):
        with pytest.raises(TypeError, match="x64"):
            table.lookup_parallel(keys)
        with pytest.raises(TypeError, match="x64"):
            table.insert(keys[0])
    with jax.enable_x64():
        assert jnp.array_equal(table[idx], keys)


@pytest.mark.parametrize(
    ("capacity", "bucket_size", "max_probes", "multiplier"),
    [
        (16, 2, 2, 1),
        (16, 2, 4, 1),
        (16, 4, 4, 2),
        (16, 4, 8, 2),
    ],
)
def test_hashtable_max_probes_enforced_without_phantom_keys_or_duplicates(
    capacity, bucket_size, max_probes, multiplier
):
    # Author: tinker495. Regression test for EC3: enforce strict max_probes across
    # single-item insert, parallel_insert, and parallel_insert_resolved so keys
    # never land past lookup's probe limit (no phantom keys, no duplicate re-inserts).
    n_keys = 128
    all_keys = jnp.arange(1, n_keys + 1, dtype=jnp.uint32)

    # 1. Single-item insert vs Python set oracle.
    single_tbl = HashTable.build(
        jax.ShapeDtypeStruct((), jnp.uint32),
        seed=17,
        capacity=capacity,
        bucket_size=bucket_size,
        hash_size_multiplier=multiplier,
        max_probes=max_probes,
    )
    single_ref: set[int] = set()
    for val in all_keys.tolist():
        key = jnp.uint32(val)
        single_tbl, inserted, ins_idx = single_tbl.insert(key)
        lu_idx, found = single_tbl.lookup(key)
        if bool(inserted):
            assert val not in single_ref
            single_ref.add(val)
            assert bool(found), f"Phantom key {val} inserted past max_probes={max_probes}"
            assert int(lu_idx.index) == int(ins_idx.index)
            assert int(single_tbl[lu_idx]) == val
        else:
            assert bool(found) == (val in single_ref)
    assert int(single_tbl.size) == len(single_ref)
    # Re-inserting every recorded key must never produce duplicates.
    for val in sorted(single_ref):
        key = jnp.uint32(val)
        single_tbl, inserted_again, _ = single_tbl.insert(key)
        assert not bool(inserted_again)
        _, still_found = single_tbl.lookup(key)
        assert bool(still_found)
    assert int(single_tbl.size) == len(single_ref)

    # 2. Parallel insert in overlapping waves vs Python set oracle.
    par_tbl = HashTable.build(
        jax.ShapeDtypeStruct((), jnp.uint32),
        seed=17,
        capacity=capacity,
        bucket_size=bucket_size,
        hash_size_multiplier=multiplier,
        max_probes=max_probes,
    )
    par_ref: set[int] = set()
    for start in range(0, n_keys, 16):
        wave = all_keys[start : start + 16]
        par_tbl, inserted, present, ins_idx = par_tbl.parallel_insert(wave)
        lu_idx, found = par_tbl.lookup_parallel(wave)
        for i, val in enumerate(wave.tolist()):
            if bool(inserted[i]):
                assert val not in par_ref
                par_ref.add(val)
                assert bool(present[i])
            if bool(present[i]):
                assert bool(found[i]), (
                    f"Phantom key {val} marked present past max_probes={max_probes}"
                )
                assert int(lu_idx.index[i]) == int(ins_idx.index[i])
                assert int(par_tbl[lu_idx[i]]) == val
                assert val in par_ref
            else:
                assert val not in par_ref
                assert not bool(found[i])
        assert int(par_tbl.size) == len(par_ref)

    # Re-inserting all recorded keys in parallel must insert 0 duplicates.
    if par_ref:
        present_keys = jnp.asarray(sorted(par_ref), dtype=jnp.uint32)
        par_tbl, dup_ins, dup_pres, _ = par_tbl.parallel_insert(present_keys)
        assert not bool(jnp.any(dup_ins))
        assert bool(jnp.all(dup_pres))
        assert int(par_tbl.size) == len(par_ref)

    # 3. resolve_parallel + parallel_insert_resolved across waves.
    res_tbl = HashTable.build(
        jax.ShapeDtypeStruct((), jnp.uint32),
        seed=17,
        capacity=capacity,
        bucket_size=bucket_size,
        hash_size_multiplier=multiplier,
        max_probes=max_probes,
    )
    res_ref: set[int] = set()
    for start in range(0, n_keys, 16):
        wave = all_keys[start : start + 16]
        active = jnp.ones((16,), dtype=jnp.bool_)
        _, _, slots = res_tbl.resolve_parallel(wave, active)
        res_tbl, inserted, present, ins_idx = res_tbl.parallel_insert_resolved(wave, slots, active)
        lu_idx, found = res_tbl.lookup_parallel(wave)
        for i, val in enumerate(wave.tolist()):
            if bool(inserted[i]):
                assert val not in res_ref
                res_ref.add(val)
            if bool(present[i]):
                assert bool(found[i])
                assert int(lu_idx.index[i]) == int(ins_idx.index[i])
                assert int(res_tbl[lu_idx[i]]) == val
            else:
                assert not bool(found[i])
        assert int(res_tbl.size) == len(res_ref)


def test_multidim_batched_hash_and_uint32ed_match_elementwise_oracle():
    # Author: tinker495. Regression test for EC7: 2D/3D batched Xtructurable
    # `.uint32ed`, `.hash()`, and `.hash_with_uint32ed()` must preserve leading
    # batch axes and match elementwise scalar hashing.
    for cls in (HashValueAB, OddBytesValue47):
        batch2d = cls.random((3, 4), key=jax.random.PRNGKey(31))
        scalar_lanes = batch2d[0, 0].uint32ed.shape[0]

        u2d = batch2d.uint32ed
        h2d = batch2d.hash(seed=9)
        hw2d, uw2d = batch2d.hash_with_uint32ed(seed=9)

        assert u2d.shape == (3, 4, scalar_lanes)
        assert h2d.shape == (3, 4)
        assert jnp.array_equal(hw2d, h2d)
        assert jnp.array_equal(uw2d, u2d)

        for a in range(3):
            for b in range(4):
                assert int(h2d[a, b]) == int(batch2d[a, b].hash(seed=9))
                assert jnp.array_equal(u2d[a, b], batch2d[a, b].uint32ed)

        batch3d = cls.random((2, 3, 2), key=jax.random.PRNGKey(37))
        assert batch3d.hash(seed=5).shape == (2, 3, 2)
        assert batch3d.uint32ed.shape == (2, 3, 2, scalar_lanes)
        assert int(batch3d.hash(seed=5)[1, 2, 0]) == int(batch3d[1, 2, 0].hash(seed=5))

        empty2d = cls.default((0, 4))
        assert empty2d.hash(seed=5).shape == (0, 4)
        assert empty2d.uint32ed.shape == (0, 4, scalar_lanes)
