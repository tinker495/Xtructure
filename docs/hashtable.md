# `HashTable` Usage

A bucketed double hash table optimized for JAX.

Define data classes by inheriting from `Xtructurable`.

```python
import jax
import jax.numpy as jnp
from xtructure import HashTable, FieldDescriptor, Xtructurable


# Define a data structure (as an example from core_concepts.md)
class MyDataValue(Xtructurable):
    id: FieldDescriptor.scalar(dtype=jnp.uint32)
    position: FieldDescriptor.tensor(dtype=jnp.float32, shape=(3,))
    flags: FieldDescriptor.tensor(dtype=jnp.bool_, shape=(4,))


# 1. Build the HashTable
#    HashTable.build(dataclass, seed, capacity)
table_capacity = 1000
hash_table = HashTable.build(MyDataValue, 123, table_capacity)
# Note: MyDataValue (the class itself) is passed, not an instance, for build.

# 3. Prepare data to insert
#    Let's create some random data.
num_items_to_insert = 100
key = jax.random.PRNGKey(0)
sample_data = MyDataValue.random(shape=(num_items_to_insert,), key=key)

# 4. Insert data
#    HashTable.parallel_insert(table, samples, filled_mask)
#    'filled_mask' indicates which items in 'sample_data' are valid.
filled_mask = jnp.ones(num_items_to_insert, dtype=jnp.bool_)
hash_table, inserted_mask, unique_mask, idxs = HashTable.parallel_insert(
    hash_table, sample_data, filled_mask
)

print(f"HashTable: Inserted {jnp.sum(inserted_mask)} items.")
print(f"HashTable: Unique input items present: {jnp.sum(unique_mask)}")
print(f"HashTable size: {hash_table.size}")

# inserted_mask: boolean array, true if the item at the corresponding input index was successfully inserted.
# unique_mask: active representatives found in the table or successfully inserted.
# idxs: HashIdx object containing indices in the hash table where items were stored.

# 5. Lookup data
#    HashTable.lookup(table, item_to_lookup)
item_to_check = sample_data[0]  # Let's check the first item we inserted
idx, found = HashTable.lookup(hash_table, item_to_check)

if found:
    retrieved_item = hash_table[idx]  # Access using public __getitem__ with HashIdx
    print(f"HashTable: Item found at index {idx.index}.")
    # You can then compare retrieved_item with item_to_check
else:
    print("HashTable: Item not found.")

# 6. Parallel lookup (for multiple items)
#    HashTable.lookup_parallel(table, items_to_lookup)
items_to_lookup = sample_data[:5]  # Look up first 5 items
idxs, founds = HashTable.lookup_parallel(hash_table, items_to_lookup)
print(f"HashTable: Found {jnp.sum(founds)} out of {len(items_to_lookup)} items in parallel lookup.")

# 7. Single item insertion
#    HashTable.insert(table, item_to_insert)
single_item = MyDataValue.default()
single_item = single_item.replace(
    id=jnp.array(999),
    position=jnp.array([1.0, 2.0, 3.0]),
    flags=jnp.array([True, False, True, False]),
)
hash_table, was_inserted, idx = HashTable.insert(hash_table, single_item)
print(f"HashTable: Single item inserted? {was_inserted}")
```

## Key `HashTable` Details

*   **Bucketed Double Hashing**: Uses `bucket_size` (an internal constant, typically small e.g. 2-4) slots per bucket to resolve collisions. If a bucket is full, double hashing determines the next bucket to probe.
*   **Static config fields**: `HashTable` is a `@base_dataclass` with `static_fields` including `bucket_size` and `max_probes`, so internal JIT code can use `table.bucket_size` / `table.max_probes` directly (no need to pass them through every call). Keep them as Python `int` values (hashable), not JAX arrays.
*   **`HashTable.build(dataclass, seed, capacity, bucket_size=2)`**:
    *   `dataclass`: Key specification — an `Xtructurable` subclass, a `jax.ShapeDtypeStruct` (per-item shape/dtype), or an arbitrary non-empty PyTree of both. Used internally to allocate backing storage and validate key structure/dtype/item-shape contracts.
    *   `seed`: Integer seed for hashing.
    *   `capacity`: Desired user capacity. The internal capacity (`_capacity`) will be larger to accommodate collisions (specifically, `int(HASH_SIZE_MULTIPLIER * capacity / bucket_size)`).
    *   `bucket_size`: Number of slots per bucket.
    *   Floating-point zero canonicalization: IEEE `-0.0` is canonicalized to `+0.0` during lane encoding so `-0.0` hashes identically to `+0.0`, while `NaN != NaN` lookup semantics are preserved.
*   **`HashTable.parallel_insert(table, inputs, filled_mask=None)`**:
    *   `inputs`: A PyTree (or batch of PyTrees) of items to insert.
    *   `filled_mask`: A boolean JAX array indicating which entries in `inputs` are valid. If `None`, all inputs are considered valid.
    *   Returns a tuple of:
        *   `updated_table`: The updated HashTable instance
        *   `inserted_mask`: Active representatives successfully inserted by this call.
        *   `unique_mask`: Active representatives found in the table or successfully inserted. Capacity or probe exhaustion clears both masks for an unplaced row.
        *   `idxs`: Slot indices for the present representatives, also mapped to their duplicates. A failed placement has no valid slot.
*   **`HashTable.lookup(table, item_to_lookup)`**:
    *   Returns `idx` (a `HashIdx` object with `.index`) and `found` (boolean).
    *   If `found` is true, the item can be retrieved via `table[idx]`.
*   **`HashTable.lookup_parallel(table, inputs, filled=True, probe=None, *, assume_unique=False)`**:
    *   Deduplicates active duplicates in `inputs` within the same uint32 hash pass by default (`assume_unique=False`), probes the table at most once per distinct state, and restores the representative `(idxs, founds)` result to every active duplicate row.
    *   Set `assume_unique=True` when active entries in `inputs` have already been deduplicated upstream (e.g. via `xnp.unique_mask`).
    *   Returns `idxs` (a `HashIdx` object with `.index` for each item) and `founds` (boolean array indicating which items were found).
*   **`HashTable.lookup_parallel_with_probe(table, inputs, filled=True, probe=None, *, assume_unique=False)`**:
    *   Identical to `lookup_parallel`, and additionally returns `probe` (`HashTableProbe`) as `(idxs, founds, probe)` so a subsequent `parallel_insert` on the same batch can reuse the hash pass.
*   **`HashTable.insert(table, item_to_insert)`**:
    *   Inserts a single item into the hash table.
    *   `item_to_insert`: The item to insert.
    *   Returns a tuple of:
        *   `updated_table`: The updated HashTable instance
        *   `was_inserted`: Boolean indicating if the item was actually inserted (not already present)
        *   `idx`: A `HashIdx` object with `.index` for where the item was stored

### Reusing resolved slots

For a lookup followed by insertion on the same table snapshot, retain the
resolved slots to avoid a second probe walk. Choose a boolean vector of unique
rows from those active at lookup. If you reorder or slice the states, apply the
same operation to every leaf of the slots with `jax.tree.map`. Resolve again
after modifying the table.

```python
# active selects unique rows; keep is a further application-level filter.
idxs, found, slots = table.resolve_parallel(states, active)
updated, inserted, present, idxs = table.parallel_insert_resolved(states, slots, active & keep)
```
