# `BGPQ` (Batched GPU Priority Queue) Usage

A priority queue optimized for batched operations on GPUs. It maintains items sorted by a key.

Define data classes by inheriting from `Xtructurable`.

```python
import jax
import jax.numpy as jnp
from xtructure import BGPQ, FieldDescriptor, Xtructurable


# Define a data structure for BGPQ values (as an example from core_concepts.md)
class MyHeapItem(Xtructurable):
    task_id: FieldDescriptor.scalar(dtype=jnp.int32)
    payload: FieldDescriptor.tensor(dtype=jnp.float64, shape=(2, 2))


# 1. Build a BGPQ
#    BGPQ.build(total_size, batch_size, value_class)
pq_total_size = 2000  # Max number of items
pq_batch_size = 128  # Items per operation (multiples of 128 align GPU/TPU lanes)
priority_queue = BGPQ.build(pq_total_size, pq_batch_size, MyHeapItem)
# Note: MyHeapItem (the class itself) is passed.

print(
    f"BGPQ: Built with max_size={priority_queue.max_size}, batch_size={priority_queue.batch_size}"
)

# 2. Prepare keys and values to insert
num_items_to_insert_pq = 150
prng_key = jax.random.PRNGKey(10)
keys_for_pq = jax.random.uniform(prng_key, (num_items_to_insert_pq,)).astype(jnp.float32)
prng_key, subkey = jax.random.split(prng_key)
values_for_pq = MyHeapItem.random(shape=(num_items_to_insert_pq,), key=subkey)

# 3. Insert data into BGPQ in batches
#    BGPQ.insert expects keys and values to be shaped to pq_batch_size.
#    Loop through data in chunks and use BGPQ.make_batched for padding.
print(f"BGPQ: Starting to insert {num_items_to_insert_pq} items.")
for i in range(0, num_items_to_insert_pq, pq_batch_size):
    start_idx = i
    end_idx = min(i + pq_batch_size, num_items_to_insert_pq)

    current_keys_chunk = keys_for_pq[start_idx:end_idx]
    # For PyTrees (like our MyHeapItem), slice each leaf array
    current_values_chunk = jax.tree_util.tree_map(lambda arr: arr[start_idx:end_idx], values_for_pq)

    # Pad the chunk if it's smaller than pq_batch_size
    keys_to_insert, values_to_insert = BGPQ.make_batched(
        current_keys_chunk, current_values_chunk, pq_batch_size
    )

    priority_queue = BGPQ.insert(priority_queue, keys_to_insert, values_to_insert)

print(f"BGPQ: Inserted items. Current size: {priority_queue.size}")

# 4. Delete minimums (deletes a batch of batch_size items)
#    BGPQ.delete_mins(heap)
if priority_queue.size > 0:
    priority_queue, min_keys, min_values = BGPQ.delete_mins(priority_queue)
    # min_keys and min_values will have shape (pq_batch_size, ...)

    # Filter out padded items (keys will be jnp.inf for padding)
    valid_mask = jnp.isfinite(min_keys)
    actual_min_keys = min_keys[valid_mask]
    actual_min_values = jax.tree_util.tree_map(lambda x: x[valid_mask], min_values)

    print(f"BGPQ: Deleted {jnp.sum(valid_mask)} items.")
    if jnp.sum(valid_mask) > 0:
        print(f"BGPQ: Smallest key deleted: {actual_min_keys[0]}")
        # print(f"BGPQ: Corresponding value: {actual_min_values[0]}") # If you want to see the value
    print(f"BGPQ: Size after deletion: {priority_queue.size}")
else:
    print("BGPQ: Heap is empty, cannot delete.")
```

## Key `BGPQ` Details

*   **Batched Operations**: All operations (insert, delete_mins) are designed to work on batches of data of size `batch_size`.
*   **Static config fields**: `BGPQ` is a `@base_dataclass` with `static_fields` including `batch_size`/`branch_size`/`max_size`, so internal JIT code treats them as compile-time metadata. Keep these as Python `int` values (hashable), not JAX arrays.
*   **`BGPQ.build(total_size, batch_size, value_class, key_dtype=jnp.float32)`**:
    *   `total_size`: Desired maximum capacity. The actual `max_size` of the queue might be slightly larger to be an exact multiple of `batch_size` (calculated as `ceil(total_size / batch_size) * batch_size`).
    *   `batch_size`: The fixed size for all batch operations. Choosing `batch_size % 128 == 0` aligns GPU warpgroups and TPU 128-lane vector registers so buffer merges operate on aligned `2 * batch_size` blocks.
    *   `value_class`: Specification for values stored in the queue — a custom `Xtructurable` subclass, a `jax.ShapeDtypeStruct` (per-item shape/dtype), or an arbitrary non-empty PyTree of both. `Xtructurable` leaves are initialized via `.default()` and array leaves via `jnp.zeros`.
    *   `key_dtype`: Dtype for keys; defaults to `jnp.float32` (native 32-bit VPU arithmetic, exact integer representation up to `2^24`, and SparseCore 32-bit compatibility). Callers targeting tighter GPU bandwidth may pass `jnp.float16` explicitly. Public insert and merge entry points cast incoming keys to `key_dtype` so internal stores and buffers remain dtype-consistent.
*   **`BGPQ.make_batched(keys, values, batch_size)`**: (Static method)
    *   A crucial helper to prepare data for `BGPQ.insert()`. It takes a chunk of keys and corresponding values and pads them to the required `batch_size`.
    *   Keys are padded with `jnp.inf`.
    *   Values are padded per leaf (`default()` for `Xtructurable` leaves and zeros for array leaves).
    *   Returns `batched_keys, batched_values`.
*   **`heap.make_batched_like(keys, values)`**: (Instance method)
    *   Same behavior as `BGPQ.make_batched`, but uses `heap.batch_size` (a `static_fields` config) instead of requiring `batch_size` to be passed around.
*   **`BGPQ.insert(heap, block_key, block_val)`**:
    *   Inserts a batch of keys and values. Inputs (`block_key`, `block_val`) *must* be pre-batched, typically using `BGPQ.make_batched()`.
    *   The function automatically counts the number of finite keys in `block_key` to determine how many items are being added.
*   **`heap.insert_rows(block_keys, block_vals, n_rows)`**:
    *   Inserts the first `n_rows` rows (`shape [k, batch_size]`), skipping row sorting and heap mutation when `n_rows == 0`.
*   **`heap.insert_sorted_masked(block_key, block_val, mask)`**:
    *   Inserts active (`mask=True`) finite entries from an already-nondecreasing block by compacting them to a sorted prefix in `O(batch_size)` without re-sorting, skipping compaction and heap work when no entry is active.
*   **`heap.min_key`**:
    *   `O(1)` property returning the smallest key currently in the queue, or `+inf` when empty.
*   **`BGPQ.delete_mins(heap)`**:
    *   Returns the modified queue, a batch of `batch_size` smallest keys, and their corresponding values.
    *   **Important**: If the queue contains fewer than `batch_size` items, the returned `min_keys` and `min_values` arrays will be padded (keys with `jnp.inf`, values with their defaults). You **must** use a filter like `valid_mask = jnp.isfinite(min_keys)` to identify and use only the actual (non-padded) items returned.
*   **Internal Structure**: The BGPQ maintains a min-heap structure. This heap is composed of multiple sorted blocks, each of size `batch_size`, allowing for efficient batched heap operations. Its staging buffer (`key_buffer` / `val_buffer`) is also sized to `batch_size` while holding at most `batch_size - 1` active entries (with at least one trailing `+inf` slot), so block-buffer merges operate on `2 * batch_size` aligned arrays.
    *   Merging two sorted blocks keeps the left block first on ties, including `+inf` padding. The same permutation reorders the values. This local ordering does not imply FIFO removal across the whole queue.
    *   On CUDA GPUs with compute capability 8.0 or newer and JAX 0.12.1 or newer, Mosaic GPU merges nonempty blocks of matching `float16` or `float32` keys with a combined length of at least 512. Each lane finds its key's position in the opposite block. Other targets, smaller inputs and other dtypes use a stable XLA sort. An empty block needs no sorting.
