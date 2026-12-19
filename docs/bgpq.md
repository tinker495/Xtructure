# `BGPQ` (Batched GPU Priority Queue) Usage

A priority queue optimized for batched operations on GPUs. It maintains items sorted by a floating-point key in fixed-width blocks of size `batch_size`.

GPU workload validation starts at `1,024` input items per batched operation (standard sweep: `1,024`, `4,096`, `16,384`; see [`xtructure_benchmarks/README.md`](https://github.com/tinker495/Xtructure/blob/main/xtructure_benchmarks/README.md)). Choosing `batch_size % 128 == 0` aligns GPU warpgroups and TPU 128-lane vector registers. Both conventions are performance guidelines; the public API accepts any valid positive `batch_size`.

## Batched GPU example (full first block)

When the input already spans a full block of `batch_size` items, insert it directly without extra padding:

```python
from typing import Annotated

import jax
import jax.numpy as jnp

from xtructure import BGPQ, FieldDescriptor, Xtructurable


class MyHeapItem(Xtructurable):
    task_id: Annotated[jax.Array, FieldDescriptor.scalar(dtype=jnp.int32)]
    payload: Annotated[jax.Array, FieldDescriptor.tensor(dtype=jnp.float32, shape=(2, 2))]


# 1. Build a BGPQ: distinguish input batch_size from total storage capacity.
batch_size = 1024
total_capacity = 4 * batch_size
priority_queue = BGPQ.build(total_capacity, batch_size, MyHeapItem)
print(
    f"BGPQ built: batch_size={priority_queue.batch_size}, "
    f"max_size={priority_queue.max_size}, branch_size={priority_queue.branch_size}"
)

# 2. Insert a complete block of 1,024 items directly.
prng_key = jax.random.PRNGKey(10)
prng_key, key_rng, val_rng = jax.random.split(prng_key, 3)
keys_block = jax.random.uniform(key_rng, (batch_size,), dtype=jnp.float32)
values_block = MyHeapItem.random(shape=(batch_size,), key=val_rng)

priority_queue = priority_queue.insert(keys_block, values_block)
print(
    f"After insert: input={batch_size}, active_live={int(priority_queue.size)}, "
    f"capacity={priority_queue.max_size}, min_key={float(priority_queue.min_key):.4f}"
)

# 3. Delete one block of smallest keys and verify ordering without dumping all rows.
priority_queue, min_keys, min_values = priority_queue.delete_mins()
valid_mask = jnp.isfinite(min_keys)
active_deleted = int(jnp.sum(valid_mask))
is_sorted = bool(jnp.all(min_keys[1:active_deleted] >= min_keys[: active_deleted - 1]))
print(
    f"After delete_mins: deleted={active_deleted}/{batch_size}, sorted={is_sorted}, "
    f"first_key={float(min_keys[0]):.4f}, last_key={float(min_keys[active_deleted - 1]):.4f}, "
    f"first_task_id={int(min_values.task_id[0])}, remaining={int(priority_queue.size)}"
)
```

## Padding a short tail batch (API behavior check)

When a final chunk has fewer than `batch_size` items, pad it to `batch_size` with `make_batched_like` (or `BGPQ.make_batched`). Padding keys are `+inf` and never count toward `priority_queue.size`. Short tails illustrate API padding behavior rather than GPU workload throughput:

```python
from typing import Annotated

import jax
import jax.numpy as jnp

from xtructure import BGPQ, FieldDescriptor, Xtructurable


class MyHeapItem(Xtructurable):
    task_id: Annotated[jax.Array, FieldDescriptor.scalar(dtype=jnp.int32)]
    payload: Annotated[jax.Array, FieldDescriptor.tensor(dtype=jnp.float32, shape=(2, 2))]


batch_size = 1024
tail_items = 300
priority_queue = BGPQ.build(2 * batch_size, batch_size, MyHeapItem)

prng_key = jax.random.PRNGKey(20)
key_rng, val_rng = jax.random.split(prng_key)
tail_keys = jax.random.uniform(key_rng, (tail_items,), dtype=jnp.float32)
tail_values = MyHeapItem.random(shape=(tail_items,), key=val_rng)

padded_keys, padded_values = priority_queue.make_batched_like(tail_keys, tail_values)
priority_queue = priority_queue.insert(padded_keys, padded_values)
priority_queue, out_keys, _ = priority_queue.delete_mins()
valid_count = int(jnp.sum(jnp.isfinite(out_keys)))
print(
    f"Tail batch: block_width={batch_size}, active_input={tail_items}, "
    f"deleted_valid={valid_count}, remaining={int(priority_queue.size)}"
)
```

## Key `BGPQ` Details

*   **Batched Operations**: All operations (`insert`, `delete_mins`) operate on blocks of length `batch_size`. Standard GPU workload validation uses `1,024`, `4,096`, and `16,384` items per operation.
*   **Static config fields**: `BGPQ` is a `@base_dataclass` with `static_fields` including `batch_size`/`branch_size`/`max_size`, so internal JIT code treats them as compile-time metadata. Keep these as Python `int` values (hashable), not JAX arrays.
*   **`BGPQ.build(total_size, batch_size, value_class, key_dtype=jnp.float32)`**:
    *   `total_size`: Desired maximum capacity. The actual `max_size` of the queue is rounded up to an exact multiple of `batch_size` (`ceil(total_size / batch_size) * batch_size`).
    *   `batch_size`: Fixed width for all block operations. Multiples of `128` align GPU warpgroups and TPU 128-lane vector registers; `1,024+` is the recommended GPU workload scale.
    *   `value_class`: Specification for values stored in the queue — a custom `Xtructurable` subclass, a `jax.ShapeDtypeStruct` (per-item shape/dtype), or an arbitrary non-empty PyTree of both. `Xtructurable` leaves are initialized via `.default()` and array leaves via `jnp.zeros`.
    *   `key_dtype`: Dtype for keys; defaults to `jnp.float32` (native 32-bit VPU arithmetic, exact integer representation up to `2^24`, and SparseCore 32-bit compatibility). Callers targeting tighter GPU bandwidth may pass `jnp.float16` explicitly. Public insert and merge entry points cast incoming keys to `key_dtype` so internal stores and buffers remain dtype-consistent.
*   **`BGPQ.make_batched(keys, values, batch_size)`** and **`heap.make_batched_like(keys, values)`**:
    *   Prepare a shorter tail chunk for `insert()` by padding keys with `+inf` and values per leaf (`default()` for `Xtructurable` leaves, zeros for array leaves). Complete blocks (`len(keys) == batch_size`) need no padding.
*   **`heap.insert(block_key, block_val)`**:
    *   Inserts a block of length `batch_size`. Finite keys count as active items; `+inf` slots are ignored padding.
*   **`heap.insert_rows(block_keys, block_vals, n_rows)`**:
    *   Inserts the first `n_rows` rows (`shape [k, batch_size]`), skipping row sorting and heap mutation when `n_rows == 0`.
*   **`heap.insert_sorted_masked(block_key, block_val, mask)`**:
    *   Inserts active (`mask=True`) finite entries from an already-nondecreasing block by compacting them to a sorted prefix in `O(batch_size)` without re-sorting, skipping compaction and heap work when no entry is active.
*   **`heap.min_key`**:
    *   `O(1)` property returning the smallest key currently in the queue, or `+inf` when empty.
*   **`heap.delete_mins()`**:
    *   Returns `(updated_heap, min_keys, min_values)` with shape `(batch_size, ...)`.
    *   **Important**: If fewer than `batch_size` items are live, tail slots are padded (`+inf` keys, default values). Filter active outputs with `valid_mask = jnp.isfinite(min_keys)`.
*   **Internal Structure**: The BGPQ maintains a min-heap of sorted blocks of length `batch_size` plus a staging buffer (`key_buffer` / `val_buffer`) of length `batch_size` holding at most `batch_size - 1` active entries (with at least one trailing `+inf` slot), so block-buffer merges operate on `2 * batch_size` aligned arrays.
    *   Merging two sorted blocks keeps the left block first on ties, including `+inf` padding. The same permutation reorders the values. This local ordering does not imply FIFO removal across the whole queue.
    *   On CUDA GPUs with compute capability 8.0 or newer and JAX 0.12.1 or newer, Mosaic GPU merges nonempty blocks of matching `float16` or `float32` keys with a combined length of at least 512. Each lane finds its key's position in the opposite block. Other targets, smaller inputs and other dtypes use a stable XLA sort. An empty block needs no sorting.
