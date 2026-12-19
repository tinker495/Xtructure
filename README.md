<div align="center">
  <img src="images/Xtructure.svg" alt="Xtructure Logo" width="600">
</div>

# Xtructure

A Python package providing JAX-optimized data structures, including a batched priority queue and a bucketed double hash table.

## Features

- Stack (`Stack`): A LIFO (Last-In, First-Out) data structure.
- Queue (`Queue`): A FIFO (First-In, First-Out) data structure.
- Batched GPU Priority Queue (`BGPQ`): A batched priority queue optimized for GPU operations.
- Bucketed Double Hash Table (`HashTable`): A hash table optimized for GPU operations using double hashing and bucketed storage.
- Xtructure NumPy (`xtructure_numpy`): JAX-compatible operations for dataclass manipulation including concatenation, stacking, padding, conditional selection, deduplication, and element selection.
- Optimized for JAX.

## Structure Layout Flexibility

Xtructure stores every `Xtructurable` instance in **Structure of Arrays (SoA)**
form for JAX performance, yet exposes **Array of Structures (AoS)** semantics to
callers. See [Structure Layout Flexibility](https://tinker495.github.io/Xtructure/layout_flexibility.html) for the
full rationale, breakdown of supporting utilities, and a worked example.

## Installation

`xtructure` ships a single package, runtime path, and public API across GPU, TPU, and CPU. Accelerator backend plugins are separated into `cuda` and `tpu` optional extras (while benchmark visualization dependencies `matplotlib` and `tyro` are included by default), so installing only `xtructure[tpu]` or plain `xtructure` never pulls `jax-cuda*` or `nvidia-*` wheels:

- **Linux GPU (CUDA):**

```bash
uv add "xtructure[cuda] @ git+https://github.com/tinker495/Xtructure.git@main"
# or with pip
pip install "xtructure[cuda] @ git+https://github.com/tinker495/Xtructure.git@main"
```

- **Cloud TPU VM (fresh environment):**

```bash
uv add "xtructure[tpu] @ git+https://github.com/tinker495/Xtructure.git@main"
# or with pip
pip install "xtructure[tpu] @ git+https://github.com/tinker495/Xtructure.git@main"
```

- **Pre-installed TPU JAX environments (Kaggle `v5e-8`, Colab `v5e-1` / `v6e-1`, pre-provisioned Cloud TPU VM):**

```bash
pip install "xtructure @ git+https://github.com/tinker495/Xtructure.git@main"
```

Plain `xtructure` reuses the pre-installed `jax>=0.11.2` and `libtpu` runtime without pulling `jax-cuda*` or `nvidia-*` wheels (if the pre-installed JAX version is older than `0.11.2`, install `xtructure[tpu]` instead).

- **CPU / macOS / Windows:**

```bash
uv add "xtructure @ git+https://github.com/tinker495/Xtructure.git@main"
# or with pip
pip install "xtructure @ git+https://github.com/tinker495/Xtructure.git@main"
```

> **Note:** `[tool.uv].conflicts` is enforced only when working directly inside the `Xtructure` project with `uv`. Neither `pip` nor external consumer projects installing `xtructure` as a dependency enforce a dependency's `[tool.uv].conflicts`, so never request `cuda` and `tpu` together (for example `xtructure[cuda,tpu]`) in any package manager.

- **Local development (defaults to Linux CUDA):** run `uv sync` inside the repository to install `dev` and Linux `jax[cuda]` by default via `[tool.uv].default-groups = ["dev", "cuda"]` (`uv sync --no-default-groups --group dev` for a CPU-only CI/dev environment, or `uv sync --no-group cuda --extra tpu` for a CUDA-free TPU environment with dev tools). Then use `uv run --no-sync pytest` for tests and `uv run --no-sync ty check` for the library and benchmarks (pass `--no-sync` so `uv run` preserves a CPU-only or TPU-only environment instead of re-syncing `default-groups`). For PRs targeting `main`, run `uv run --no-sync python .github/scripts/check_types.py --base origin/main` to check for new errors.

## Documentation

Detailed documentation on how to use Xtructure is available at [https://tinker495.github.io/Xtructure/](https://tinker495.github.io/Xtructure/).

*   **[Core Concepts](https://tinker495.github.io/Xtructure/core_concepts.html)**: Learn how to define custom data structures by inheriting from `Xtructurable` and declaring fields with `FieldDescriptor`.
*   **[Stack Usage](https://tinker495.github.io/Xtructure/stack.html)**: Guide to using the Stack data structure.
*   **[Queue Usage](https://tinker495.github.io/Xtructure/queue.html)**: Guide to using the Queue data structure.
*   **[BGPQ Usage](https://tinker495.github.io/Xtructure/bgpq.html)**: Guide to using the Batched GPU Priority Queue.
*   **[HashTable Usage](https://tinker495.github.io/Xtructure/hashtable.html)**: Guide to using the bucketed double hash table.
*   **[Xtructure NumPy Operations](https://tinker495.github.io/Xtructure/xnp.html)**: Guide to using `xtructure_numpy` (`xnp`) operations for dataclass manipulation.
*   **[Structure Layout Flexibility](https://tinker495.github.io/Xtructure/layout_flexibility.html)**: How SoA storage and AoS semantics coexist in Xtructure.

Quick examples can still be found below for a brief overview.

## Quick Examples

Define structures by inheriting from `Xtructurable`, with options in the class header.

An instance's `.shape` is a plain tuple of shared batch axes. Read field shape
metadata with `.layout.field_shape_for("field")`.

Data construction and operations validate field dtypes, intrinsic shapes, shared
batch axes, and custom validators. Use `replace` for validated changes. JAX PyTree
reconstruction preserves structure and defers validation until a data API is used;
see [runtime validation](docs/core_concepts.md#runtime-validation) for the boundary.

```python
import jax
import jax.numpy as jnp

from xtructure import BGPQ, FieldDescriptor, HashTable, Queue, Stack, Xtructurable
from xtructure import numpy as xnp  # Recommended import method


# Define a custom data structure by inheritance
class MyDataValue(Xtructurable):
    a: FieldDescriptor.scalar(dtype=jnp.uint8)
    b: FieldDescriptor.tensor(dtype=jnp.uint32, shape=(1, 2))


# Standard GPU batch examples start at 1,024 input items per operation.
# See xtructure_benchmarks/README.md for the 1,024 / 4,096 / 16,384 benchmark sweep.
batch_size = 1024

# --- HashTable Example ---
print("--- HashTable Example ---")

key = jax.random.PRNGKey(0)
key, subkey = jax.random.split(key)
hash_table: HashTable = HashTable.build(MyDataValue, seed=1, capacity=2 * batch_size)

items_to_insert = MyDataValue.random((batch_size,), key=subkey)
active_mask = jnp.ones((batch_size,), dtype=jnp.bool_)
_, _, probe = hash_table.lookup_parallel_with_probe(items_to_insert, filled=active_mask)
hash_table, inserted_mask, _, idxs = hash_table.parallel_insert(
    items_to_insert, filled=active_mask, probe=probe
)
_, founds = hash_table.lookup_parallel(items_to_insert, filled=active_mask, probe=probe)
print(
    f"HashTable: input={batch_size}, active={int(jnp.sum(active_mask))}, "
    f"inserted={int(jnp.sum(inserted_mask))}, found={int(jnp.sum(founds))}, "
    f"live_size={int(hash_table.size)}, slot_shape={hash_table.shape}"
)

# Single-item lookup (API behavior check, not a GPU workload)
_, single_found = hash_table.lookup(items_to_insert[0])
print(f"HashTable: single-item lookup found={bool(single_found)}")


# --- Batched GPU Priority Queue (BGPQ) Example ---
print("\n--- BGPQ Example ---")

# batch_size % 128 == 0 aligns GPU/TPU lanes; 1,024+ is the GPU workload floor.
key = jax.random.PRNGKey(1)
priority_queue = BGPQ.build(total_size=4 * batch_size, batch_size=batch_size, value_class=MyDataValue)
key, subkey1, subkey2 = jax.random.split(key, 3)
keys_to_insert = jax.random.uniform(subkey1, (batch_size,), dtype=jnp.float32)
values_to_insert = MyDataValue.random((batch_size,), key=subkey2)

# Complete first batch requires no padding
priority_queue = priority_queue.insert(keys_to_insert, values_to_insert)
priority_queue, min_keys, _ = priority_queue.delete_mins()
valid_mask = jnp.isfinite(min_keys)
is_sorted = bool(jnp.all(min_keys[1:] >= min_keys[:-1]))
print(
    f"BGPQ: input={batch_size}, active={int(jnp.sum(valid_mask))}, "
    f"capacity={priority_queue.max_size}, sorted={is_sorted}, "
    f"min_key={float(min_keys[0]):.4f}, max_key={float(min_keys[-1]):.4f}, "
    f"remaining={int(priority_queue.size)}"
)


# --- Stack & Queue Examples ---
print("\n--- Stack & Queue Examples ---")

stack = Stack.build(max_size=2 * batch_size, value_class=MyDataValue)
stack = stack.push(items_to_insert)
stack, popped = stack.pop(batch_size)
print(
    f"Stack: input={batch_size}, capacity={stack.max_size}, "
    f"popped_shape={popped.shape}, remaining={int(stack.size)}, "
    f"order_matches={bool(jnp.array_equal(popped.a, items_to_insert.a))}"
)

queue = Queue.build(max_size=2 * batch_size, value_class=MyDataValue)
queue = queue.enqueue(items_to_insert)
queue, dequeued = queue.dequeue(batch_size)
print(
    f"Queue: input={batch_size}, capacity={queue.max_size}, "
    f"dequeued_shape={dequeued.shape}, remaining={int(queue.size)}, "
    f"order_matches={bool(jnp.array_equal(dequeued.a, items_to_insert.a))}"
)


# --- Xtructure NumPy Operations Example ---
print("\n--- Xtructure NumPy Operations Example ---")

# Create some test data
data1 = MyDataValue.default((3,))
data1 = data1.replace(
    a=jnp.array([1, 2, 3], dtype=jnp.uint8),
    b=jnp.array([[[1, 2]], [[3, 4]], [[5, 6]]], dtype=jnp.uint32),
)

data2 = MyDataValue.default((2,))
data2 = data2.replace(
    a=jnp.array([4, 5], dtype=jnp.uint8),
    b=jnp.array([[[7, 8]], [[9, 10]]], dtype=jnp.uint32),
)

# Concatenate dataclasses
concatenated = xnp.concat([data1, data2])
print(f"XNP: Concatenated shape: {concatenated.shape}")

# Stack dataclasses (requires same batch shape)
data3 = MyDataValue.default((3,))
data3 = data3.replace(
    a=jnp.array([6, 7, 8], dtype=jnp.uint8),
    b=jnp.array([[[11, 12]], [[13, 14]], [[15, 16]]], dtype=jnp.uint32),
)
stacked = xnp.stack([data1, data3])
print(f"XNP: Stacked shape: {stacked.shape}")

# Conditional operations
condition = jnp.array([True, False, True])
filtered = jax.vmap(xnp.where)(condition, data1, data3)
print(f"XNP: Conditional filtering: {filtered.a}")

# Unique filtering
mask = xnp.unique_mask(data1)
print(f"XNP: Unique mask: {mask}")

# Take specific elements
taken = xnp.take(data1, jnp.array([0, 2]), axis=0)
print(f"XNP: Taken elements: {taken.a}")

# Update values conditionally
indices = jnp.array([0, 1])
condition = jnp.array([True, False])
new_values = MyDataValue.default((2,))
new_values = new_values.replace(
    a=jnp.array([99, 100], dtype=jnp.uint8),
    b=jnp.array([[[99, 99]], [[100, 100]]], dtype=jnp.uint32),
)
updated = xnp.update_on_condition(data1, indices, condition, new_values)
print(f"XNP: Updated elements: {updated.a}")
```

## Working Example

For a fully functional example using `Xtructure`, check out the [JAxtar](https://github.com/tinker495/JAxtar) repository. `JAxtar` demonstrates how to use `Xtructure` to build a JAX-native, parallelizable A* and Q* solver for neural heuristic search research, showcasing the library in a real, high-performance computing workflow.

## Benchmark Results

Measured on NVIDIA GeForce RTX 5090.

Raw JSON links are in the last column; plots show ops/sec by batch size.

| Structure | Op A (plot) | Op B (plot) | Results |
| --- | --- | --- | --- |
| Stack | ![Push](./xtructure_benchmarks/benchmark_data/stack_push_performance.png) | ![Pop](./xtructure_benchmarks/benchmark_data/stack_pop_performance.png) | [`stack_results.json`](./xtructure_benchmarks/benchmark_data/stack_results.json) |
| Queue | ![Enqueue](./xtructure_benchmarks/benchmark_data/queue_enqueue_performance.png) | ![Dequeue](./xtructure_benchmarks/benchmark_data/queue_dequeue_performance.png) | [`queue_results.json`](./xtructure_benchmarks/benchmark_data/queue_results.json) |
| BGPQ (Heap) | ![Insert](./xtructure_benchmarks/benchmark_data/heap_insert_performance.png) | ![Delete](./xtructure_benchmarks/benchmark_data/heap_delete_performance.png) | [`heap_results.json`](./xtructure_benchmarks/benchmark_data/heap_results.json) |
| Hash Table | ![Insert](./xtructure_benchmarks/benchmark_data/hashtable_insert_performance.png) | ![Lookup](./xtructure_benchmarks/benchmark_data/hashtable_lookup_performance.png) | [`hashtable_results.json`](./xtructure_benchmarks/benchmark_data/hashtable_results.json) |

### Detailed Results (median ops/sec ± IQR; speedup = xtructure/python)

Values are shown in the order 1,024 / 4,096 / 16,384. Units abbreviated: K=1e3, M=1e6.

| Structure | Operation | xtructure (median ± IQR) | python (median ± IQR) | Speedup (×) |
| --- | --- | --- | --- | --- |
| Stack | Push | 14.54M ± 2.64M<br/>80.67M ± 24.31M<br/>269.43M ± 37.55M | 42.56K ± 1.91K<br/>51.53K ± 15.00K<br/>46.00K ± 1.31K | x 341.64<br/>x 1,566.09<br/>x 5,859.23 |
| Stack | Pop | 5.27M ± 0.79M<br/>13.38M ± 2.14M<br/>30.33M ± 1.87M | 251.70K ± 30.27K<br/>253.13K ± 11.31K<br/>246.30K ± 10.52K | x 20.93<br/>x 52.85<br/>x 123.17 |
| Queue | Enqueue | 12.87M ± 2.24M<br/>57.15M ± 25.25M<br/>225.20M ± 76.03M | 49.92K ± 1.39K<br/>50.11K ± 13.59K<br/>47.15K ± 3.06K | x 257.83<br/>x 1,140.49<br/>x 4,777.20 |
| Queue | Dequeue | 5.02M ± 0.48M<br/>12.91M ± 1.67M<br/>29.11M ± 2.38M | 259.49K ± 28.88K<br/>244.84K ± 4.63K<br/>241.12K ± 5.37K | x 19.36<br/>x 52.77<br/>x 120.74 |
| BGPQ (Heap) | Insert | 6.06M ± 0.94M<br/>22.30M ± 8.14M<br/>85.58M ± 9.52M | 30.38M ± 0.36M<br/>27.90M ± 2.07M<br/>29.66M ± 1.10M | x 0.20<br/>x 0.80<br/>x 2.89 |
| BGPQ (Heap) | Delete | 3.72M ± 0.28M<br/>11.56M ± 2.90M<br/>26.71M ± 1.90M | 5.08M ± 0.10M<br/>3.91M ± 0.10M<br/>3.16M ± 0.29M | x 0.73<br/>x 2.95<br/>x 8.44 |
| Hash Table | Insert | 289.29K ± 1.77K<br/>1.15M ± 19.00K<br/>3.91M ± 60.75K | 37.30K ± 1.33K<br/>24.82K ± 3.21K<br/>37.06K ± 13.53K | x 7.76<br/>x 46.43<br/>x 105.49 |
| Hash Table | Lookup | 317.28K ± 2.88K<br/>1.37M ± 54.82K<br/>4.67M ± 161.00K | 39.22K ± 1.53K<br/>39.61K ± 0.44K<br/>36.59K ± 2.42K | x 8.09<br/>x 34.67<br/>x 127.67 |

## Citation

If you use this code in your research, please cite:

```
@software{kyuseokjung2025xtructure,
    title={xtructure: JAX-optimized Data Structures},
    author={Kyuseok Jung},
    url = {https://github.com/tinker495/Xtructure},
    year={2025},
}
```
