# `Queue` Usage

A JAX-compatible bounded batched Queue data structure for FIFO (First-In, First-Out) operations, backed by a single packed byte buffer on GPU and TPU.

GPU workload validation starts at `1,024` input items per batched operation (standard sweep: `1,024`, `4,096`, `16,384`; see [`xtructure_benchmarks/README.md`](https://github.com/tinker495/Xtructure/blob/main/xtructure_benchmarks/README.md)). Choosing `max_size % 128 == 0` aligns packed row groups on GPU/TPU. Both conventions are performance guidelines; the public API also supports single-item and partial-batch calls.

## Batched GPU example

```python
from typing import Annotated

import jax
import jax.numpy as jnp

from xtructure import FieldDescriptor, Queue, Xtructurable


class Point(Xtructurable):
    x: Annotated[jax.Array, FieldDescriptor.scalar(dtype=jnp.uint32)]
    y: Annotated[jax.Array, FieldDescriptor.scalar(dtype=jnp.uint32)]


# 1. Build the Queue: distinguish input batch_size from storage capacity.
batch_size = 1024
capacity = 2 * batch_size
queue = Queue.build(max_size=capacity, value_class=Point)

# 2. Enqueue a full GPU batch of 1,024 items.
batch_points = Point(
    x=jnp.arange(batch_size, dtype=jnp.uint32),
    y=jnp.arange(batch_size, 2 * batch_size, dtype=jnp.uint32),
)
queue = queue.enqueue(batch_points)
print(
    f"After enqueue: input={batch_size}, active={batch_size}, "
    f"live_size={int(queue.size)}, head={int(queue.head)}, tail={int(queue.tail)}, "
    f"capacity={queue.max_size}"
)

# 3. Peek at the front batch without advancing head.
peeked = queue.peek(batch_size)
assert int(queue.head) == 0 and int(queue.size) == batch_size

# 4. Dequeue the front batch and verify FIFO endpoints without printing all 1,024 rows.
before_size = int(queue.size)
queue, dequeued = queue.dequeue(batch_size)
valid_dequeued = before_size - int(queue.size)
assert bool(jnp.array_equal(peeked.x, dequeued.x))
print(
    f"After dequeue: requested={batch_size}, valid_dequeued={valid_dequeued}, "
    f"first_x={int(dequeued.x[0])}, last_x={int(dequeued.x[valid_dequeued - 1])}, "
    f"head={int(queue.head)}, tail={int(queue.tail)}, remaining={int(queue.size)}"
)

# 5. Masked enqueue: input width (1,024) stays fixed while active count is half.
queue = queue.clear()
active_mask = (jnp.arange(batch_size) % 2) == 0
queue = queue.enqueue(batch_points, valid=active_mask)
print(
    f"After masked enqueue: input={batch_size}, active={int(jnp.sum(active_mask))}, "
    f"live_size={int(queue.size)}, capacity={queue.max_size}"
)
```

## Single-item and partial-read checks (API behavior)

Single-item operations and short tails illustrate API return shapes and default-padded reads rather than GPU workload throughput:

```python
from typing import Annotated

import jax
import jax.numpy as jnp

from xtructure import FieldDescriptor, Queue, Xtructurable


class Point(Xtructurable):
    x: Annotated[jax.Array, FieldDescriptor.scalar(dtype=jnp.uint32)]
    y: Annotated[jax.Array, FieldDescriptor.scalar(dtype=jnp.uint32)]


queue = Queue.build(max_size=128, value_class=Point)
p1 = Point(x=jnp.uint32(1), y=jnp.uint32(2))
queue = queue.enqueue(p1)
single = queue.peek()  # scalar shape () when num_items=1
queue, dequeued_single = queue.dequeue()
print(f"Single-item API: shape={dequeued_single.shape}, x={int(dequeued_single.x)}, remaining={int(queue.size)}")

# Partial tail read: requesting more items than live returns defaults in the tail.
queue = queue.enqueue(Point(x=jnp.array([10, 20], dtype=jnp.uint32), y=jnp.array([1, 2], dtype=jnp.uint32)))
before = int(queue.size)
queue, tail = queue.dequeue(4)
valid = before - int(queue.size)
print(f"Partial tail dequeue: requested=4, valid={valid}, prefix_x={tail.x[:valid].tolist()}, tail_default_x={tail.x[valid:].tolist()}")
```

## Key `Queue` Details

`val_store` is an opaque byte buffer. Its shape depends on capacity and row width
and can change across versions. Use `enqueue`, `dequeue`, `peek`, and indexing
for row access, and rebuild live containers when upgrading.

*   **FIFO Principle**: The first element added to the queue will be the first one to be removed.
*   **Bounded Invariant**: All operations maintain `0 <= head <= tail <= max_size`. Dequeued slots are unavailable until `clear()`. Writes beyond `max_size - tail` are dropped without overwriting live rows; reads beyond `size` return prefix-aligned live items with `value_class.default()` in out-of-range tail slots.
*   **API Style**: The methods (`enqueue`, `dequeue`, `clear`) modify the queue's state and return the modified instance, allowing for a chained, functional-style usage pattern.
*   **Static config fields**: `Queue` is a `@base_dataclass` with `static_fields=("max_size", "value_class")`, so `max_size` is treated as static metadata under JIT. Keep it as a Python `int` (hashable).

*   **`Queue.build(max_size, value_class)`**:
    *   `max_size` (int): The maximum number of elements the queue can hold before `clear()`.
    *   `value_class` (Xtructurable): The class of the data structure to be stored (e.g., `Point`).

*   **`queue.enqueue(items, valid=None)`**:
    *   `items` (Xtructurable): A single item or one-dimensional batch to append.
    *   `valid` (`None | bool[B] | int`): Optional selector. `None` appends all items; a boolean mask selects rows in input order; a scalar integer appends a prefix clipped to the batch length.
    *   Drops rows that exceed `max_size - tail` and leaves live rows intact. Callers that need the written count can compute `(new_queue.tail - old_queue.tail).astype(jnp.int32)`.
    *   Returns the updated `Queue` instance.

*   **`queue.dequeue(num_items=1)`**:
    *   `num_items` (int): Maximum number of items to remove from the front of the queue.
    *   Advances `head` by `min(size, num_items)` (never past `tail`). Live items are prefix-aligned and out-of-range tail slots contain `value_class.default()`.
    *   Returns `(updated_queue, dequeued_items)`.

*   **`queue.peek(num_items=1)`**:
    *   `num_items` (int): Maximum number of front items to view without modifying the queue.
    *   Live items are prefix-aligned and out-of-range tail slots contain `value_class.default()`.

*   **`queue[idx]`**:
    *   Returns the logical item at `idx` (0-based from `head`; negative indices wrap relative to `size`). Out-of-range indices return `value_class.default()`.

*   **`queue.clear()`**:
    *   Resets `head` and `tail` to 0 in `O(1)`. Returns the updated `Queue` instance.
