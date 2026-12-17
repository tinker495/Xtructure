# `Queue` Usage

A JAX-compatible bounded batched Queue data structure, designed for FIFO (First-In, First-Out) operations. It is optimized for parallel execution on hardware like GPUs.

Define data classes by inheriting from `Xtructurable`.

```python
import jax
import jax.numpy as jnp
from xtructure import Queue, FieldDescriptor, Xtructurable


# Define a data structure to store in the queue
class Point(Xtructurable):
    x: FieldDescriptor.scalar(dtype=jnp.uint32)
    y: FieldDescriptor.scalar(dtype=jnp.uint32)


# 1. Build the Queue
#    Queue.build(max_size, value_class)
queue = Queue.build(max_size=1000, value_class=Point)

# 2. Enqueue a single item
p1 = Point(x=jnp.array(1, dtype=jnp.uint32), y=jnp.array(2, dtype=jnp.uint32))
queue = queue.enqueue(p1)
print(f"Queue size after enqueuing one item: {queue.size}")
print(f"Queue head: {queue.head}, Queue tail: {queue.tail}")


# 3. Enqueue a batch of items
batch_points = Point(x=jnp.arange(10, dtype=jnp.uint32), y=jnp.arange(10, 20, dtype=jnp.uint32))
queue = queue.enqueue(batch_points)
print(f"Queue size after enqueuing a batch: {queue.size}")
print(f"Queue head: {queue.head}, Queue tail: {queue.tail}")

# 4. Peek at the front item
#    Does not modify the queue
peeked_item = queue.peek()
print("Peeked item:", peeked_item)
assert queue.size == 11  # Unchanged

# 5. Dequeue a batch of items
#    Removes the first 5 items from the queue
queue, dequeued_items = queue.dequeue(5)
print(f"Queue size after dequeuing 5 items: {queue.size}")
print(f"Queue head: {queue.head}, Queue tail: {queue.tail}")
print("Dequeued items (x-values):", dequeued_items.x)

# 6. Dequeue a single item
queue, dequeued_item = queue.dequeue()
print(f"Queue size after dequeuing one item: {queue.size}")
print("Dequeued item:", dequeued_item)

# 7. Clear the queue
queue = queue.clear()
print(f"Queue size after clearing: {queue.size}")
print(f"Queue head: {queue.head}, Queue tail: {queue.tail}")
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
