# `Stack` Usage

A JAX-compatible bounded batched Stack data structure for LIFO (Last-In, First-Out) operations, backed by a single packed byte buffer on GPU and TPU.

GPU workload validation starts at `1,024` input items per batched operation (standard sweep: `1,024`, `4,096`, `16,384`; see [`xtructure_benchmarks/README.md`](https://github.com/tinker495/Xtructure/blob/main/xtructure_benchmarks/README.md)). Choosing `max_size % 128 == 0` aligns packed row groups on GPU/TPU. Both conventions are performance guidelines; the public API also supports single-item and partial-batch calls.

## Batched GPU example

```python
from typing import Annotated

import jax
import jax.numpy as jnp

from xtructure import FieldDescriptor, Stack, Xtructurable


class Point(Xtructurable):
    x: Annotated[jax.Array, FieldDescriptor.scalar(dtype=jnp.uint32)]
    y: Annotated[jax.Array, FieldDescriptor.scalar(dtype=jnp.uint32)]


# 1. Build the Stack: distinguish input batch_size from storage capacity.
batch_size = 1024
capacity = 2 * batch_size
stack = Stack.build(max_size=capacity, value_class=Point)

# 2. Push a full GPU batch of 1,024 items.
batch_points = Point(
    x=jnp.arange(batch_size, dtype=jnp.uint32),
    y=jnp.arange(batch_size, 2 * batch_size, dtype=jnp.uint32),
)
stack = stack.push(batch_points)
print(
    f"After push: input={batch_size}, active={batch_size}, "
    f"live_size={int(stack.size)}, capacity={stack.max_size}"
)

# 3. Peek at the top batch without modifying the stack.
peeked = stack.peek(batch_size)
assert int(stack.size) == batch_size

# 4. Pop the top batch and confirm LIFO endpoints without printing all 1,024 rows.
before_size = int(stack.size)
stack, popped = stack.pop(batch_size)
valid_popped = before_size - int(stack.size)
assert bool(jnp.array_equal(peeked.x, popped.x))
print(
    f"After pop: requested={batch_size}, valid_popped={valid_popped}, "
    f"first_x={int(popped.x[0])}, last_x={int(popped.x[valid_popped - 1])}, "
    f"remaining={int(stack.size)}"
)

# 5. Masked push: input width (1,024) stays fixed while active count is half.
active_mask = (jnp.arange(batch_size) % 2) == 0
stack = stack.push(batch_points, valid=active_mask)
print(
    f"After masked push: input={batch_size}, active={int(jnp.sum(active_mask))}, "
    f"live_size={int(stack.size)}, capacity={stack.max_size}"
)
stack = stack.clear()
```

## Single-item and partial-read checks (API behavior)

Single-item operations and short tails illustrate API return shapes and default-padded reads rather than GPU workload throughput:

```python
from typing import Annotated

import jax
import jax.numpy as jnp

from xtructure import FieldDescriptor, Stack, Xtructurable


class Point(Xtructurable):
    x: Annotated[jax.Array, FieldDescriptor.scalar(dtype=jnp.uint32)]
    y: Annotated[jax.Array, FieldDescriptor.scalar(dtype=jnp.uint32)]


stack = Stack.build(max_size=128, value_class=Point)
p1 = Point(x=jnp.uint32(1), y=jnp.uint32(2))
stack = stack.push(p1)
single = stack.peek()  # scalar shape () when num_items=1
stack, popped_single = stack.pop()
print(f"Single-item API: shape={popped_single.shape}, x={int(popped_single.x)}, remaining={int(stack.size)}")

# Partial tail read: requesting more items than live returns defaults in the tail.
stack = stack.push(Point(x=jnp.array([10, 20], dtype=jnp.uint32), y=jnp.array([1, 2], dtype=jnp.uint32)))
before = int(stack.size)
stack, tail = stack.pop(4)
valid = before - int(stack.size)
print(f"Partial tail pop: requested=4, valid={valid}, prefix_x={tail.x[:valid].tolist()}, tail_default_x={tail.x[valid:].tolist()}")
```

## Key `Stack` Details

`val_store` is an opaque byte buffer. Its shape depends on capacity and row width
and can change across versions. Use `push`, `pop`, `peek`, and indexing for row
access, and rebuild live containers when upgrading.

*   **LIFO Principle**: The last element added to the stack will be the first one to be removed.
*   **Bounded Invariant**: All operations maintain `0 <= size <= max_size`. Writes beyond `max_size - size` are dropped without overwriting live rows; reads beyond `size` never underflow `size` and return prefix-aligned live items with `value_class.default()` in out-of-range tail slots.
*   **API Style**: The methods (`push`, `pop`, `clear`) modify the stack's state and return the modified instance, allowing for a chained, functional-style usage pattern.
*   **Static config fields**: `Stack` is a `@base_dataclass` with `static_fields=("max_size", "value_class")`, so `max_size` is treated as static metadata under JIT. Keep it as a Python `int` (hashable).

*   **`Stack.build(max_size, value_class)`**:
    *   `max_size` (int): The maximum number of elements the stack can hold.
    *   `value_class` (Xtructurable): The class of values to be stored in the stack.

*   **`stack.push(items, valid=None)`**:
    *   `items` (Xtructurable): A single item or one-dimensional batch to push onto the stack.
    *   `valid` (`None | bool[B] | int`): Optional selector. `None` pushes all items; a boolean mask selects rows in input order; a scalar integer pushes a prefix clipped to the batch length.
    *   Drops rows that exceed `max_size - size` and leaves live rows intact. Callers that need the written count can compute `(new_stack.size - old_stack.size).astype(jnp.int32)`.
    *   Returns the updated `Stack` instance.

*   **`stack.pop(num_items=1)`**:
    *   `num_items` (int): Maximum number of items to pop from the top of the stack.
    *   Decrements `size` by `min(size, num_items)` (never underflowing below 0). Live items are prefix-aligned in ascending stack order and out-of-range tail slots contain `value_class.default()`.
    *   Returns `(updated_stack, popped_items)`.

*   **`stack.peek(num_items=1)`**:
    *   `num_items` (int): Maximum number of top items to view without modifying the stack.
    *   Live items are prefix-aligned in ascending stack order and out-of-range tail slots contain `value_class.default()`.

*   **`stack[idx]`**:
    *   Returns the logical item at `idx` (0-based from bottom; negative indices wrap relative to `size`). Out-of-range indices return `value_class.default()`.

*   **`stack.clear()`**:
    *   Resets `size` to 0 in `O(1)`. Returns the updated `Stack` instance.
