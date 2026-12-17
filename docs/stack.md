# `Stack` Usage

A JAX-compatible bounded batched Stack data structure, designed for LIFO (Last-In, First-Out) operations. It is optimized for parallel execution on hardware like GPUs.

Define data classes by inheriting from `Xtructurable`.

```python
import jax
import jax.numpy as jnp
from xtructure import Stack, FieldDescriptor, Xtructurable


# Define a data structure to store in the stack
class Point(Xtructurable):
    x: FieldDescriptor.scalar(dtype=jnp.uint32)
    y: FieldDescriptor.scalar(dtype=jnp.uint32)


# 1. Build the Stack
#    Stack.build(max_size, value_class)
stack = Stack.build(max_size=1000, value_class=Point)

# 2. Push a single item
p1 = Point(x=jnp.array(1, dtype=jnp.uint32), y=jnp.array(2, dtype=jnp.uint32))
stack = stack.push(p1)
print(f"Stack size after pushing one item: {stack.size}")

# 3. Push a batch of items
batch_points = Point(x=jnp.arange(10, dtype=jnp.uint32), y=jnp.arange(10, 20, dtype=jnp.uint32))
stack = stack.push(batch_points)
print(f"Stack size after pushing a batch: {stack.size}")

# 4. Peek at the top item
#    Does not modify the stack
peeked_item = stack.peek()
print("Peeked item:", peeked_item)
assert stack.size == 11  # Unchanged

# 5. Pop a batch of items
#    Removes the top 5 items from the stack
stack, popped_items = stack.pop(5)
print(f"Stack size after popping 5 items: {stack.size}")
print("Popped items (y-values):", popped_items.y)

# 6. Pop a single item
stack, popped_item = stack.pop()
print(f"Stack size after popping one item: {stack.size}")
print("Popped item:", popped_item)

# 7. Clear the stack
stack = stack.clear()
print(f"Stack size after clearing: {stack.size}")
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
