# `xtructure_numpy` (`xnp`) Operations

The `xtructure_numpy` module provides JAX-compatible operations for working with `Xtructurable` instances, offering array-like operations that work seamlessly with structured data.

Define data classes by inheriting from `Xtructurable`.

```python
import jax
import jax.numpy as jnp
from xtructure import FieldDescriptor, Xtructurable

# New import path available:
from xtructure import numpy as xnp

# Or the traditional way:
from xtructure import xtructure_numpy as xnp

# NumPy / jax.numpy mirrors:
#   concat, concatenate (same function), pad, stack, reshape, ravel, flatten,
#   where, take, take_along_axis, tile, transpose, swapaxes,
#   expand_dims, squeeze, repeat, split, zeros_like, ones_like, full_like
# Xtructure extensions (no direct numpy / jax.numpy counterpart):
#   where_no_broadcast, unique_mask, update_on_condition,
#   compact, sort_by_key, topk,
#   segment_sum, segment_min, segment_max, segmented_scan, segmented_sort


# Define example data structures
class SimpleData(Xtructurable):
    id: FieldDescriptor.scalar(dtype=jnp.uint32)
    value: FieldDescriptor.scalar(dtype=jnp.float32)


class VectorData(Xtructurable):
    position: FieldDescriptor.tensor(dtype=jnp.float32, shape=(3,))
    velocity: FieldDescriptor.tensor(dtype=jnp.float32, shape=(3,))


# 1. Concatenate dataclasses
data1 = SimpleData.default()
data1 = data1.replace(id=jnp.array(1), value=jnp.array(1.0))
data2 = SimpleData.default()
data2 = data2.replace(id=jnp.array(2), value=jnp.array(2.0))
data3 = SimpleData.default()
data3 = data3.replace(id=jnp.array(3), value=jnp.array(3.0))

# Concatenate single dataclasses into a batch
result = xnp.concatenate([data1, data2, data3])
print(f"Concatenated batch shape: {result.shape}")  # (3,)
print(f"IDs: {result.id}")  # [1, 2, 3]

# 2. Stack dataclasses
stacked = xnp.stack([data1, data2])
print(f"Stacked batch shape: {stacked.shape}")  # (2,)

# 3. Pad dataclasses with specified padding
padded = xnp.pad(result, (0, 2))
print(f"Padded batch shape: {padded.shape}")  # (5,)

# 4. Conditional selection with where
condition = jnp.array([True, False, True])
selected = xnp.where(condition, result[:3], -1)
print(f"Where result IDs: {selected.id}")  # [1, -1, 3]

# 5. Unique mask for filtering duplicates
data_with_dupes = SimpleData.default(shape=(5,))
data_with_dupes = data_with_dupes.replace(
    id=jnp.array([1, 2, 1, 3, 2]), value=jnp.array([1.0, 2.0, 1.0, 3.0, 2.0])
)
unique_mask = xnp.unique_mask(data_with_dupes)
print(f"Unique mask: {unique_mask}")  # [True, True, False, True, False]

# 6. Take elements from specific indices
data = SimpleData.default(shape=(10,))
data = data.replace(id=jnp.arange(10), value=jnp.arange(10, dtype=jnp.float32))
taken = xnp.take(data, jnp.array([0, 2, 4, 6, 8]))
print(f"Taken IDs: {taken.id}")  # [0, 2, 4, 6, 8]

# 7. Tile dataclasses (repeat data)
tiled = xnp.tile(data1, 3)
print(f"Tiled batch shape: {tiled.shape}")  # (3,)

# 8. Update values conditionally with "first True wins" semantics
original = jnp.zeros(5)
indices = jnp.array([0, 2, 0])  # Note: index 0 appears twice
condition = jnp.array([True, True, True])
values = jnp.array([1.0, 2.0, 3.0])  # First True wins for duplicate index 0
result_array = xnp.update_on_condition(original, indices, condition, values)
print(f"Conditional update result: {result_array}")  # [1.0, 0.0, 2.0, 0.0, 0.0]

# 9. Advanced padding with different modes
data = SimpleData.default(shape=(3,))
data = data.replace(id=jnp.array([1, 2, 3]), value=jnp.array([1.0, 2.0, 3.0]))

# Constant padding (default)
padded_const = xnp.pad(data, (0, 2), constant_values=99)

# Edge padding (repeat edge values)
padded_edge = xnp.pad(data, (0, 2), mode="edge")

# 10. Reshape, flatten, transpose, and swapaxes
batched_data = SimpleData.default(shape=(6,))
reshaped = xnp.reshape(batched_data, (2, 3))
transposed = xnp.transpose(reshaped)  # (3, 2)
swapped = xnp.swapaxes(reshaped, 0, 1)  # (3, 2)
flattened = xnp.flatten(reshaped)

# 11. Take along axis
data = VectorData.default((3, 4))
indices = jnp.zeros((3, 1), dtype=jnp.int32)
taken_along = xnp.take_along_axis(data, indices, axis=1)
print(f"Take along axis shape: {taken_along.shape}")  # (3, 1)

# 12. Expand dims and Squeeze
expanded = xnp.expand_dims(reshaped, axis=0)  # (1, 2, 3)
squeezed = xnp.squeeze(expanded)  # (2, 3)

# 13. Split
splits = xnp.split(batched_data, 2)  # list of 2 dataclasses each with shape (3,)
```

## NumPy / jax.numpy Mirrors

Operations in this section follow standard `numpy` / `jax.numpy` metaphors and semantics, adapted to operate field-wise over `Xtructurable` dataclasses.

### **`xnp.concatenate(dataclasses, axis=0)` / `xnp.concat(dataclasses, axis=0)`**
*   Concatenates a list of dataclasses along the specified axis (`concatenate` and `concat` are aliases).
*   **Input**: List of `Xtructurable` instances. All must be of the same type and structured type.
*   **Parameters**:
    *   `dataclasses`: List of dataclass instances to concatenate.
    *   `axis`: Axis along which to concatenate (default: 0).
*   **Output**: A single batched dataclass with `structured_type.name == "BATCHED"`.
*   **Behavior**:
    *   Single dataclasses: Converted to batched (size 1) then concatenated.
    *   Batched dataclasses: Concatenated directly along specified axis.
    *   Validates batch shape compatibility (all dimensions except concat axis must match).
*   **Error**: Raises `ValueError` for empty lists, mixed types, or incompatible structures.

### **`xnp.stack(dataclasses_list, axis=0)`**
*   Stacks dataclasses along a new dimension.
*   **Input**: List of `Xtructurable` instances with compatible batch shapes.
*   **Parameters**:
    *   `axis` (int): The axis along which to stack. Default is 0.
*   **Output**: A batched dataclass with an additional dimension.
*   **Error**: Raises `ValueError` for empty lists or incompatible batch shapes.

### **`xnp.pad(dataclass, pad_width, mode='constant', **kwargs)`**
*   Pads a dataclass with specified padding widths, following jnp.pad interface.
*   **Input**: An `Xtructurable` instance.
*   **Parameters**:
    *   `pad_width`: Padding width specification following jnp.pad convention:
        - int: Same padding (before, after) for all axes
        - sequence of int: Padding for each axis (before, after)
        - sequence of pairs: (before, after) padding for each axis
    *   `mode`: Padding mode (default: 'constant'). Supports all `jnp.pad` modes: 'constant', 'edge', 'linear_ramp', 'maximum', 'mean', 'median', 'minimum', 'reflect', 'symmetric', 'wrap'.
    *   `**kwargs`: Additional arguments passed to `jnp.pad` (e.g., `constant_values` for 'constant' mode).
*   **Output**: Padded dataclass instance.
*   **Behavior**:
    *   For single dataclasses: Creates batched version by applying padding to create new batch dimension.
    *   For batched dataclasses: Uses an optimized constant-padding path when possible; otherwise applies `jnp.pad` field-wise.
    *   Automatically detects optimal padding strategy based on parameters.
*   **Error**: Raises `ValueError` if pad_width is incompatible with dataclass structure.

### **`xnp.where(condition, x, y)`**
*   Conditional selection for dataclasses, similar to `jnp.where`.
*   **Input**:
    *   `condition`: Boolean array or scalar.
    *   `x`: `Xtructurable` instance.
    *   `y`: `Xtructurable` instance or scalar/array.
*   **Output**: Dataclass with values selected based on condition.
*   **Behavior**:
    *   Element-wise selection where `condition` is `True` → `x`, `False` → `y`.
    *   Automatically detects if `y` is a dataclass (multiple tree leaves or has `__dataclass_fields__`) or scalar.
    *   If `y` is a dataclass: applies `jnp.where` field-wise between `x` and `y`.
    *   If `y` is a scalar: applies `jnp.where` between each field of `x` and the scalar `y`.

### **`xnp.take(dataclass_instance, indices, axis=0)`**
*   Takes elements from a dataclass along the specified axis, similar to `jnp.take`.
*   **Input**:
    *   `dataclass_instance`: The dataclass instance to take elements from.
    *   `indices`: Array of indices to take.
    *   `axis`: Axis along which to take elements (default: 0).
*   **Output**: A new dataclass instance with elements taken from the specified indices.
*   **Behavior**:
    *   Applies `jnp.take` to each field of the dataclass.
    *   Maintains the structure and field relationships of the original dataclass.
    *   Works with both single and batched dataclasses.

### **`xnp.take_along_axis(dataclass_instance, indices, axis)`**
*   Takes values from a dataclass along an axis using indices, similar to `jnp.take_along_axis`.
*   **Input**:
    *   `dataclass_instance`: Dataclass to gather values from.
    *   `indices`: Index array broadcastable to the output shape. Must have same rank as the fields.
    *   `axis`: Axis along which values are gathered.
*   **Output**: Dataclass instance with gathered values.
*   **Behavior**:
    *   Applies `jnp.take_along_axis` to each field.
    *   `indices` array must match the field shape except at the specified `axis`.

### **`xnp.tile(dataclass_instance, reps)`**
*   Constructs a new dataclass by repeating an instance the number of times given by `reps`.
*   **Input**:
    *   `dataclass_instance`: The dataclass instance to tile.
    *   `reps`: The number of repetitions of `dataclass_instance` along each axis.
*   **Output**: A new dataclass instance with tiled data.
*   **Behavior**:
    *   Applies `jnp.tile` to each field of the dataclass.
    *   If `reps` is an integer, it is treated as a 1-tuple.
    *   Similar to `jnp.tile` but preserves the dataclass structure.

### **`xnp.reshape(dataclass, new_shape)`**
*   Wrapper for the dataclass `reshape` method.
*   **Input**: `Xtructurable` instance and new batch shape.
*   **Output**: Reshaped dataclass instance.

### **`xnp.flatten(dataclass)`**
*   Wrapper for the dataclass `flatten` method.
*   **Input**: `Xtructurable` instance.
*   **Output**: Flattened dataclass instance with batch dimensions collapsed.

### **`xnp.transpose(dataclass_instance, axes=None)`**
*   Transposes the batch dimensions of a dataclass instance.
*   **Input**:
    *   `dataclass_instance`: The dataclass instance to transpose.
    *   `axes`: Tuple or list of ints, permutation of batch axes. If `None`, reverses batch axes.
*   **Output**: Transposed dataclass instance.
*   **Behavior**:
    *   Applies transpose **only to the batch dimensions** of each field.
    *   Preserves field-specific dimensions (e.g., vector dimensions in a field remain unchanged and non-transposed relative to batch axes).

### **`xnp.swapaxes(dataclass_instance, axis1, axis2)`**
*   Swaps two batch axes of a dataclass instance.
*   **Input**:
    *   `dataclass_instance`: The dataclass instance.
    *   `axis1`: First batch axis to swap.
    *   `axis2`: Second batch axis to swap.
*   **Output**: Dataclass instance with swapped batch axes.
*   **Behavior**:
    *   Applies swap operations **only to the batch dimensions** of each field.
    *   Preserves field-specific dimensions.

### **`xnp.expand_dims(dataclass_instance, axis)`**
*   Inserts a new axis at the specified axis position.
*   **Input**:
    *   `dataclass_instance`: The dataclass instance.
    *   `axis`: Position where new axis is placed.
*   **Output**: Dataclass instance with expanded dimensions.

### **`xnp.squeeze(dataclass_instance, axis=None)`**
*   Removes axes of length one from the dataclass.
*   **Input**:
    *   `dataclass_instance`: The dataclass instance.
    *   `axis`: Selects a subset of the single-dimensional entries in the shape.
*   **Output**: Dataclass instance with squeezed dimensions.

### **`xnp.repeat(dataclass_instance, repeats, axis=None)`**
*   Repeats elements of a dataclass.
*   **Input**:
    *   `dataclass_instance`: The dataclass instance.
    *   `repeats`: The number of repetitions for each element.
    *   `axis`: The axis along which to repeat values.
*   **Output**: Dataclass instance with repeated elements.

### **`xnp.split(dataclass_instance, indices_or_sections, axis=0)`**
*   Splits a dataclass into multiple sub-dataclasses.
*   **Input**:
    *   `dataclass_instance`: The dataclass instance.
    *   `indices_or_sections`: Integer or array of sorted integers indicating split points.
    *   `axis`: The axis along which to split.
*   **Output**: List of sub-dataclasses.

### **`xnp.zeros_like(dataclass_instance)` / `xnp.ones_like(dataclass_instance)` / `xnp.full_like(dataclass_instance, fill_value)`**
*   Creates a new dataclass with the same structure and shape, filled with zeros, ones, or a specific value.
*   **Input**:
    *   `dataclass_instance`: The prototype dataclass instance.
    *   `fill_value` (for full_like): The value to fill with.
*   **Output**: New initialized dataclass instance.

## Xtructure Accelerator Extensions

Operations in this section have no direct `numpy` or `jax.numpy` counterpart. They expose static-shape, accelerator-friendly primitives over `Xtructurable` dataclasses, standard JAX arrays, and arbitrary multi-payload PyTrees (treating `Xtructurable` instances as atomic leaves and passing `None` leaves through unchanged).

### **`xnp.where_no_broadcast(condition, x, y)`**
*   Strict variant of `where` (no direct `numpy`/`jax.numpy` counterpart) that forbids implicit shape broadcasting and implicit dtype promotion.
*   `x` and `y` must share identical PyTree structures, matching dataclass types, matching `None` positions, and exact per-leaf shapes and dtypes (`ArrayLike`, `Xtructurable`, or mixed nested PyTrees).
*   `condition` may be a single boolean array matching every leaf shape or a matching-structure `condition` PyTree (allowing heterogeneous-shape masks per leaf without broadcasting); raises `TypeError` on structure mismatch or `ValueError` on shape/dtype mismatch.

### **`xnp.unique_mask(val, key=None, filled=None, key_fn=None, batch_len=None, return_index=False, return_inverse=False, *, exact=False)`**
*   Selects one active row per group with a fixed output shape under `jax.jit`.
*   **Input**: An array, a batched `Xtructurable`, or a nested PyTree of these. All leaves must have the same leading dimension `N`. Scalar leaves and empty trees are invalid.
*   **Parameters**:
    *   `key`: Optional length-`N` cost vector. The lowest cost wins. Ties and groups without a cost use the first active occurrence.
    *   `filled`: Optional length-`N` boolean vector. Inactive rows cannot win or split a group.
    *   `key_fn`: Optional per-row projection applied via `jax.vmap`. By default, all leaves contribute to the key. For non-`uint32` projections with `exact=False`, `jnp.unique` supplies the group IDs. Floating-point projections are grouped by their canonical unsigned bits to preserve subnormals. All paths use the same priority and masking rules.
    *   `batch_len`: Optional explicit `N`. It must agree with every leaf.
    *   `exact`: A static flag. Packed rows up to four `uint32` lanes (two with JAX x64 enabled) are sorted directly. Wider rows use a 128-bit hash by default. With `exact=True`, a 64-bit prefilter reduces sort workspace, then adjacent rows in each run are checked against every packed lane. Unequal keys split into distinct groups even if the hashes collide.
    *   `return_index`: Include representative indices padded with `N`. Omit this when only the mask or inverse is needed to avoid index compaction.
    *   `return_inverse`: Include a group number per input row. Inactive rows receive `-1` and `indices[inverse[i]]` selects the representative of active row `i`.
*   **Encoding**: Each leaf uses the Value Uint32 Encoding with independent per-row padding. Floating-point `-0.0` and `+0.0` form one key. All other bits, including NaN payloads, are retained in packed keys.
*   **Output**: A length-`N` boolean mask, followed by any requested arrays in index, inverse order. A batch of length zero returns empty arrays. Rows with zero lanes all share one key.
*   **Error**: Raises `ValueError` on missing or inconsistent batch axes and invalid cost or mask shapes.

```python
import jax.numpy as jnp
import xtructure.numpy as xnp

states = jnp.array([[1, 2], [1, 2], [1, 2]], dtype=jnp.uint8)
actions = jnp.array([0, 1, 0])
mask, indices, inverse = xnp.unique_mask(
    (states, actions),
    key=jnp.array([4, 2, 1]),
    exact=True,
    return_index=True,
    return_inverse=True,
)
# indices[inverse] is [2, 1, 2]. Row 2 beats row 0 on cost.
```

### **`xnp.update_on_condition(dataclass_instance, indices, condition, values_to_set, *, unique_indices=False)`**
*   Xtructure extension (unlike raw `arr.at[indices].set(...)`, masks writes by `condition` and guarantees deterministic "first True wins" resolution on colliding indices).
*   Resolves the winning indices once per call across every field/leaf of an `Xtructurable`, array, or multi-payload PyTree sharing leading batch shape along `indices` (instead of recomputing duplicate resolution per leaf).
*   **Input**:
    *   `dataclass_instance`: Dataclass, array, or mixed PyTree payload (with optional `None` passthrough leaves) whose non-`None` leaves share the leading batch dimensions indexed by `indices`.
    *   `indices`: Indices where updates should be applied (1D array or tuple for advanced indexing).
    *   `condition`: Boolean array indicating which updates should be applied.
    *   `values_to_set`: Values to set when `condition` is `True` (a matching-structure PyTree of compatible dataclasses/arrays/scalars/`None`, or a single scalar/array broadcast to every non-`None` leaf).
    *   `unique_indices`: Optional caller promise that active indices are unique, enabling a single masked scatter.

### **`xnp.compact(data, mask, *, size=None, fill_value=None)`**
*   Xtructure extension (unlike `np.compress` or boolean indexing, returns `(compacted, count)` with a static JIT-safe output length `size or len(data)` padded at the tail).
*   Accepts an `Xtructurable` dataclass, an array, or a multi-payload PyTree mixing both, computing `(dst, count)` once and preserving the relative order of entries where `mask` is `True` along axis 0 (`count = min(sum(mask), out_size)`).
*   Tail entries are filled with `data.default()` (or explicit `SINGLE` `fill_value`) for `Xtructurable`, `fill_value` (default `0`) for arrays, or a matching `fill_value` PyTree (with `None` leaves selecting per-leaf defaults).

### **`xnp.sort_by_key(keys, data, *, axis=0, descending=False, stable=True)`**
*   Xtructure extension (generalizes `jax.lax.sort_key_val` across multi-leaf `Xtructurable` dataclasses, arrays, multi-axis batches, and multi-payload PyTrees).
*   Runs a single `jax.lax.sort` pass to obtain `(sorted_keys, perm)` directly without re-gathering keys (with negative `axis` normalized against batch `ndim`), then gathers every leaf once.

### **`xnp.topk(keys, data, k, *, axis=-1, largest=True)`**
*   Xtructure extension (generalizes `jax.lax.top_k` across multi-leaf `Xtructurable` dataclasses, arrays, and multi-payload PyTrees).
*   Extracts top-`k` indices once along the batch `axis` (handling `largest=False` via overflow-free `DTypeKind` order reversal on `int`/`uint`/`bool`/`float`) and gathers exact values from `keys` and every leaf of `data`.

### **`xnp.segment_sum` / `xnp.segment_min` / `xnp.segment_max(data, segment_ids, num_segments, ...)`**
*   Xtructure extension (built on `jax.ops.segment_sum`, `jax.ops.segment_min`, and `jax.ops.segment_max`; no direct `numpy` counterpart).
*   Validates `segment_ids` once and applies segmented reductions leaf-wise across an `Xtructurable` dataclass, array, or multi-payload PyTree, dropping out-of-bounds sentinel `segment_ids` (`< 0` or `>= num_segments`) and filling empty segments with each op's standard identity.

### **`xnp.segmented_scan(data, segment_ids, fn, *, reverse=False)`**
*   Xtructure extension (built on `jax.lax.associative_scan`; no direct `numpy` counterpart).
*   Validates 1D batch alignment across every leaf and runs an `O(log N)` parallel prefix scan using a Blelloch head-flag associative wrapper over `Xtructurable`, array, or mixed PyTree payloads so `fn` resets at segment boundaries without cross-segment bleed, supporting both `reverse=False` and `reverse=True`.

### **`xnp.segmented_sort(keys, data, segment_ids, *, descending=False, stable=True)`**
*   Xtructure extension (built on 2-key `jax.lax.sort`; no direct `numpy` counterpart).
*   Computes one lexicographic `(segment_ids, keys)` permutation along axis 0 and gathers all `data` leaves (across an `Xtructurable`, array, or multi-payload PyTree) once, keeping segments strictly separated and supporting overflow-safe descending keys.

## Import Options

You can import the xtructure_numpy functionality in several ways:

```python
# New recommended import path:
from xtructure import numpy as xnp

# Traditional import path:
from xtructure import xtructure_numpy as xnp

# Direct import:
import xtructure.xtructure_numpy as xnp
```

## Usage Patterns

### **Filtering and Deduplication**
```python
# Remove duplicates using unique_mask
data = SimpleData.default(shape=(100,))
# ... populate data ...
costs = jnp.array([...])  # Lower costs preferred
unique_mask = xnp.unique_mask(data, key=costs)
filtered_data = xnp.where(unique_mask, data, SimpleData.default())
```

### **Batching Operations**
```python
# Combine multiple single dataclasses
singles = [SimpleData.default() for _ in range(10)]
# ... populate singles ...
batched = xnp.concatenate(singles)

# Pad to fixed size for uniform batching
padded_batched = xnp.pad(batched, (0, 6))  # Assuming batched has size 10
```

### **Conditional Processing**
```python
# Process data conditionally
condition = data.value > threshold
processed = xnp.where(condition, expensive_operation(data), data)
```

### **Selective Element Access**
```python
# Take specific elements from a dataset
important_indices = jnp.array([0, 5, 10, 15])
important_data = xnp.take(dataset, important_indices)
```

### **Conditional Updates**
```python
# Update specific elements based on conditions
indices = jnp.array([1, 3, 5])
condition = jnp.array([True, False, True])
new_values = MyData.default(shape=(3,))
updated_data = xnp.update_on_condition(data, indices, condition, new_values)
```

## Technical Notes

**JAX Compatibility**: All `xnp` operations maintain JAX compatibility and support JIT compilation, making them suitable for high-performance GPU computing scenarios.

**Implementation Details**:
- `unique_mask` uses hash-based grouping with segmented operations for efficient duplicate detection.
- `update_on_condition` resolves duplicate writes in input order. For sparse unsigned row indices it stably sorts the update batch, keeping temporary storage proportional to the number of updates.
- `pad` automatically chooses the optimal padding strategy based on input parameters.
- `where` automatically detects dataclass vs scalar arguments for appropriate field-wise operations.

- `take` applies `jnp.take` to each field while maintaining dataclass structure.
