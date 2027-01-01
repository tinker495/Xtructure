# HashTable

`HashTable.build(dataclass, seed, capacity, bucket_size=8, hash_size_multiplier=2, max_probes=None)`
accepts an `Xtructurable` class, a `jax.ShapeDtypeStruct` for one array key,
or a non-empty PyTree combining both. A specification describes **one key**.
For parallel operations add one leading batch axis of the same length to every leaf.
Match the structure, dtypes and per-item shapes on every call. A key needs
at least one array leaf. Keep JAX x64 mode enabled while building and using
a table with 64-bit keys.

GPU workload validation starts at `1,024` input keys per batched operation (standard sweep: `1,024`, `4,096`, `16,384`; see [`xtructure_benchmarks/README.md`](https://github.com/tinker495/Xtructure/blob/main/xtructure_benchmarks/README.md)). Report the input batch size, active count after masking, and live stored keys separately from storage capacity (`capacity` and `table.shape`). Single-item `lookup`/`insert` calls check API semantics rather than GPU workload throughput; the public API still accepts any valid batch length.

## Keys and slots

```python
from typing import Annotated

import jax
import jax.numpy as jnp

from xtructure import FieldDescriptor, HashTable, Xtructurable


class Level(Xtructurable):
    value: Annotated[jax.Array, FieldDescriptor.scalar(dtype=jnp.uint8)]


batch_size = 1024
capacity = 2 * batch_size
point = jax.ShapeDtypeStruct((2,), jnp.int32)
by_level = HashTable.build(Level, seed=7, capacity=capacity)
by_point = HashTable.build(point, seed=7, capacity=capacity)
table = HashTable.build({"level": Level, "point": point}, seed=7, capacity=capacity)

states = {
    "level": Level(value=jnp.zeros(batch_size, dtype=jnp.uint8)),
    "point": jnp.arange(2 * batch_size, dtype=jnp.int32).reshape(batch_size, 2),
}
active = jnp.ones((batch_size,), dtype=jnp.bool_)
_, found_before, probe = table.lookup_parallel_with_probe(states, filled=active)
table, inserted, present, idx = table.parallel_insert(states, filled=active, probe=probe)
print(
    f"HashTable: input={batch_size}, active={int(jnp.sum(active))}, "
    f"inserted={int(jnp.sum(inserted))}, present={int(jnp.sum(present))}, "
    f"live_size={int(table.size)}, capacity={capacity}, slot_shape={table.shape}"
)
print(f"Gathered batch shape: {table[idx]['point'].shape}")  # (1024, 2)

# Single-item lookup and insert (API behavior check, not a GPU workload)
key = jax.tree.map(lambda leaf: leaf[0], states)
slot, found = table.lookup(key)
if found:
    print(f"Single-item lookup: point={table[slot]['point'].tolist()}")  # [0, 1]
table, inserted_again, _ = table.insert(key)
print(f"Single-item duplicate insert: inserted={bool(inserted_again)}")  # False
```

- `capacity` is the requested number of keys. The table rounds the target
  bucket count up to a power of two and uses double hashing to probe full buckets.
  The default `bucket_size` is 8 and the allowed range is 1 through 255.
  When `max_probes` is omitted, each operation probes at most
  `min(bucket_count, 128) * bucket_size` slots (at most 128 buckets) so
  saturated tables terminate in bounded time; pass an explicit `max_probes`
  if a full-table scan is required.
- `table.shape` is the flat slot geometry `((bucket_count + 1) * bucket_size,)`,
  including the padding bucket. It stays fixed as entries are inserted and
  excludes all key dimensions. Use it to allocate arrays indexed by slot.
- `table.size` counts live keys. Insertion returns a new table.
  Read a single key or a device batch with `table[idx]` using a `HashIdx`.
  For a host sequence of known slot IDs, `table.read_slots(ids)` returns a
  tuple of keys in the requested order, preserving repeated slots. It raises
  `IndexError` for an ID outside `[0, table.shape[0])`.

## Parallel operations

`lookup_parallel(inputs, filled=True)` returns indices and a boolean found
mask. It probes each distinct active key once and restores the result to
each active duplicate. `lookup_parallel_with_probe` also returns a probe
that can be reused with the same table and input batch.

`parallel_insert(inputs, filled=None, probe=None)` returns
the updated table, an inserted mask, a present mask, and slot indices.
A boolean `filled` vector selects active rows. By default all rows are active.
The first active row wins among duplicates. To keep the cheapest row instead,
select it before insertion:

```python
from xtructure import numpy as xnp

unique = xnp.unique_mask(states, costs, active)
table, inserted, present, idx = table.parallel_insert(states, unique, assume_unique=True)
```

Rows cleared by this mask do not receive the index of their representative.

Only representatives set the masks. The inserted mask marks new entries
and the present mask also includes entries already in the table. Active
duplicates receive their representative's index. Capacity or probe exhaustion
leaves both masks false for an unplaced key and its index is invalid.
Use `assume_unique=True` only when active keys are already unique.

### Reusing resolved slots

`resolve_parallel` saves the probe walk as well as the hash pass.
Select unique rows from those active at lookup, on the same immutable
table snapshot. When slicing or permuting states, apply the same operation
to all slot leaves with `jax.tree.map`. Resolve again after modifying the table.

```python
active = jnp.ones(batch_size, dtype=jnp.bool_)
_, found, slots = table.resolve_parallel(states, active)
updated, inserted, present, idx = table.parallel_insert_resolved(states, slots, active)
print(f"Resolved insert: active={int(active.sum())}, present={int(present.sum())}")  # 1024
```

## Floating-point keys

The byte and `uint32ed` encodings map `-0.0` to `+0.0` by inspecting the
unsigned bit pattern. This preserves subnormal bits even on hardware that
flushes floating-point comparisons to zero.

Lookup checks key equality after a fingerprint match. A key containing a
NaN always misses because `NaN != NaN`, including immediately after insertion.
For speed, `parallel_insert` groups rows by their encoded `uint32ed` bits
within one batch. Equal NaN payloads in otherwise identical keys share one
representative, and different payloads stay separate. A later call can insert
the same NaN key again.
