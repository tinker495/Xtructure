# HashTable

`HashTable.build(dataclass, seed, capacity, bucket_size=8, hash_size_multiplier=2, max_probes=None)`
accepts an `Xtructurable` class, a `jax.ShapeDtypeStruct` for one array key,
or a non-empty PyTree combining both. A specification describes **one key**.
For parallel operations add one leading batch axis of the same length to every leaf.
Match the structure, dtypes and per-item shapes on every call. A key needs
at least one array leaf. Keep JAX x64 mode enabled while building and using
a table with 64-bit keys.

## Keys and slots

```python
from typing import Annotated

import jax
import jax.numpy as jnp

from xtructure import FieldDescriptor, HashTable, Xtructurable


class Level(Xtructurable):
    value: Annotated[jax.Array, FieldDescriptor.scalar(dtype=jnp.uint8)]


n = 1024
point = jax.ShapeDtypeStruct((2,), jnp.int32)
by_level = HashTable.build(Level, seed=7, capacity=n)
by_point = HashTable.build(point, seed=7, capacity=n)
table = HashTable.build({"level": Level, "point": point}, seed=7, capacity=n)

states = {
    "level": Level(value=jnp.zeros(n, dtype=jnp.uint8)),
    "point": jnp.arange(2 * n, dtype=jnp.int32).reshape(n, 2),
}
_, found, probe = table.lookup_parallel_with_probe(states)
table, inserted, present, idx = table.parallel_insert(states, probe=probe)
print(table.shape, int(table.size))  # (2056,) 1024
print(int(inserted.sum()))  # 1024
print(table[idx]["point"].shape)  # (1024, 2)

key = jax.tree.map(lambda leaf: leaf[0], states)
slot, found = table.lookup(key)
if found:
    print(table[slot]["point"].tolist())  # [0, 1]
table, inserted_again, _ = table.insert(key)
print(bool(inserted_again))  # False
```

- `capacity` is the requested number of keys. The table rounds the target
  bucket count up to a power of two and uses double hashing to probe full buckets.
  The default `bucket_size` is 8 and the allowed range is 1 through 255.
- `table.shape` is the flat slot geometry `((bucket_count + 1) * bucket_size,)`,
  including the padding bucket. It stays fixed as entries are inserted and
  excludes all key dimensions. Use it to allocate arrays indexed by slot.
- `table.size` counts live keys. Insertion returns a new table.
  Read a single key or a device batch with `table[idx]` using a `HashIdx`.
  For a host sequence of known slot IDs, `table.read_slots(ids)` returns a
  tuple of keys in the requested order, preserving repeated slots.

## Parallel operations

`lookup_parallel(inputs, filled=True)` returns indices and a boolean found
mask. It probes each distinct active key once and restores the result to
each active duplicate. `lookup_parallel_with_probe` also returns a probe
that can be reused with the same table and input batch.

`parallel_insert(inputs, filled=None, unique_key=None, probe=None)` returns
the updated table, an inserted mask, a present mask, and slot indices.
A boolean `filled` vector selects active rows. By default all rows are active.
The lowest `unique_key` wins among duplicates, with ties going to the first
active row. Integer priorities are compared in their original dtype. Enable
JAX x64 before passing 64-bit priorities, even if the table keys are 32-bit.
Without priorities, the first active row wins.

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
active = jnp.ones(n, dtype=jnp.bool_)
_, found, slots = table.resolve_parallel(states, active)
updated, inserted, present, idx = table.parallel_insert_resolved(states, slots, active)
print(int(present.sum()))  # 1024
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
