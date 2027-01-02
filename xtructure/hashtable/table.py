"""HashTable data container and public API."""

from __future__ import annotations

from collections.abc import Sequence
from functools import partial
from typing import Any

import chex
import jax
import jax.numpy as jnp
import numpy as np

from ..core.dataclass import base_dataclass
from ..core.dtype_facts import SIZE_DTYPE
from ..core.hash import validate_hash_dtype
from ..core.layout import get_type_layout
from ..core.pytree_ops import ArraySpec, ItemSpec, parse_item_spec
from .constants import DEFAULT_MAX_PROBE_BUCKETS
from .hash_utils import _check_probe_matches_inputs, _normalize_batch_mask
from .insert import (
    _empty_insert_result,
    _hashtable_insert_jit,
    _hashtable_parallel_insert_jit,
    _parallel_insert_resolved_jit,
)
from .lookup import (
    _empty_lookup_result,
    _hashtable_getitem_jit,
    _hashtable_lookup_bucket_jit,
    _hashtable_lookup_jit,
    _hashtable_lookup_parallel_jit,
    _hashtable_lookup_parallel_with_probe_jit,
    _read_slot_block,
    _resolve_parallel_jit,
)
from .types import BucketIdx, HashIdx, HashTableProbe, ResolvedHashSlots


@partial(jax.jit, static_argnums=(0, 1, 2, 3, 4, 5, 6))
def _hashtable_build_jit(
    key_spec: ItemSpec,
    seed: int,
    capacity: int,
    bucket_size: int,
    hash_size_multiplier: int,
    max_probes: int | None,
    deterministic: bool,
) -> "HashTable":
    if not (1 <= bucket_size <= 255):
        raise ValueError(f"bucket_size must be in [1, 255], got {bucket_size}")
    dtypes = []
    for spec in key_spec.leaves:
        if isinstance(spec, ArraySpec):
            dtypes.append(spec.dtype)
        else:
            dtypes.extend(jnp.dtype(leaf.declared_dtype) for leaf in get_type_layout(spec).leaves)
    if not dtypes:
        raise ValueError("HashTable.build requires at least one array leaf.")
    for dtype in dtypes:
        validate_hash_dtype(dtype)

    _target_cap = int(hash_size_multiplier * capacity / bucket_size)
    if _target_cap <= 1:
        _capacity = 1
    else:
        _capacity = 1 << (_target_cap - 1).bit_length()

    size = SIZE_DTYPE(0)
    if max_probes is None:
        # Cap default double-hashing probe walks so saturated tables terminate in
        # O(1) buckets instead of scanning the entire table. Small tables still
        # probe every bucket; callers needing full-table scans pass max_probes.
        max_probes = min(_capacity, DEFAULT_MAX_PROBE_BUCKETS) * bucket_size

    shape = ((_capacity + 1) * bucket_size,)
    bucket_fill_levels = jnp.zeros((_capacity + 1,), dtype=SIZE_DTYPE)
    fingerprints = jnp.zeros(shape, dtype=jnp.uint32)
    return HashTable(
        seed=seed,
        capacity=capacity,
        _capacity=_capacity,
        bucket_size=bucket_size,
        size=size,
        table=key_spec.allocate(shape),
        bucket_fill_levels=bucket_fill_levels,
        fingerprints=fingerprints,
        max_probes=int(max_probes),
        key_spec=key_spec,
        _requires_x64=any(dtype.itemsize == 8 for dtype in dtypes),
        deterministic=deterministic,
    )


@base_dataclass(
    frozen=True,
    static_fields=(
        "seed",
        "capacity",
        "_capacity",
        "bucket_size",
        "max_probes",
        "key_spec",
        "_requires_x64",
        "deterministic",
    ),
)
class HashTable:
    """
    Bucketed Double Hash Table Implementation

    Uses double hashing with buckets to resolve collisions.
    """

    seed: int
    capacity: int
    _capacity: int
    bucket_size: int
    size: jax.Array
    table: Any
    bucket_fill_levels: jax.Array
    fingerprints: jax.Array
    max_probes: int
    key_spec: ItemSpec
    _requires_x64: bool
    deterministic: bool = False

    @property
    def shape(self) -> tuple[int, ...]:
        """Flat slot geometry, including the padding bucket, independent of key shape."""
        return self.fingerprints.shape[-1:]

    @staticmethod
    def build(
        dataclass: Any,
        seed: int,
        capacity: int,
        bucket_size: int = 8,
        hash_size_multiplier: int = 2,
        max_probes: int | None = None,
        *,
        deterministic: bool = False,
    ) -> "HashTable":
        """Build a table for an Xtructurable class, ShapeDtypeStruct, or PyTree of both.

        By default (``deterministic=False``), SM80+ CUDA GPUs use zero-sort in-place atomic
        slot claiming for ``parallel_insert`` (set-deterministic: identical key set and
        masks, non-deterministic in-bucket slot ordering on concurrent collisions). Pass
        ``deterministic=True`` to force bit-identical XLA slot assignment across runs.
        """
        key_spec = parse_item_spec(dataclass, op_name="HashTable.build")
        return _hashtable_build_jit(
            key_spec,
            seed,
            capacity,
            bucket_size,
            hash_size_multiplier,
            max_probes,
            deterministic,
        )

    def _check_keys(
        self, keys: Any, *, batched: bool, probe: HashTableProbe | None = None
    ) -> tuple[int, ...]:
        if self._requires_x64 and not jax.config.x64_enabled:
            raise TypeError("HashTable with 64-bit keys requires JAX x64 mode during use.")
        shape = self.key_spec.batch_shape_for(keys, op_name="HashTable")
        if len(shape) != int(batched):
            expected = "a 1D batch" if batched else "a single item"
            raise ValueError(f"HashTable expects {expected}, got batch shape {shape}")
        if probe is not None:
            _check_probe_matches_inputs(probe, shape)
        return shape

    def lookup_bucket(self, input: Any) -> tuple[BucketIdx, jax.Array, jax.Array]:
        self._check_keys(input, batched=False)
        return _hashtable_lookup_bucket_jit(self, input)

    def lookup(self, input: Any) -> tuple[HashIdx, jax.Array]:
        self._check_keys(input, batched=False)
        return _hashtable_lookup_jit(self, input)

    def lookup_parallel(
        self,
        inputs: Any,
        filled: chex.Array | bool | None = True,
        probe: HashTableProbe | None = None,
        *,
        assume_unique: bool = False,
    ) -> tuple[HashIdx, jax.Array]:
        """Look up a batch of states in parallel with internal deduplication.

        By default (``assume_unique=False``), duplicate active states within
        ``inputs`` are deduplicated in the same uint32 hash pass so the table is
        probed at most once per distinct state, and the representative's
        ``(HashIdx, found)`` result is restored to every active duplicate row.

        Set ``assume_unique=True`` only when active entries in ``inputs`` are
        already unique to skip redundant intra-batch deduplication.
        """
        shape = self._check_keys(inputs, batched=True, probe=probe)
        disabled, mask = _normalize_batch_mask(filled, shape)
        if shape[0] == 0 or disabled:
            return _empty_lookup_result(shape)
        return _hashtable_lookup_parallel_jit(self, inputs, mask, probe, assume_unique)

    def lookup_parallel_with_probe(
        self,
        inputs: Any,
        filled: chex.Array | bool | None = True,
        probe: HashTableProbe | None = None,
        *,
        assume_unique: bool = False,
    ) -> tuple[HashIdx, jax.Array, HashTableProbe]:
        """Parallel lookup that also returns the shared :class:`HashTableProbe`.

        The probe carries the products of the single uint32 hash pass this lookup
        already computed. A caller that inserts the same batch of states next can
        pass it back to :meth:`parallel_insert` (``probe=...``) to skip the second,
        redundant hash pass. Table behaviour is identical to :meth:`lookup_parallel`.
        """
        shape = self._check_keys(inputs, batched=True, probe=probe)
        disabled, mask = _normalize_batch_mask(filled, shape)
        return _hashtable_lookup_parallel_with_probe_jit(
            self,
            inputs,
            mask,
            probe,
            assume_unique,
            disabled=disabled or shape[0] == 0,
        )

    def _check_resolved_batch(self, inputs: Any, filled: jax.Array) -> tuple[int, ...]:
        shape = self._check_keys(inputs, batched=True)
        if filled.shape != shape or filled.dtype != jnp.bool_:
            raise ValueError("filled must be a boolean vector aligned with inputs")
        return shape

    def resolve_parallel(
        self, inputs: Any, filled: jax.Array
    ) -> tuple[HashIdx, jax.Array, ResolvedHashSlots]:
        """Look up active rows and retain the resolved slots for a later insertion.

        Both inputs and their boolean mask have one batch axis. The first two
        results match lookup_parallel(..., assume_unique=True).
        """
        shape = self._check_resolved_batch(inputs, filled)
        if shape[0] == 0:
            idx, found = _empty_lookup_result(shape)
            return idx, found, ResolvedHashSlots.default(shape)
        return _resolve_parallel_jit(self, inputs, filled)

    def parallel_insert_resolved(
        self, inputs: Any, slots: ResolvedHashSlots, filled: jax.Array
    ) -> tuple["HashTable", jax.Array, jax.Array, HashIdx]:
        """Insert unique selected rows using slots from resolve_parallel on this snapshot.

        Rows may be reordered, sliced, or combined from lookups on the same
        unchanged table. Move all slot leaves together with their input rows.
        Every selected row must have been active when resolved. The result
        follows parallel_insert(..., assume_unique=True), including masked lanes.
        """
        shape = self._check_resolved_batch(inputs, filled)
        if any(leaf.shape != filled.shape for leaf in jax.tree.leaves(slots)):
            raise ValueError("resolved slots must be row-aligned with inputs")
        if shape[0] == 0:
            return _empty_insert_result(self, shape)
        return _parallel_insert_resolved_jit(self, inputs, slots, filled)

    def insert(self, input: Any) -> tuple["HashTable", jax.Array, HashIdx]:
        self._check_keys(input, batched=False)
        return _hashtable_insert_jit(self, input)

    def parallel_insert(
        self,
        inputs: Any,
        filled: chex.Array | bool | None = None,
        probe: HashTableProbe | None = None,
        *,
        assume_unique: bool = False,
    ) -> tuple["HashTable", jax.Array, jax.Array, HashIdx]:
        """Insert a batch of states in parallel.

        The first active row represents each group of duplicates. To choose another
        row, such as the cheapest, pass a ``numpy.unique_mask`` result as ``filled``
        and set ``assume_unique=True``.

        When ``probe`` is supplied it must be the :class:`HashTableProbe` returned
        by :meth:`lookup_parallel_with_probe` for this exact batch and table; the
        insert then reuses that hash pass instead of recomputing it, producing
        bit-identical table state. Shape/dtype mismatches raise (no silent recompute).

        Set ``assume_unique=True`` only when every row selected by ``filled`` is
        already unique. This skips the otherwise redundant intra-batch deduplication.
        """
        shape = self._check_keys(inputs, batched=True, probe=probe)
        disabled, mask = _normalize_batch_mask(filled, shape)
        if shape[0] == 0 or disabled:
            return _empty_insert_result(self, shape)
        return _hashtable_parallel_insert_jit(
            self,
            inputs,
            shape,
            mask,
            probe,
            assume_unique,
        )

    def __getitem__(self, idx: HashIdx) -> Any:
        return _hashtable_getitem_jit(self, idx)

    def read_slots(self, slots: Sequence[int] | np.ndarray) -> tuple[Any, ...]:
        """Read host slot IDs in order, returning individual device values.

        Use this for a variable-length host sequence of known slots. Raise
        ``IndexError`` when a slot is outside ``[0, table.shape[0])``.
        Repeated slots are preserved. For a device batch use `table[HashIdx(...)]`.
        """
        ids = np.asarray(slots)
        if ids.ndim != 1 or (ids.size and not np.issubdtype(ids.dtype, np.integer)):
            raise ValueError("Expected a one-dimensional sequence of integer slots")
        if not ids.size:
            return ()
        # Device gathers clip, so an invalid slot would read as an empty key.
        if ids.min() < 0 or ids.max() >= self.shape[0]:
            raise IndexError(f"Slots must be in [0, {self.shape[0]}), got {ids.tolist()}")
        if ids.size == 1:
            return (self[HashIdx(index=SIZE_DTYPE(ids[0]))],)

        # Use one compiled shape for all lengths. Never expose the padded rows.
        width = 8
        result = []
        for start in range(0, ids.size, width):
            block = ids[start : start + width]
            padded = np.zeros(width, dtype=np.uint32)
            padded[: block.size] = block
            result.extend(_read_slot_block(self, padded)[: block.size])
        return tuple(result)
