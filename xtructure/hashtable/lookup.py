"""Lookup helpers for HashTable."""

from __future__ import annotations

from functools import partial
from typing import Any

import chex
import jax
import jax.numpy as jnp

from ..core.dtype_facts import SIZE_DTYPE
from ..core.pytree_ops import infer_batch_shape_from_spec, tree_equal_single, tree_index
from .constants import SLOT_IDX_DTYPE
from .hash_utils import (
    _check_probe_matches_inputs,
    _unique_groups_exact,
    _unique_mask_from_group_ids,
    get_new_idx_byterized,
    get_new_idx_byterized_batched,
)
from .types import BucketIdx, HashIdx, HashTableProbe, ResolvedHashSlots


def _hashtable_lookup_internal(
    table: Any,
    input: Any,
    idx: BucketIdx,
    probe_step: jax.Array,
    input_fingerprint: jax.Array,
    found: bool | jax.Array,
) -> tuple[BucketIdx, jax.Array]:
    found = jnp.asarray(found, dtype=jnp.bool_)
    probe_step = jnp.asarray(probe_step, dtype=SIZE_DTYPE)
    bucket_size = int(table.bucket_size)
    max_probes_u32 = SIZE_DTYPE(int(table.max_probes))
    capacity = jnp.asarray(table._capacity, dtype=SIZE_DTYPE)
    mask = capacity - SIZE_DTYPE(1)

    slot_offsets_u32 = jnp.arange(bucket_size, dtype=SIZE_DTYPE)
    bucket_size_u32 = SIZE_DTYPE(bucket_size)

    def _cond(val: tuple[BucketIdx, jax.Array, jax.Array]) -> jax.Array:
        _, found, probes = val
        return jnp.logical_and(~found, probes < max_probes_u32)

    def _body(
        val: tuple[BucketIdx, jax.Array, jax.Array],
    ) -> tuple[BucketIdx, jax.Array, jax.Array]:
        idx, found, probes = val
        bucket_idx = jnp.asarray(idx.index, dtype=SIZE_DTYPE)
        filled_limit_u32 = table.bucket_fill_levels[bucket_idx]

        flat_indices = bucket_idx * bucket_size_u32 + slot_offsets_u32
        stored_fps = table.fingerprints[flat_indices]

        is_filled = slot_offsets_u32 < filled_limit_u32
        fp_matches = jnp.logical_and(is_filled, stored_fps == input_fingerprint)
        has_fp_match = jnp.any(fp_matches)
        first_match_slot = jnp.argmax(fp_matches).astype(SIZE_DTYPE)
        candidate_flat = bucket_idx * bucket_size_u32 + first_match_slot

        def _compare_first() -> chex.Array:
            return tree_equal_single(tree_index(table.table, candidate_flat), input)

        found_fast = jnp.logical_and(
            has_fp_match, jax.lax.cond(has_fp_match, _compare_first, lambda: jnp.bool_(False))
        )

        other_fp_matches = jnp.logical_and(fp_matches, slot_offsets_u32 != first_match_slot)
        need_fallback = jnp.logical_and(~found_fast, jnp.any(other_fp_matches))

        def _fallback_scan() -> tuple[chex.Array, chex.Array]:
            def _check_slot(off: chex.Array, match: chex.Array) -> chex.Array:
                flat = bucket_idx * bucket_size_u32 + off
                return jax.lax.cond(
                    match,
                    lambda: tree_equal_single(tree_index(table.table, flat), input),
                    lambda: jnp.bool_(False),
                )

            slot_equals = jax.vmap(_check_slot)(slot_offsets_u32, other_fp_matches)
            found_in_bucket = jnp.any(slot_equals)
            match_slot = jnp.argmax(slot_equals).astype(SIZE_DTYPE)
            return found_in_bucket, match_slot

        found_fb, match_fb = jax.lax.cond(
            need_fallback,
            _fallback_scan,
            lambda: (jnp.bool_(False), SIZE_DTYPE(0)),
        )

        new_found = jnp.logical_or(found_fast, found_fb)
        match_slot = jnp.where(found_fast, first_match_slot, match_fb)

        bucket_full = filled_limit_u32 == bucket_size_u32
        should_stop = jnp.logical_or(new_found, jnp.logical_not(bucket_full))

        out_slot = jnp.where(new_found, match_slot, filled_limit_u32).astype(SLOT_IDX_DTYPE)
        next_bucket = (bucket_idx + probe_step) & mask

        updated_idx = BucketIdx(
            index=jnp.where(should_stop, bucket_idx, next_bucket).astype(SIZE_DTYPE),
            slot_index=jnp.where(should_stop, out_slot, SLOT_IDX_DTYPE(0)),
        )

        probes = probes + bucket_size_u32
        probes = jnp.where(should_stop, max_probes_u32, probes)
        return updated_idx, new_found, probes

    idx, found, _ = jax.lax.while_loop(_cond, _body, (idx, found, jnp.uint32(0)))
    return idx, found


@jax.jit
def _hashtable_lookup_bucket_jit(table: Any, input: Any) -> tuple[BucketIdx, jax.Array, jax.Array]:
    batch_shape = infer_batch_shape_from_spec(input, table.key_spec, op_name="HashTable.lookup")
    if batch_shape != ():
        raise ValueError(
            f"HashTable.lookup expects a single item matching key_spec, got batch shape {batch_shape}."
        )
    index, step, _uint32ed, fingerprint = get_new_idx_byterized(input, table._capacity, table.seed)
    idx = BucketIdx(index=index, slot_index=SLOT_IDX_DTYPE(0))
    idx, found = _hashtable_lookup_internal(table, input, idx, step, fingerprint, False)
    return idx, found, fingerprint


@jax.jit
def _hashtable_lookup_jit(table: Any, input: Any) -> tuple[HashIdx, jax.Array]:
    idx, found, _ = _hashtable_lookup_bucket_jit(table, input)
    bucket_size_u32 = SIZE_DTYPE(table.bucket_size)
    return HashIdx(index=idx.index * bucket_size_u32 + idx.slot_index), found


# Probe rounds run unconditionally before the while_loop. Every while round
# costs a host round-trip (the loop predicate is copied D2H), which dominates
# lookup wall time on GPU; straight-line rounds cost only their (cheap)
# kernels. 2 covers the typical probe depth at benchmark load factors.
_PROLOGUE_PROBE_ROUNDS = 2


def _hashtable_lookup_parallel_internal(
    table: Any,
    inputs: Any,
    idxs: BucketIdx,
    probe_steps: jax.Array,
    fingerprints: jax.Array,
    founds: jax.Array,
    active: jax.Array | None = None,
) -> tuple[BucketIdx, jax.Array]:
    if active is None:
        batch_shape = infer_batch_shape_from_spec(
            inputs, table.key_spec, op_name="HashTable.lookup_parallel"
        )
        active = jnp.ones(batch_shape, dtype=jnp.bool_)
    else:
        batch_shape = active.shape

    bucket_size = int(table.bucket_size)
    max_probes_u32 = SIZE_DTYPE(int(table.max_probes))
    capacity = jnp.asarray(table._capacity, dtype=SIZE_DTYPE)
    mask = capacity - SIZE_DTYPE(1)
    probe_steps = jnp.asarray(probe_steps, dtype=SIZE_DTYPE)
    bucket_size_u32 = SIZE_DTYPE(bucket_size)
    slot_offsets_u32 = jnp.arange(bucket_size, dtype=SIZE_DTYPE)

    bucket_indices = jnp.asarray(idxs.index, dtype=SIZE_DTYPE)
    out_slots = jnp.asarray(idxs.slot_index, dtype=SIZE_DTYPE)
    cur_slot = jnp.zeros(batch_shape, dtype=SIZE_DTYPE)
    probes = jnp.zeros(batch_shape, dtype=SIZE_DTYPE)

    def _cond(
        val: tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array],
    ) -> jax.Array:
        _, _, _, _, active, _ = val
        return jnp.any(active)

    def _body(
        val: tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array],
    ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
        bucket_indices, out_slots, founds, probes, active, cur_slot = val

        filled_limits = table.bucket_fill_levels[bucket_indices]
        under_limit = probes < max_probes_u32

        step_active = jnp.logical_and(active, jnp.logical_and(~founds, under_limit))

        flat_indices = bucket_indices[:, None] * bucket_size_u32 + slot_offsets_u32[None, :]
        stored_fps = table.fingerprints[flat_indices]

        is_filled = jnp.logical_and(
            slot_offsets_u32[None, :] >= cur_slot[:, None],
            slot_offsets_u32[None, :] < filled_limits[:, None],
        )
        fp_matches = jnp.logical_and(
            jnp.logical_and(is_filled, stored_fps == fingerprints[:, None]),
            step_active[:, None],
        )

        has_fp_match_row = jnp.any(fp_matches, axis=1)
        first_match_slot = jnp.argmax(fp_matches, axis=1).astype(SIZE_DTYPE)
        candidate_flat = bucket_indices * bucket_size_u32 + first_match_slot

        def _maybe_compare(has_match: jax.Array, flat: jax.Array, inp: Any) -> jax.Array:
            return jax.lax.cond(
                has_match,
                lambda: tree_equal_single(tree_index(table.table, flat), inp),
                lambda: jnp.bool_(False),
            )

        found_fast = jax.vmap(_maybe_compare)(
            jnp.logical_and(step_active, has_fp_match_row), candidate_flat, inputs
        )

        # On a false-positive fingerprint collision, advance cur_slot inside the same
        # bucket instead of gathering the entire B x K bucket payload up front.
        other_fp_matches = jnp.logical_and(
            fp_matches,
            slot_offsets_u32[None, :] > first_match_slot[:, None],
        )
        retry_same_bucket = jnp.logical_and(
            step_active, jnp.logical_and(~found_fast, jnp.any(other_fp_matches, axis=1))
        )
        bucket_done = jnp.logical_and(step_active, ~retry_same_bucket)

        founds = jnp.logical_or(founds, found_fast)
        probes = probes + bucket_done.astype(SIZE_DTYPE) * bucket_size_u32

        bucket_full = filled_limits == bucket_size_u32
        under_limit_next = probes < max_probes_u32
        advance_bucket = jnp.logical_and(
            bucket_done,
            jnp.logical_and(~found_fast, jnp.logical_and(bucket_full, under_limit_next)),
        )

        next_bucket_indices = (bucket_indices + probe_steps) & mask
        new_bucket_indices = jnp.where(advance_bucket, next_bucket_indices, bucket_indices)
        new_cur_slot = jnp.where(
            retry_same_bucket,
            first_match_slot + SIZE_DTYPE(1),
            jnp.where(advance_bucket, SIZE_DTYPE(0), cur_slot),
        )
        finished_slot = jnp.where(found_fast, first_match_slot, filled_limits)
        new_out_slots = jnp.where(
            jnp.logical_and(bucket_done, ~advance_bucket),
            finished_slot,
            jnp.where(advance_bucket, SIZE_DTYPE(0), out_slots),
        )

        bucket_indices = jnp.where(step_active, new_bucket_indices, bucket_indices)
        out_slots = jnp.where(step_active, new_out_slots, out_slots)
        cur_slot = jnp.where(step_active, new_cur_slot, cur_slot)
        active = jnp.logical_or(retry_same_bucket, advance_bucket)
        return bucket_indices, out_slots, founds, probes, active, cur_slot

    # A round with active all-False leaves the carry bit-identical (every
    # update is masked by step_active), so unconditionally unrolling the first
    # rounds preserves while_loop semantics while skipping host-synced checks.
    val = (bucket_indices, out_slots, founds, probes, active, cur_slot)
    for _ in range(_PROLOGUE_PROBE_ROUNDS):
        val = _body(val)
    bucket_indices, out_slots, founds, _, _, _ = jax.lax.while_loop(_cond, _body, val)
    return BucketIdx(index=bucket_indices, slot_index=out_slots.astype(SLOT_IDX_DTYPE)), founds


def _empty_lookup_result(
    batch_shape: tuple[int, ...],
) -> tuple[HashIdx, jax.Array]:
    return (
        HashIdx(index=jnp.zeros(batch_shape, dtype=SIZE_DTYPE)),
        jnp.zeros(batch_shape, dtype=jnp.bool_),
    )


def _validate_batch_and_probe(
    table: Any,
    inputs: Any,
    probe: HashTableProbe | None,
) -> tuple[tuple[int, ...], int]:
    batch_shape = infer_batch_shape_from_spec(
        inputs, table.key_spec, op_name="HashTable.lookup_parallel"
    )
    if len(batch_shape) != 1:
        raise ValueError(f"lookup_parallel expects a 1D batch, got shape {batch_shape}")
    if probe is not None:
        _check_probe_matches_inputs(probe, batch_shape)
    return batch_shape, batch_shape[0]


def _resolve_probe(
    table: Any,
    inputs: Any,
    probe: HashTableProbe | None,
) -> tuple[HashTableProbe, tuple[int, ...]]:
    batch_shape, batch_len = _validate_batch_and_probe(table, inputs, probe)
    if probe is not None:
        return probe, batch_shape
    resolved = get_new_idx_byterized_batched(
        inputs, table._capacity, table.seed, batch_len=batch_len
    )
    return resolved, batch_shape


def _resolve_slots(
    table: Any, inputs: Any, probe: HashTableProbe, active: jax.Array
) -> ResolvedHashSlots:
    # Keep the bucket and slot separate: an exhausted miss can have slot == bucket_size.
    bucket, found = _hashtable_lookup_parallel_internal(
        table,
        inputs,
        BucketIdx(index=probe.index, slot_index=jnp.zeros_like(probe.index, dtype=SLOT_IDX_DTYPE)),
        probe.step,
        probe.fingerprint,
        jnp.zeros_like(active),
        active,
    )
    return ResolvedHashSlots(probe.index, probe.step, probe.fingerprint, bucket, found)


@jax.jit
def _resolve_parallel_jit(
    table: Any, inputs: Any, filled: jax.Array
) -> tuple[HashIdx, jax.Array, ResolvedHashSlots]:
    shape, size = _validate_batch_and_probe(table, inputs, None)
    if filled.shape != shape or filled.dtype != jnp.bool_:
        raise ValueError("filled must be a boolean vector aligned with inputs")
    if size == 0:
        idx, found = _empty_lookup_result(shape)
        return idx, found, ResolvedHashSlots.default(shape)
    local_probe = get_new_idx_byterized_batched(inputs, table._capacity, table.seed, batch_len=size)
    slots = _resolve_slots(table, inputs, local_probe, filled)
    flat = slots.bucket.index * SIZE_DTYPE(table.bucket_size) + slots.bucket.slot_index
    return HashIdx(index=jnp.where(filled, flat, SIZE_DTYPE(0))), slots.found, slots


def _lookup_parallel_from_probe(
    table: Any,
    inputs: Any,
    probe: HashTableProbe,
    batch_shape: tuple[int, ...],
    filled: chex.Array | None,
    *,
    assume_unique: bool = False,
) -> tuple[HashIdx, jax.Array]:
    """Run deduplicated parallel lookup from a precomputed :class:`HashTableProbe`.

    Probes the table at most once per distinct active state and gathers the
    representative ``(HashIdx, found)`` back to every active duplicate row.
    """
    if batch_shape[0] == 0:
        if filled is not None:
            filled_arr = jnp.asarray(filled, dtype=jnp.bool_)
            if filled_arr.ndim not in (0, 1) or (
                filled_arr.ndim == 1 and filled_arr.shape != batch_shape
            ):
                raise ValueError(
                    f"filled shape {filled_arr.shape} does not match batch shape {batch_shape}"
                )
        return _empty_lookup_result(batch_shape)

    bucket_size_u32 = SIZE_DTYPE(table.bucket_size)

    def _process_batch(
        filled_mask: jax.Array | None,
    ) -> tuple[HashIdx, jax.Array]:
        active_mask = jnp.ones(batch_shape, dtype=jnp.bool_) if filled_mask is None else filled_mask
        representative_indices = None
        if not assume_unique:
            active_mask, representative_indices = _unique_mask_from_group_ids(
                _unique_groups_exact(probe.uint32ed, active_mask), active_mask, unique_key=None
            )

        slots = _resolve_slots(table, inputs, probe, active_mask)
        probed_idx, probed_found = slots.bucket, slots.found
        flat_idx = probed_idx.index * bucket_size_u32 + probed_idx.slot_index

        if representative_indices is not None:
            flat_idx = flat_idx[representative_indices]
            probed_found = probed_found[representative_indices]

        if filled_mask is not None:
            flat_idx = jnp.where(filled_mask, flat_idx, SIZE_DTYPE(0))
            probed_found = jnp.logical_and(probed_found, filled_mask)

        return HashIdx(index=flat_idx), probed_found

    if filled is None:
        return _process_batch(None)

    filled_arr = jnp.asarray(filled, dtype=jnp.bool_)
    if filled_arr.ndim == 0:
        return jax.lax.cond(
            filled_arr,
            lambda: _process_batch(None),
            lambda: _empty_lookup_result(batch_shape),
        )
    if filled_arr.ndim != 1 or filled_arr.shape != batch_shape:
        raise ValueError(
            f"filled shape {filled_arr.shape} does not match batch shape {batch_shape}"
        )
    return _process_batch(filled_arr)


@partial(jax.jit, static_argnames=("assume_unique",))
def _hashtable_lookup_parallel_all_jit(
    table: Any,
    inputs: Any,
    probe: HashTableProbe | None = None,
    assume_unique: bool = False,
) -> tuple[HashIdx, jax.Array]:
    local_probe, batch_shape = _resolve_probe(table, inputs, probe)
    return _lookup_parallel_from_probe(
        table,
        inputs,
        local_probe,
        batch_shape,
        None,
        assume_unique=assume_unique,
    )


@partial(jax.jit, static_argnames=("assume_unique",))
def _hashtable_lookup_parallel_jit(
    table: Any,
    inputs: Any,
    filled: chex.Array,
    probe: HashTableProbe | None = None,
    assume_unique: bool = False,
) -> tuple[HashIdx, jax.Array]:
    local_probe, batch_shape = _resolve_probe(table, inputs, probe)
    return _lookup_parallel_from_probe(
        table,
        inputs,
        local_probe,
        batch_shape,
        filled,
        assume_unique=assume_unique,
    )


def _lookup_parallel_dispatch(
    table: Any,
    inputs: Any,
    filled: chex.Array | bool | None = True,
    probe: HashTableProbe | None = None,
    *,
    assume_unique: bool = False,
) -> tuple[HashIdx, jax.Array]:
    """Route Python-bool/None ``filled`` to a JIT with no scalar mask operand."""
    if filled is None or isinstance(filled, bool):
        if filled is None or filled:
            return _hashtable_lookup_parallel_all_jit(
                table,
                inputs,
                probe,
                assume_unique=assume_unique,
            )
        batch_shape, _ = _validate_batch_and_probe(table, inputs, probe)
        return _empty_lookup_result(batch_shape)
    return _hashtable_lookup_parallel_jit(
        table,
        inputs,
        filled,
        probe,
        assume_unique=assume_unique,
    )


@partial(jax.jit, static_argnames=("assume_unique",))
def _hashtable_lookup_parallel_with_probe_all_jit(
    table: Any,
    inputs: Any,
    probe: HashTableProbe | None = None,
    assume_unique: bool = False,
) -> tuple[HashIdx, jax.Array, HashTableProbe]:
    local_probe, batch_shape = _resolve_probe(table, inputs, probe)
    idx, found = _lookup_parallel_from_probe(
        table,
        inputs,
        local_probe,
        batch_shape,
        None,
        assume_unique=assume_unique,
    )
    return idx, found, local_probe


@jax.jit
def _hashtable_lookup_parallel_with_probe_none_jit(
    table: Any,
    inputs: Any,
    probe: HashTableProbe | None = None,
) -> tuple[HashIdx, jax.Array, HashTableProbe]:
    local_probe, batch_shape = _resolve_probe(table, inputs, probe)
    idx, found = _empty_lookup_result(batch_shape)
    return idx, found, local_probe


@partial(jax.jit, static_argnames=("assume_unique",))
def _hashtable_lookup_parallel_with_probe_jit(
    table: Any,
    inputs: Any,
    filled: chex.Array,
    probe: HashTableProbe | None = None,
    assume_unique: bool = False,
) -> tuple[HashIdx, jax.Array, HashTableProbe]:
    local_probe, batch_shape = _resolve_probe(table, inputs, probe)
    idx, found = _lookup_parallel_from_probe(
        table,
        inputs,
        local_probe,
        batch_shape,
        filled,
        assume_unique=assume_unique,
    )
    return idx, found, local_probe


def _lookup_parallel_with_probe_dispatch(
    table: Any,
    inputs: Any,
    filled: chex.Array | bool | None = True,
    probe: HashTableProbe | None = None,
    *,
    assume_unique: bool = False,
) -> tuple[HashIdx, jax.Array, HashTableProbe]:
    """Route Python-bool/None ``filled`` to a JIT with no scalar mask operand."""
    if filled is None or isinstance(filled, bool):
        if filled is None or filled:
            return _hashtable_lookup_parallel_with_probe_all_jit(
                table,
                inputs,
                probe,
                assume_unique=assume_unique,
            )
        return _hashtable_lookup_parallel_with_probe_none_jit(table, inputs, probe)
    return _hashtable_lookup_parallel_with_probe_jit(
        table,
        inputs,
        filled,
        probe,
        assume_unique=assume_unique,
    )


@jax.jit
def _hashtable_getitem_jit(table: Any, idx: HashIdx) -> Any:
    return tree_index(table.table, idx.index)


@jax.jit
def _read_slot_block(table: Any, slots: jax.Array) -> tuple[Any, ...]:
    # Return scalar device values directly. Slicing a gathered batch on the
    # host would submit a separate operation for every output again.
    return tuple(tree_index(table.table, slot) for slot in slots)
