"""Lookup helpers for HashTable."""

from __future__ import annotations

import os
from dataclasses import replace
from functools import partial
from typing import TYPE_CHECKING, Any

import chex
import jax
import jax.numpy as jnp

from ..core.dtype_facts import SIZE_DTYPE
from ..core.pytree_ops import tree_index
from .constants import SLOT_IDX_DTYPE
from .hash_utils import (
    _compute_unique_mask_from_uint32eds,
    get_new_idx_byterized,
    get_new_idx_byterized_batched,
)
from .types import BucketIdx, HashIdx, HashTableProbe, ResolvedHashSlots

if TYPE_CHECKING:
    from .table import HashTable


def _can_probe_next(probes: jax.Array, max_probes: jax.Array, bucket_size: jax.Array) -> jax.Array:
    # A wrapped uint32 difference must not make another bucket reachable.
    return (max_probes > bucket_size) & (probes < max_probes - bucket_size)


def _slot_matches(storage: Any, slot: jax.Array, key: Any) -> jax.Array:
    """Compare data-bearing leaves only after a fingerprint hit."""
    matches = jax.tree.map(lambda buf, query: jnp.all(buf[slot] == query), storage, key)
    return jax.tree.reduce(jnp.logical_and, matches)


def _hashtable_lookup_internal(
    table: HashTable,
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
            return _slot_matches(table.table, candidate_flat, input)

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
                    lambda: _slot_matches(table.table, flat, input),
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
        can_advance = _can_probe_next(probes, max_probes_u32, bucket_size_u32)
        advance_bucket = jnp.logical_and(~new_found, jnp.logical_and(bucket_full, can_advance))

        out_slot = jnp.where(new_found, match_slot, filled_limit_u32).astype(SLOT_IDX_DTYPE)
        next_bucket = (bucket_idx + probe_step) & mask

        updated_idx = BucketIdx(
            index=jnp.where(advance_bucket, next_bucket, bucket_idx).astype(SIZE_DTYPE),
            slot_index=jnp.where(advance_bucket, SLOT_IDX_DTYPE(0), out_slot),
        )

        probes = jnp.where(advance_bucket, probes + bucket_size_u32, max_probes_u32)
        return updated_idx, new_found, probes

    idx, found, _ = jax.lax.while_loop(_cond, _body, (idx, found, jnp.uint32(0)))
    return idx, found


@jax.jit
def _hashtable_lookup_bucket_jit(
    table: HashTable, input: Any
) -> tuple[BucketIdx, jax.Array, jax.Array]:
    index, step, _uint32ed, fingerprint = get_new_idx_byterized(input, table._capacity, table.seed)
    idx = BucketIdx(index=index, slot_index=SLOT_IDX_DTYPE(0))
    idx, found = _hashtable_lookup_internal(table, input, idx, step, fingerprint, False)
    return idx, found, fingerprint


@jax.jit
def _hashtable_lookup_jit(table: HashTable, input: Any) -> tuple[HashIdx, jax.Array]:
    idx, found, _ = _hashtable_lookup_bucket_jit(table, input)
    bucket_size_u32 = SIZE_DTYPE(table.bucket_size)
    return HashIdx(index=idx.index * bucket_size_u32 + idx.slot_index), found


# Probe rounds run unconditionally before the while_loop. Every while round
# costs a host round-trip (the loop predicate is copied D2H), which dominates
# lookup wall time on GPU; straight-line rounds cost only their (cheap)
# kernels. 2 covers the typical probe depth at benchmark load factors.
_PROLOGUE_PROBE_ROUNDS = 2


def _hashtable_lookup_parallel_internal(
    table: HashTable,
    inputs: Any,
    idxs: BucketIdx,
    probe_steps: jax.Array,
    fingerprints: jax.Array,
    founds: jax.Array,
    active: jax.Array,
) -> tuple[BucketIdx, jax.Array, jax.Array]:
    probe_mode = os.environ.get("XTRUCTURE_HT_PROBE_MODE", "mosaic_cg")
    if probe_mode in ("mosaic_cg", "mosaic_scalar"):
        from ._mosaic_probe import (
            can_use_mosaic_probe,
            probe_bucketed_cg,
            probe_bucketed_scalar,
        )

        if can_use_mosaic_probe(table, inputs):
            probe_fn = probe_bucketed_cg if probe_mode == "mosaic_cg" else probe_bucketed_scalar
            cap = int(table._capacity)
            bsize = int(table.bucket_size)
            mprobes = int(table.max_probes)

            def _cuda_probe(
                fp_tbl, fill_tbl, tbl_tree, inp_tree, b_in, s_in, st_in, qfp_in, fnd_in, act_in
            ):
                return probe_fn(
                    fp_tbl,
                    fill_tbl,
                    tbl_tree,
                    inp_tree,
                    b_in,
                    s_in,
                    st_in,
                    qfp_in,
                    fnd_in,
                    act_in,
                    capacity=cap,
                    bucket_size=bsize,
                    max_probes=mprobes,
                )

            def _xla_probe(
                fp_tbl, fill_tbl, tbl_tree, inp_tree, b_in, s_in, st_in, qfp_in, fnd_in, act_in
            ):
                bkt, fnd, prs = _hashtable_lookup_parallel_internal_xla(
                    replace(
                        table,
                        fingerprints=fp_tbl,
                        bucket_fill_levels=fill_tbl,
                        table=tbl_tree,
                    ),
                    inp_tree,
                    BucketIdx(index=b_in, slot_index=s_in),
                    st_in,
                    qfp_in,
                    fnd_in,
                    act_in,
                )
                return bkt.index, bkt.slot_index, fnd, prs

            out_b, out_s, out_f, out_p = jax.lax.platform_dependent(
                table.fingerprints,
                table.bucket_fill_levels,
                table.table,
                inputs,
                idxs.index,
                idxs.slot_index,
                probe_steps,
                fingerprints,
                founds,
                active,
                cuda=_cuda_probe,
                default=_xla_probe,
            )
            return BucketIdx(index=out_b, slot_index=out_s), out_f, out_p

    return _hashtable_lookup_parallel_internal_xla(
        table, inputs, idxs, probe_steps, fingerprints, founds, active
    )


def _hashtable_lookup_parallel_internal_xla(
    table: HashTable,
    inputs: Any,
    idxs: BucketIdx,
    probe_steps: jax.Array,
    fingerprints: jax.Array,
    founds: jax.Array,
    active: jax.Array,
) -> tuple[BucketIdx, jax.Array, jax.Array]:
    bucket_size = int(table.bucket_size)
    max_probes_u32 = SIZE_DTYPE(int(table.max_probes))
    capacity = jnp.asarray(table._capacity, dtype=SIZE_DTYPE)
    mask = capacity - SIZE_DTYPE(1)
    probe_steps = jnp.asarray(probe_steps, dtype=SIZE_DTYPE)
    bucket_size_u32 = SIZE_DTYPE(bucket_size)
    slot_offsets_u32 = jnp.arange(bucket_size, dtype=SIZE_DTYPE)

    bucket_indices = jnp.asarray(idxs.index, dtype=SIZE_DTYPE)
    out_slots = jnp.asarray(idxs.slot_index, dtype=SIZE_DTYPE)
    cur_slot = jnp.zeros_like(active, dtype=SIZE_DTYPE)
    probes = jnp.zeros_like(active, dtype=SIZE_DTYPE)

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
                lambda: _slot_matches(table.table, flat, inp),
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

        bucket_full = filled_limits == bucket_size_u32
        can_advance = _can_probe_next(probes, max_probes_u32, bucket_size_u32)
        advance_bucket = jnp.logical_and(
            bucket_done,
            jnp.logical_and(~found_fast, jnp.logical_and(bucket_full, can_advance)),
        )
        # Charge probes only when advancing past a full bucket so the returned
        # count records exact probes already spent before the terminal bucket.
        probes = jnp.where(advance_bucket, probes + bucket_size_u32, probes)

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
    bucket_indices, out_slots, founds, probes, _, _ = jax.lax.while_loop(_cond, _body, val)
    return (
        BucketIdx(index=bucket_indices, slot_index=out_slots.astype(SLOT_IDX_DTYPE)),
        founds,
        probes,
    )


def _empty_lookup_result(
    batch_shape: tuple[int, ...],
) -> tuple[HashIdx, jax.Array]:
    return (
        HashIdx(index=jnp.zeros(batch_shape, dtype=SIZE_DTYPE)),
        jnp.zeros(batch_shape, dtype=jnp.bool_),
    )


def _resolve_probe(
    table: HashTable, inputs: Any, probe: HashTableProbe | None = None
) -> HashTableProbe:
    if probe is not None:
        return probe
    return get_new_idx_byterized_batched(inputs, table._capacity, table.seed)


def _resolve_slots(
    table: HashTable,
    inputs: Any,
    probe: HashTableProbe,
    active: jax.Array,
    *,
    unique_filled: jax.Array | None = None,
) -> ResolvedHashSlots:
    # Only lookup inherits the probe's sharding. Insertion starts with replicated slots.
    if unique_filled is None:
        slot_index = jnp.zeros_like(probe.index, dtype=SLOT_IDX_DTYPE)
        initial_found = jnp.zeros_like(active)
    else:
        slot_index = jnp.zeros(probe.index.shape, dtype=SLOT_IDX_DTYPE)
        initial_found = jnp.logical_not(unique_filled)

    # Keep the bucket and slot separate: an exhausted miss can have slot == bucket_size.
    idx = BucketIdx(index=probe.index, slot_index=slot_index)

    def _walk() -> tuple[BucketIdx, jax.Array, jax.Array]:
        return _hashtable_lookup_parallel_internal(
            table, inputs, idx, probe.step, probe.fingerprint, initial_found, active
        )

    if unique_filled is None:
        bucket, found, probes = _walk()
    else:
        zero_probes = jnp.zeros(probe.index.shape, dtype=SIZE_DTYPE)
        bucket, found, probes = jax.lax.cond(
            table.size == 0, lambda: (idx, initial_found, zero_probes), _walk
        )
    return ResolvedHashSlots(probe.index, probe.step, probe.fingerprint, bucket, found, probes)


def _can_use_fused_bucketed_cg(table: HashTable, inputs: Any) -> bool:
    if (
        os.environ.get("XTRUCTURE_HT_PROBE_MODE", "mosaic_cg") != "mosaic_cg"
        or os.environ.get("XTRUCTURE_HT_FUSED_PROBE", "1") == "0"
    ):
        return False
    if int(table.bucket_size) not in (8, 16, 32):
        return False
    from ._mosaic_iceberg import can_use_fused_u32_hash
    from ._mosaic_probe import can_use_mosaic_probe

    return can_use_mosaic_probe(table, inputs) and can_use_fused_u32_hash(inputs)


@jax.jit
def _resolve_parallel_jit(
    table: HashTable, inputs: Any, filled: jax.Array
) -> tuple[HashIdx, jax.Array, ResolvedHashSlots]:
    if _can_use_fused_bucketed_cg(table, inputs):
        from ._mosaic_probe import probe_bucketed_fused_cg

        sd, cap, bs, mp = (
            int(table.seed),
            int(table._capacity),
            int(table.bucket_size),
            int(table.max_probes),
        )

        def _cuda_res(fp_tbl, fill_tbl, t_tree, q_tree, act_m):
            return probe_bucketed_fused_cg(
                fp_tbl,
                fill_tbl,
                t_tree,
                q_tree,
                act_m,
                seed=sd,
                capacity=cap,
                bucket_size=bs,
                max_probes=mp,
                emit_hash_fields=True,
            )

        def _xla_res(fp_tbl, fill_tbl, t_tree, q_tree, act_m):
            t_loc = replace(table, fingerprints=fp_tbl, bucket_fill_levels=fill_tbl, table=t_tree)
            sl = _resolve_slots(t_loc, q_tree, _resolve_probe(t_loc, q_tree), act_m)
            return (
                sl.bucket.index,
                sl.bucket.slot_index,
                sl.found,
                sl.probes,
                sl.initial_bucket,
                sl.step,
                sl.fingerprint,
            )

        ob, os_, of, op, ib, st, fp = jax.lax.platform_dependent(
            table.fingerprints,
            table.bucket_fill_levels,
            table.table,
            inputs,
            filled,
            cuda=_cuda_res,
            default=_xla_res,
        )
        slots = ResolvedHashSlots(ib, st, fp, BucketIdx(index=ob, slot_index=os_), of, op)
        flat = ob * SIZE_DTYPE(table.bucket_size) + os_
        return HashIdx(index=jnp.where(filled, flat, SIZE_DTYPE(0))), of, slots

    slots = _resolve_slots(table, inputs, _resolve_probe(table, inputs), filled)
    flat = slots.bucket.index * SIZE_DTYPE(table.bucket_size) + slots.bucket.slot_index
    return HashIdx(index=jnp.where(filled, flat, SIZE_DTYPE(0))), slots.found, slots


def _lookup_parallel_from_probe(
    table: HashTable,
    inputs: Any,
    probe: HashTableProbe,
    filled: jax.Array | None,
    *,
    assume_unique: bool = False,
) -> tuple[HashIdx, jax.Array]:
    """Run deduplicated parallel lookup for a non-empty batch with a boundary-validated mask.

    Probes the table at most once per distinct active state and gathers the
    representative ``(HashIdx, found)`` back to every active duplicate row.
    """
    batch_shape = probe.index.shape
    bucket_size_u32 = SIZE_DTYPE(table.bucket_size)

    def _process_batch(
        filled_mask: jax.Array | None,
    ) -> tuple[HashIdx, jax.Array]:
        active_mask = jnp.ones(batch_shape, dtype=jnp.bool_) if filled_mask is None else filled_mask
        representative_indices = None
        if not assume_unique:
            active_mask, representative_indices = _compute_unique_mask_from_uint32eds(
                probe.uint32ed, active_mask, row_hash=probe.fingerprint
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

    if filled.ndim == 0:
        return jax.lax.cond(
            filled, lambda: _process_batch(None), lambda: _empty_lookup_result(batch_shape)
        )
    return _process_batch(filled)


@partial(jax.jit, static_argnames=("assume_unique",))
def _hashtable_lookup_parallel_jit(
    table: HashTable,
    inputs: Any,
    filled: jax.Array | None,
    probe: HashTableProbe | None,
    assume_unique: bool,
) -> tuple[HashIdx, jax.Array]:
    if assume_unique and probe is None and _can_use_fused_bucketed_cg(table, inputs):
        from ._mosaic_probe import probe_bucketed_fused_cg

        batch_shape = (jax.tree.leaves(inputs)[0].shape[0],)
        sd, cap, bs, mp = (
            int(table.seed),
            int(table._capacity),
            int(table.bucket_size),
            int(table.max_probes),
        )

        def _run_fused(f_mask: jax.Array | None) -> tuple[HashIdx, jax.Array]:
            act = jnp.ones(batch_shape, dtype=jnp.bool_) if f_mask is None else f_mask

            def _cuda_lk(fp_tbl, fill_tbl, t_tree, q_tree, a_m):
                return probe_bucketed_fused_cg(
                    fp_tbl,
                    fill_tbl,
                    t_tree,
                    q_tree,
                    a_m,
                    seed=sd,
                    capacity=cap,
                    bucket_size=bs,
                    max_probes=mp,
                    emit_hash_fields=False,
                )

            def _xla_lk(fp_tbl, fill_tbl, t_tree, q_tree, a_m):
                t_loc = replace(
                    table, fingerprints=fp_tbl, bucket_fill_levels=fill_tbl, table=t_tree
                )
                hidx, fnd = _lookup_parallel_from_probe(
                    t_loc, q_tree, _resolve_probe(t_loc, q_tree, None), a_m, assume_unique=True
                )
                return hidx.index, fnd

            flat, fnd = jax.lax.platform_dependent(
                table.fingerprints,
                table.bucket_fill_levels,
                table.table,
                inputs,
                act,
                cuda=_cuda_lk,
                default=_xla_lk,
            )
            return HashIdx(index=flat), fnd

        if filled is None:
            return _run_fused(None)
        if filled.ndim == 0:
            return jax.lax.cond(
                filled, lambda: _run_fused(None), lambda: _empty_lookup_result(batch_shape)
            )
        return _run_fused(filled)

    return _lookup_parallel_from_probe(
        table, inputs, _resolve_probe(table, inputs, probe), filled, assume_unique=assume_unique
    )


@partial(jax.jit, static_argnames=("assume_unique", "disabled"))
def _hashtable_lookup_parallel_with_probe_jit(
    table: HashTable,
    inputs: Any,
    filled: jax.Array | None,
    probe: HashTableProbe | None,
    assume_unique: bool,
    disabled: bool,
) -> tuple[HashIdx, jax.Array, HashTableProbe]:
    local_probe = _resolve_probe(table, inputs, probe)
    if disabled:
        idx, found = _empty_lookup_result(local_probe.index.shape)
    else:
        idx, found = _lookup_parallel_from_probe(
            table, inputs, local_probe, filled, assume_unique=assume_unique
        )
    return idx, found, local_probe


@jax.jit
def _hashtable_getitem_jit(table: HashTable, idx: HashIdx) -> Any:
    return tree_index(table.table, idx.index)


@jax.jit
def _read_slot_block(table: HashTable, slots: jax.Array) -> tuple[Any, ...]:
    # Return scalar device values directly. Slicing a gathered batch on the
    # host would submit a separate operation for every output again.
    return tuple(tree_index(table.table, slot) for slot in slots)
