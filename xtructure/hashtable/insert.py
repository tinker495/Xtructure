"""Insertion helpers for HashTable."""

from __future__ import annotations

import os
from dataclasses import replace
from functools import partial
from typing import TYPE_CHECKING, Any

import jax
import jax.numpy as jnp

from ..core.dtype_facts import SIZE_DTYPE
from ..numpy import update_on_condition, where_no_broadcast
from .constants import SLOT_IDX_DTYPE
from .hash_utils import _compute_unique_mask_from_uint32eds
from .lookup import (
    _can_probe_next,
    _can_use_fused_bucketed_cg,
    _hashtable_lookup_bucket_jit,
    _resolve_probe,
    _resolve_slots,
)
from .types import BucketIdx, HashIdx, HashTableProbe, ResolvedHashSlots

if TYPE_CHECKING:
    from .table import HashTable


def _allocate_initial_bucket_slots(
    table: HashTable,
    index: BucketIdx,
    updatable: jax.Array,
) -> tuple[jax.Array, jax.Array]:
    """Allocate every candidate that fits in its lookup-selected bucket.

    Parallel lookup leaves each missing value at the first free slot of a
    non-full bucket.  The legacy insert loop then elects one writer for that
    slot, advances the losers by one slot, sorts the entire batch again, and
    repeats.  When every bucket has enough remaining slots, those repeated
    rounds are exactly equivalent to assigning candidates their stable rank
    within the bucket in one sort.

    Returns the ranked slots (batch order, SIZE_DTYPE — may exceed
    bucket_size for overflowing candidates) and a scalar indicating whether
    all active candidates fit. Callers route overflow batches to the
    bucket-level probe allocator, which warm-starts from these slots.
    """
    batch_size = index.index.shape[0]
    batch_idx = jnp.arange(batch_size, dtype=jnp.uint32)
    sentinel = jnp.uint32(0xFFFFFFFF)
    bucket_keys = jnp.where(updatable, index.index.astype(jnp.uint32), sentinel)

    use_2key = os.environ.get("XTRUCTURE_HT_INSERT_MODE", "mosaic_atomic") == "xla_2key"
    if use_2key:
        sorted_buckets, sorted_batch_idx = jax.lax.sort(
            (bucket_keys, batch_idx), dimension=0, num_keys=2, is_stable=False
        )
    else:
        sorted_buckets, sorted_batch_idx = jax.lax.sort(
            (bucket_keys, batch_idx), dimension=0, is_stable=True
        )
    valid_sorted = sorted_buckets != sentinel
    group_starts = jnp.concatenate(
        [jnp.array([True]), sorted_buckets[1:] != sorted_buckets[:-1]], axis=0
    )
    sorted_positions = jnp.arange(batch_size, dtype=SIZE_DTYPE)
    start_positions = jnp.where(group_starts, sorted_positions, SIZE_DTYPE(0))
    group_start_positions = jax.lax.cummax(start_positions, axis=0)
    rank_in_bucket = sorted_positions - group_start_positions

    safe_buckets = jnp.where(valid_sorted, sorted_buckets, jnp.uint32(table._capacity))
    first_free = table.bucket_fill_levels[safe_buckets]
    ranked_slots = first_free + rank_in_bucket
    fits_sorted = jnp.logical_or(~valid_sorted, ranked_slots < table.bucket_size)
    all_fit = jnp.all(fits_sorted)

    slots = jnp.zeros((batch_size,), dtype=SIZE_DTYPE)
    slots = slots.at[sorted_batch_idx].set(ranked_slots)
    return slots, all_fit


def _allocate_bucket_slots(
    table: HashTable,
    index: BucketIdx,
    probe_steps: jax.Array,
    updatable: jax.Array,
    initial_slots: jax.Array,
    initial_probes: jax.Array,
) -> tuple[BucketIdx, jax.Array]:
    """Allocate stable per-bucket ranks and probe only bucket overflows.

    Warm-starts from the ranked slots of :func:`_allocate_initial_bucket_slots`
    and carries forward ``initial_probes`` already spent by lookup so no key can
    be placed at a probe depth ``>= max_probes`` that lookup would never visit.
    """
    batch_size = index.index.shape[0]
    batch_idx = jnp.arange(batch_size, dtype=jnp.uint32)
    sentinel = jnp.uint32(0xFFFFFFFF)
    capacity = SIZE_DTYPE(table._capacity)
    capacity_mask = capacity - SIZE_DTYPE(1)
    bucket_size = SIZE_DTYPE(table.bucket_size)
    max_probes = SIZE_DTYPE(table.max_probes)
    probe_steps = jnp.asarray(probe_steps, dtype=SIZE_DTYPE)
    probe_count = jnp.asarray(initial_probes, dtype=SIZE_DTYPE)

    pending = jnp.asarray(updatable, dtype=jnp.bool_) & (probe_count < max_probes)
    accepted = pending & (initial_slots < bucket_size)
    slots = jnp.where(accepted, initial_slots, index.slot_index.astype(SIZE_DTYPE))
    can_advance = _can_probe_next(probe_count, max_probes, bucket_size)
    overflow = pending & ~accepted & (initial_slots >= bucket_size) & can_advance
    buckets = jnp.where(overflow, (index.index + probe_steps) & capacity_mask, index.index)
    probe_count = jnp.where(overflow, probe_count + bucket_size, probe_count)
    pending = overflow
    assigned = accepted

    def _cond(
        carry: tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array],
    ) -> jax.Array:
        _, _, pending, _, _ = carry
        return jnp.any(pending)

    def _body(
        carry: tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array],
    ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
        buckets, slots, pending, assigned, probe_count = carry
        bucket_keys = jnp.where(updatable, buckets, sentinel)
        use_2key = os.environ.get("XTRUCTURE_HT_INSERT_MODE", "mosaic_atomic") == "xla_2key"
        if use_2key:
            sorted_buckets, perm = jax.lax.sort(
                (bucket_keys, batch_idx), dimension=0, num_keys=2, is_stable=False
            )
        else:
            sorted_buckets, perm = jax.lax.sort(
                (bucket_keys, batch_idx), dimension=0, is_stable=True
            )
        sorted_pending = pending[perm]
        sorted_assigned = assigned[perm]
        valid_sorted = sorted_buckets != sentinel

        group_starts = jnp.concatenate(
            [jnp.array([True]), sorted_buckets[1:] != sorted_buckets[:-1]], axis=0
        )
        group_id = jnp.cumsum(group_starts.astype(jnp.int32)) - 1
        assigned_per_group = (
            jnp.zeros((batch_size,), dtype=SIZE_DTYPE)
            .at[group_id]
            .add(sorted_assigned.astype(SIZE_DTYPE))
        )

        pending_prefix = jnp.cumsum(sorted_pending.astype(SIZE_DTYPE))
        prefix_before = pending_prefix - sorted_pending.astype(SIZE_DTYPE)
        group_base_marks = jnp.where(group_starts, prefix_before, SIZE_DTYPE(0))
        group_base = jax.lax.associative_scan(jnp.maximum, group_base_marks)
        pending_rank = pending_prefix - group_base - SIZE_DTYPE(1)

        safe_buckets = jnp.where(valid_sorted, sorted_buckets, capacity)
        first_free = table.bucket_fill_levels[safe_buckets]
        rank_offset = assigned_per_group[group_id] + pending_rank
        proposed_slots = first_free + rank_offset
        sorted_probe_count = probe_count[perm]
        accepted_sorted = (
            sorted_pending & (proposed_slots < bucket_size) & (sorted_probe_count < max_probes)
        )

        accepted = jnp.zeros_like(pending).at[perm].set(accepted_sorted)
        proposed = jnp.zeros((batch_size,), dtype=SIZE_DTYPE).at[perm].set(proposed_slots)
        slots = jnp.where(accepted, proposed, slots)
        assigned = assigned | accepted

        can_advance = _can_probe_next(probe_count, max_probes, bucket_size)
        overflow = pending & ~accepted & (proposed >= bucket_size) & can_advance
        buckets = jnp.where(overflow, (buckets + probe_steps) & capacity_mask, buckets)
        probe_count = jnp.where(overflow, probe_count + bucket_size, probe_count)
        return buckets, slots, overflow, assigned, probe_count

    buckets, slots, _, assigned, _ = jax.lax.while_loop(
        _cond,
        _body,
        (buckets, slots, pending, assigned, probe_count),
    )
    return (
        BucketIdx(index=buckets, slot_index=slots.astype(SLOT_IDX_DTYPE)),
        jnp.logical_and(updatable, ~assigned),
    )


@jax.jit
def _hashtable_insert_jit(table: HashTable, input: Any) -> tuple[HashTable, jax.Array, HashIdx]:
    idx, found, fingerprint = _hashtable_lookup_bucket_jit(table, input)
    flat = idx.index * SIZE_DTYPE(table.bucket_size) + idx.slot_index
    slot_u32 = idx.slot_index.astype(SIZE_DTYPE)
    can_insert = (
        ~found
        & (SIZE_DTYPE(table.max_probes) > SIZE_DTYPE(0))
        & (slot_u32 < SIZE_DTYPE(table.bucket_size))
        & (slot_u32 >= table.bucket_fill_levels[idx.index])
    )

    def _insert():
        return replace(
            table,
            table=jax.tree.map(lambda s, v: s.at[flat].set(v), table.table, input),
            fingerprints=table.fingerprints.at[flat].set(fingerprint),
            bucket_fill_levels=table.bucket_fill_levels.at[idx.index].add(SIZE_DTYPE(1)),
            size=table.size + 1,
        )

    return jax.lax.cond(can_insert, _insert, lambda: table), can_insert, HashIdx(index=flat)


def _hashtable_parallel_insert_internal(
    table: HashTable,
    inputs: Any,
    probe_steps: jax.Array,
    index: BucketIdx,
    updatable: jax.Array,
    fingerprints: jax.Array,
    initial_probes: jax.Array,
) -> tuple[HashTable, BucketIdx, jax.Array]:
    updatable = jnp.logical_and(updatable, initial_probes < SIZE_DTYPE(table.max_probes))
    insert_mode = os.environ.get("XTRUCTURE_HT_INSERT_MODE", "xla")
    if insert_mode == "mosaic_atomic":
        from ._mosaic_insert import can_use_mosaic_insert_coupled, insert_bucketed_atomic

        if can_use_mosaic_insert_coupled(table, inputs):
            cap = int(table._capacity)
            bsize = int(table.bucket_size)
            mprobes = int(table.max_probes)

            def _cuda_ins(fp_tbl, fill_tbl, tbl_tree, inp_tree, b_in, st_in, qfp_in, pr_in, upd_in):
                return insert_bucketed_atomic(
                    fp_tbl,
                    fill_tbl,
                    tbl_tree,
                    inp_tree,
                    b_in,
                    st_in,
                    qfp_in,
                    pr_in,
                    upd_in,
                    capacity=cap,
                    bucket_size=bsize,
                    max_probes=mprobes,
                )

            def _xla_ins(fp_tbl, fill_tbl, tbl_tree, inp_tree, b_in, st_in, qfp_in, pr_in, upd_in):
                tbl_arg = replace(
                    table,
                    fingerprints=fp_tbl,
                    bucket_fill_levels=fill_tbl,
                    table=tbl_tree,
                )
                tbl_out, out_bkt, out_succ = _hashtable_parallel_insert_internal_xla(
                    tbl_arg,
                    inp_tree,
                    st_in,
                    BucketIdx(index=b_in, slot_index=jnp.zeros_like(b_in, dtype=SLOT_IDX_DTYPE)),
                    upd_in,
                    qfp_in,
                    pr_in,
                )
                return (
                    tbl_out.fingerprints,
                    tbl_out.bucket_fill_levels,
                    tbl_out.table,
                    out_bkt.index,
                    out_bkt.slot_index,
                    out_succ,
                )

            new_fp, new_fill, new_tree, out_b, out_s, successful = jax.lax.platform_dependent(
                table.fingerprints,
                table.bucket_fill_levels,
                table.table,
                inputs,
                index.index,
                probe_steps,
                fingerprints.astype(jnp.uint32),
                initial_probes,
                updatable,
                cuda=_cuda_ins,
                default=_xla_ins,
            )
            new_size = table.size + jnp.sum(successful, dtype=SIZE_DTYPE)
            new_table = replace(
                table,
                table=new_tree,
                fingerprints=new_fp,
                bucket_fill_levels=new_fill,
                size=new_size,
            )
            return new_table, BucketIdx(index=out_b, slot_index=out_s), successful

    return _hashtable_parallel_insert_internal_xla(
        table, inputs, probe_steps, index, updatable, fingerprints, initial_probes
    )


def _hashtable_parallel_insert_internal_xla(
    table: HashTable,
    inputs: Any,
    probe_steps: jax.Array,
    index: BucketIdx,
    updatable: jax.Array,
    fingerprints: jax.Array,
    initial_probes: jax.Array,
) -> tuple[HashTable, BucketIdx, jax.Array]:
    updatable = jnp.logical_and(updatable, initial_probes < SIZE_DTYPE(table.max_probes))
    initial_slots, all_fit = _allocate_initial_bucket_slots(table, index, updatable)
    index, pending = jax.lax.cond(
        all_fit,
        lambda: (
            BucketIdx(index=index.index, slot_index=initial_slots.astype(SLOT_IDX_DTYPE)),
            jnp.zeros_like(updatable, dtype=jnp.bool_),
        ),
        lambda: _allocate_bucket_slots(
            table, index, probe_steps, updatable, initial_slots, initial_probes
        ),
    )

    successful = jnp.logical_and(updatable, jnp.logical_not(pending))
    successful = jnp.logical_and(successful, index.slot_index < table.bucket_size)
    flat_indices = index.index * SIZE_DTYPE(table.bucket_size) + index.slot_index.astype(SIZE_DTYPE)

    # Both allocators assign distinct slots to successful writers.
    # A zero-leaf Xtructurable has no batch axis and contributes no writes.
    buffers, structure = jax.tree.flatten(table.table)
    new_buffers, new_fingerprints = update_on_condition(
        (buffers, table.fingerprints),
        flat_indices,
        successful,
        (jax.tree.leaves(inputs), fingerprints.astype(jnp.uint32)),
        unique_indices=True,
    )
    new_bucket_fill_levels = table.bucket_fill_levels.at[index.index].add(
        successful.astype(SIZE_DTYPE)
    )
    new_size = table.size + jnp.sum(successful, dtype=SIZE_DTYPE)

    table = replace(
        table,
        table=structure.unflatten(new_buffers),
        fingerprints=new_fingerprints,
        bucket_fill_levels=new_bucket_fill_levels,
        size=new_size,
    )
    return table, index, successful


def _commit_resolved_slots(
    table: HashTable,
    inputs: Any,
    idx: BucketIdx,
    found: jax.Array,
    unique_filled: jax.Array,
    steps: jax.Array,
    fingerprints: jax.Array,
    initial_probes: jax.Array,
) -> tuple[HashTable, jax.Array, jax.Array, BucketIdx]:
    updatable = jnp.logical_and(~found, unique_filled)

    updated_table, inserted_idx, inserted = _hashtable_parallel_insert_internal(
        table, inputs, steps, idx, updatable, fingerprints, initial_probes
    )

    placed = where_no_broadcast(found, idx, inserted_idx)
    return updated_table, inserted, unique_filled & (found | inserted), placed


def _empty_insert_result(
    table: HashTable, batch_shape: tuple[int, ...]
) -> tuple[HashTable, jax.Array, jax.Array, HashIdx]:
    empty = jnp.zeros(batch_shape, dtype=jnp.bool_)
    return table, empty, empty, HashIdx(index=jnp.zeros(batch_shape, dtype=SIZE_DTYPE))


@jax.jit
def _parallel_insert_resolved_jit(
    table: HashTable, inputs: Any, slots: ResolvedHashSlots, filled: jax.Array
) -> tuple[HashTable, jax.Array, jax.Array, HashIdx]:
    idx = BucketIdx(
        index=jnp.where(filled, slots.bucket.index, slots.initial_bucket),
        slot_index=jnp.where(filled, slots.bucket.slot_index, SLOT_IDX_DTYPE(0)),
    )
    probes = jnp.where(filled, slots.probes, SIZE_DTYPE(0))
    updated, inserted, present, placed = _commit_resolved_slots(
        table, inputs, idx, slots.found | ~filled, filled, slots.step, slots.fingerprint, probes
    )
    flat = placed.index * SIZE_DTYPE(table.bucket_size) + placed.slot_index
    # The unique insertion contract maps masked lanes to the first representative.
    return updated, inserted, present, HashIdx(index=jnp.where(filled, flat, flat[:1]))


@partial(jax.jit, static_argnames=("batch_shape", "assume_unique"))
def _hashtable_parallel_insert_jit(
    table: HashTable,
    inputs: Any,
    batch_shape: tuple[int, ...],
    filled: jax.Array | None,
    probe: HashTableProbe | None,
    assume_unique: bool,
) -> tuple[HashTable, jax.Array, jax.Array, HashIdx]:
    def _process_insert(filled_mask: jax.Array):
        if assume_unique and probe is None and _can_use_fused_bucketed_cg(table, inputs):
            from ._mosaic_probe import probe_bucketed_fused_cg

            sd, cap, bs, mp = (
                int(table.seed),
                int(table._capacity),
                int(table.bucket_size),
                int(table.max_probes),
            )

            def _cuda_fp(fp_tbl, fill_tbl, t_tree, q_tree, act_m):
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

            def _xla_fp(fp_tbl, fill_tbl, t_tree, q_tree, act_m):
                t_loc = replace(
                    table, fingerprints=fp_tbl, bucket_fill_levels=fill_tbl, table=t_tree
                )
                sl = _resolve_slots(
                    t_loc, q_tree, _resolve_probe(t_loc, q_tree), act_m, unique_filled=act_m
                )
                return (
                    sl.bucket.index,
                    sl.bucket.slot_index,
                    sl.found,
                    sl.probes,
                    sl.initial_bucket,
                    sl.step,
                    sl.fingerprint,
                )

            ob, os_, of, op, _ib, st, fp = jax.lax.platform_dependent(
                table.fingerprints,
                table.bucket_fill_levels,
                table.table,
                inputs,
                filled_mask,
                cuda=_cuda_fp,
                default=_xla_fp,
            )
            updated_table, inserted, present, placed = _commit_resolved_slots(
                table,
                inputs,
                BucketIdx(index=ob, slot_index=os_),
                of | ~filled_mask,
                filled_mask,
                st,
                fp,
                op,
            )
            flat = placed.index * SIZE_DTYPE(table.bucket_size) + placed.slot_index
            return (
                updated_table,
                inserted,
                present,
                HashIdx(index=jnp.where(filled_mask, flat, flat[:1])),
            )

        local_probe = _resolve_probe(table, inputs, probe)
        if assume_unique:
            unique_filled = filled_mask
            representative_indices = jnp.where(
                filled_mask,
                jnp.arange(filled_mask.shape[0], dtype=jnp.int32),
                0,
            )
        else:
            unique_filled, representative_indices = _compute_unique_mask_from_uint32eds(
                uint32eds=local_probe.uint32ed,
                filled=filled_mask,
                row_hash=local_probe.fingerprint,
            )

        slots = _resolve_slots(table, inputs, local_probe, filled_mask, unique_filled=unique_filled)
        updated_table, inserted, present, placed = _commit_resolved_slots(
            table,
            inputs,
            slots.bucket,
            slots.found,
            unique_filled,
            slots.step,
            slots.fingerprint,
            slots.probes,
        )
        indices = placed.index[representative_indices] * SIZE_DTYPE(table.bucket_size)
        indices += placed.slot_index[representative_indices]
        return updated_table, inserted, present, HashIdx(index=indices)

    if filled is None:
        return _process_insert(jnp.ones(batch_shape, dtype=jnp.bool_))
    if filled.ndim == 0:
        return jax.lax.cond(
            filled,
            lambda: _process_insert(jnp.ones(batch_shape, dtype=jnp.bool_)),
            lambda: _empty_insert_result(table, batch_shape),
        )
    return _process_insert(filled)
