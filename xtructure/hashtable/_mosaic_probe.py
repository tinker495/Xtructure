"""Read-only fused Mosaic GPU probe kernels (HT-1) for bucketed HashTable.

Provides two CUDA SM80+ Lane-semantics sub-warp cooperative-group kernels
(``cg_size == bucket_size in {8, 16, 32}``) that are 100% bit-identical to the
pure-XLA ``_hashtable_lookup_parallel_internal_xla`` path:

- ``probe_bucketed_cg``: coalesced fingerprint load + 1-cycle ``nvvm.vote_sync(ballot)``
  given precomputed ``(in_buckets, probe_steps, query_fps)`` (supports arbitrary key dtypes
  and reused ``HashTableProbe``).
- ``probe_bucketed_fused_cg``: 1-kernel fused in-register dual hash + cooperative-group probe
  for 32-bit-aligned integer keys, eliminating the separate XLA hash kernel and intermediate
  HBM traffic completely.
"""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
from jax.experimental.mosaic import gpu as mgpu
from jax.pallas import mosaic_gpu as plgpu

from ..core.dtype_facts import SIZE_DTYPE
from ..core.mosaic_utils import (
    can_use_fused_u32_hash,
    leaves_supported_by_mosaic,
    mlir_helpers,
    pack_leaf_for_mosaic,
    supports_mosaic_cuda,
)
from .constants import SLOT_IDX_DTYPE

_LANES = 128
_SUPPORTED_CG_SIZES = (8, 16, 32)


def can_use_mosaic_probe(table: Any, inputs: Any) -> bool:
    """Return True when SM80+ cooperative-group Mosaic probe supports this table and batch."""
    if not supports_mosaic_cuda():
        return False
    if int(table.bucket_size) not in _SUPPORTED_CG_SIZES:
        return False
    table_leaves = jax.tree.leaves(table.table)
    input_leaves = jax.tree.leaves(inputs)
    if not input_leaves or len(table_leaves) != len(input_leaves):
        return False
    if input_leaves[0].ndim == 0 or int(input_leaves[0].shape[0]) < 2:
        return False
    return leaves_supported_by_mosaic(table_leaves) and leaves_supported_by_mosaic(input_leaves)


def can_use_fused_bucketed_cg(table: Any, inputs: Any) -> bool:
    """Return True when the 1-kernel fused in-register hash + CG probe can run."""
    return can_use_mosaic_probe(table, inputs) and can_use_fused_u32_hash(inputs)


def _prepare_leaf_pairs(table_tree: Any, input_tree: Any):
    table_leaves = jax.tree.leaves(table_tree)
    input_leaves = jax.tree.leaves(input_tree)
    packed_t, packed_q, meta = [], [], []
    for tl, ql in zip(table_leaves, input_leaves):
        pt, is_flt, cols = pack_leaf_for_mosaic(tl)
        pq, _, _ = pack_leaf_for_mosaic(ql)
        packed_t.append(pt)
        packed_q.append(pq)
        meta.append((is_flt, cols))
    return tuple(packed_t), tuple(packed_q), tuple(meta)


def _emit_cg_probe_loop(
    h: dict[str, Any],
    *,
    fp_tbl: Any,
    fill_tbl: Any,
    t_refs: tuple[Any, ...],
    q_refs: tuple[Any, ...],
    leaf_meta: tuple[tuple[bool, int], ...],
    safe_qrow: Any,
    lane_in_group: Any,
    group_base_lane: Any,
    is_leader: Any,
    init_b: Any,
    init_out_s: Any,
    init_fnd: Any,
    init_running: Any,
    step: Any,
    qfp: Any,
    cg_size: int,
    cap_mask: int,
    max_probes: int,
) -> tuple[Any, Any, Any, Any]:
    """Emit warp-convergent CG probe loop returning ``(fin_bucket, fin_slot, fin_found, fin_probes)``."""
    ir, arith, memref, scf = h["ir"], h["arith"], h["memref"], h["scf"]
    i1, i32 = h["i1"], h["i32"]
    c1, c32, addr1 = h["c1"], h["c32"], h["addr1"]
    group_mask = (1 << cg_size) - 1 if cg_size < 32 else 0xFFFFFFFF

    # Keep all 32 warp lanes convergent around ballot_sync / shfl_idx_sync.
    wloop = scf.WhileOp(
        [i32, i32, i1, i32, i1],
        [init_b, init_out_s, init_fnd, c32(0), init_running],
    )
    wbef = wloop.before.blocks.append(i32, i32, i1, i32, i1)
    with ir.InsertionPoint(wbef):
        any_warp_run = arith.cmpi(
            arith.CmpIPredicate.ne, h["ballot_sync"](wbef.arguments[4]), c32(0)
        )
        scf.condition(any_warp_run, list(wbef.arguments))

    waft = wloop.after.blocks.append(i32, i32, i1, i32, i1)
    with ir.InsertionPoint(waft):
        cur_b, cur_os, cur_fnd, cur_pr, running = waft.arguments

        ld_if = scf.IfOp(running, [i32, i1], has_else=True)
        with ir.InsertionPoint(ld_if.then_block):
            fill = memref.load(fill_tbl, addr1(cur_b))
            flat_lane = arith.addi(arith.muli(cur_b, c32(cg_size)), lane_in_group)
            stored_fp = memref.load(fp_tbl, addr1(flat_lane))
            hit = arith.andi(
                arith.cmpi(arith.CmpIPredicate.ult, lane_in_group, fill),
                arith.cmpi(arith.CmpIPredicate.eq, stored_fp, qfp),
            )
            scf.yield_([fill, hit])
        with ir.InsertionPoint(ld_if.else_block):
            scf.yield_([c32(0), c1(False)])

        fill_v, hit_v = ld_if.results[0], ld_if.results[1]
        cg_ballot = arith.andi(
            arith.shrui(h["ballot_sync"](hit_v), group_base_lane),
            c32(group_mask),
        )

        # Leader verifies candidate matching slots in ascending slot order for exact bit-parity.
        has_cand = arith.andi(running, arith.cmpi(arith.CmpIPredicate.ne, cg_ballot, c32(0)))
        chk_if = scf.IfOp(arith.andi(has_cand, is_leader), [i1, i32], has_else=True)
        with ir.InsertionPoint(chk_if.then_block):
            base_flat = arith.muli(cur_b, c32(cg_size))
            cloop = scf.WhileOp([i32, i1, i32], [cg_ballot, c1(False), c32(0)])
            cbef = cloop.before.blocks.append(i32, i1, i32)
            with ir.InsertionPoint(cbef):
                bm, f_v, _ms = cbef.arguments
                cont = arith.andi(
                    arith.xori(f_v, c1(True)),
                    arith.cmpi(arith.CmpIPredicate.ne, bm, c32(0)),
                )
                scf.condition(cont, list(cbef.arguments))
            caft = cloop.after.blocks.append(i32, i1, i32)
            with ir.InsertionPoint(caft):
                bm, _fv, ms = caft.arguments
                s_off = h["cttz32"](bm)
                flat = arith.addi(base_flat, s_off)
                eq = h["emit_scalar_keys_equal"](t_refs, q_refs, leaf_meta, flat, safe_qrow)
                next_bm = arith.andi(bm, arith.subi(bm, c32(1)))
                scf.yield_([next_bm, eq, arith.select(eq, s_off, ms)])
            scf.yield_([cloop.results[1], cloop.results[2]])
        with ir.InsertionPoint(chk_if.else_block):
            scf.yield_([c1(False), c32(0)])

        ldr_packed = arith.ori(
            arith.shli(chk_if.results[1], c32(1)),
            arith.extui(i32, chk_if.results[0]),
        )
        cg_packed = h["shfl_idx_sync"](ldr_packed, group_base_lane)
        bkt_found = arith.cmpi(arith.CmpIPredicate.ne, arith.andi(cg_packed, c32(1)), c32(0))
        bkt_slot = arith.shrui(cg_packed, c32(1))

        bkt_full = arith.cmpi(arith.CmpIPredicate.eq, fill_v, c32(cg_size))
        can_adv = (
            arith.cmpi(arith.CmpIPredicate.ult, cur_pr, c32(max_probes - cg_size))
            if max_probes > cg_size
            else c1(False)
        )
        advance = arith.andi(
            running,
            arith.andi(arith.xori(bkt_found, c1(True)), arith.andi(bkt_full, can_adv)),
        )
        next_b = arith.select(advance, arith.andi(arith.addi(cur_b, step), c32(cap_mask)), cur_b)
        next_pr = arith.select(advance, arith.addi(cur_pr, c32(cg_size)), cur_pr)
        fin_slot = arith.select(bkt_found, bkt_slot, fill_v)
        next_os = arith.select(running, arith.select(advance, c32(0), fin_slot), cur_os)
        next_fnd = arith.select(running, bkt_found, cur_fnd)
        scf.yield_([next_b, next_os, next_fnd, next_pr, advance])

    return wloop.results[0], wloop.results[1], wloop.results[2], wloop.results[3]


def probe_bucketed_cg(
    fingerprints_tbl: jax.Array,
    bucket_fill_levels: jax.Array,
    table_tree: Any,
    input_tree: Any,
    in_buckets: jax.Array,
    in_slots: jax.Array,
    probe_steps: jax.Array,
    query_fps: jax.Array,
    in_founds: jax.Array,
    in_active: jax.Array,
    *,
    capacity: int,
    bucket_size: int,
    max_probes: int,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Sub-warp cooperative group fused probe (``cg_size == bucket_size in {8, 16, 32}``)."""
    cg_size = bucket_size
    queries_per_cta = _LANES // cg_size
    batch_size = int(in_buckets.shape[0])
    num_tiles = (batch_size + queries_per_cta - 1) // queries_per_cta
    packed_t, packed_q, leaf_meta = _prepare_leaf_pairs(table_tree, input_tree)
    n_leaves = len(packed_t)
    cap_mask = capacity - 1

    reader = plgpu.RefType(write=False)
    writer = plgpu.RefType(read=False)
    arg_types = (
        (reader, reader)
        + (reader,) * (2 * n_leaves)
        + (reader,) * 6
        + (writer,) * 4
        + (plgpu.Layout.WG_SPLAT(()),)
    )

    @plgpu.inline_mgpu(arg_types=arg_types)
    def body(ctx, *refs):
        del ctx
        h = mlir_helpers()
        arith, memref = h["arith"], h["memref"]
        i8, i32 = h["i8"], h["i32"]
        c1, c8, c32, addr1 = h["c1"], h["c8"], h["c32"], h["addr1"]

        fp_tbl, fill_tbl = refs[0], refs[1]
        t_refs = refs[2 : 2 + n_leaves]
        q_refs = refs[2 + n_leaves : 2 + 2 * n_leaves]
        base = 2 + 2 * n_leaves
        b_in, s_in, st_in, qfp_in, fnd_in, act_in = refs[base : base + 6]
        b_out, s_out, fnd_out, pr_out = refs[base + 6 : base + 10]
        tile = refs[base + 10].registers.item()

        tid = mgpu.thread_idx()
        lid = h["lane_id"]()
        group_in_cta = arith.shrui(tid, c32(cg_size.bit_length() - 1))
        lane_in_group = arith.andi(tid, c32(cg_size - 1))
        group_base_lane = arith.andi(lid, c32(32 - cg_size))
        is_leader = arith.cmpi(arith.CmpIPredicate.eq, lane_in_group, c32(0))

        qrow = arith.addi(arith.muli(tile, c32(queries_per_cta)), group_in_cta)
        in_bounds = arith.cmpi(arith.CmpIPredicate.ult, qrow, c32(batch_size))
        safe_qrow = arith.select(in_bounds, qrow, c32(0))
        q_addr = addr1(safe_qrow)

        init_b = memref.load(b_in, q_addr)
        init_s = memref.load(s_in, q_addr)
        init_fnd = arith.cmpi(arith.CmpIPredicate.ne, memref.load(fnd_in, q_addr), c8(0))
        init_act = arith.cmpi(arith.CmpIPredicate.ne, memref.load(act_in, q_addr), c8(0))
        step = memref.load(st_in, q_addr)
        qfp = memref.load(qfp_in, q_addr)
        init_running = arith.andi(
            in_bounds,
            arith.andi(init_act, arith.andi(arith.xori(init_fnd, c1(True)), c1(max_probes > 0))),
        )

        fin_b, fin_s, fin_fnd, fin_pr = _emit_cg_probe_loop(
            h,
            fp_tbl=fp_tbl,
            fill_tbl=fill_tbl,
            t_refs=t_refs,
            q_refs=q_refs,
            leaf_meta=leaf_meta,
            safe_qrow=safe_qrow,
            lane_in_group=lane_in_group,
            group_base_lane=group_base_lane,
            is_leader=is_leader,
            init_b=init_b,
            init_out_s=arith.extui(i32, init_s),
            init_fnd=init_fnd,
            init_running=init_running,
            step=step,
            qfp=qfp,
            cg_size=cg_size,
            cap_mask=cap_mask,
            max_probes=max_probes,
        )

        with mgpu.when(arith.andi(in_bounds, is_leader)):
            memref.store(fin_b, b_out, q_addr)
            memref.store(arith.trunci(i8, fin_s), s_out, q_addr)
            memref.store(arith.extui(i8, fin_fnd), fnd_out, q_addr)
            memref.store(fin_pr, pr_out, q_addr)

    def kernel(*all_refs):
        body(*all_refs, jax.lax.axis_index("tile"))

    out_b, out_s, out_f_u8, out_pr = plgpu.kernel(
        kernel,
        out_type=(
            jax.ShapeDtypeStruct((batch_size,), SIZE_DTYPE),
            jax.ShapeDtypeStruct((batch_size,), SLOT_IDX_DTYPE),
            jax.ShapeDtypeStruct((batch_size,), jnp.uint8),
            jax.ShapeDtypeStruct((batch_size,), SIZE_DTYPE),
        ),
        grid=(num_tiles,),
        grid_names=("tile",),
        compiler_params=plgpu.CompilerParams(lowering_semantics=mgpu.LoweringSemantics.Lane),
    )(
        fingerprints_tbl,
        bucket_fill_levels,
        *packed_t,
        *packed_q,
        in_buckets.astype(SIZE_DTYPE),
        in_slots.astype(SLOT_IDX_DTYPE),
        probe_steps.astype(SIZE_DTYPE),
        query_fps.astype(jnp.uint32),
        in_founds.astype(jnp.uint8),
        in_active.astype(jnp.uint8),
    )
    return out_b, out_s, out_f_u8.astype(jnp.bool_), out_pr


def probe_bucketed_fused_cg(
    fingerprints_tbl: jax.Array,
    bucket_fill_levels: jax.Array,
    table_tree: Any,
    input_tree: Any,
    in_active: jax.Array,
    *,
    seed: int,
    capacity: int,
    bucket_size: int,
    max_probes: int,
    emit_hash_fields: bool = False,
) -> tuple[jax.Array, ...]:
    """1-kernel fused in-register dual hash + CG probe on bucketed HashTable."""
    cg_size = bucket_size
    queries_per_cta = _LANES // cg_size
    packed_t, packed_q, leaf_meta = _prepare_leaf_pairs(table_tree, input_tree)
    leaf_cols = tuple(cols for _, cols in leaf_meta)
    batch_size = int(packed_q[0].shape[0])
    num_tiles = (batch_size + queries_per_cta - 1) // queries_per_cta
    n_leaves = len(packed_t)
    cap_mask = capacity - 1
    seed1 = seed & 0xFFFFFFFF
    seed2 = (seed ^ 0x9E3779B1) & 0xFFFFFFFF

    reader = plgpu.RefType(write=False)
    writer = plgpu.RefType(read=False)
    n_outs = 7 if emit_hash_fields else 2
    arg_types = (
        (reader, reader)
        + (reader,) * (2 * n_leaves)
        + (reader,)
        + (writer,) * n_outs
        + (plgpu.Layout.WG_SPLAT(()),)
    )

    @plgpu.inline_mgpu(arg_types=arg_types)
    def body(ctx, *refs):
        del ctx
        h = mlir_helpers()
        ir, arith, memref, scf = h["ir"], h["arith"], h["memref"], h["scf"]
        i8, i32 = h["i8"], h["i32"]
        c1, c8, c32, addr1 = h["c1"], h["c8"], h["c32"], h["addr1"]

        fp_tbl, fill_tbl = refs[0], refs[1]
        t_refs = refs[2 : 2 + n_leaves]
        q_refs = refs[2 + n_leaves : 2 + 2 * n_leaves]
        base = 2 + 2 * n_leaves
        act_in = refs[base]
        outs = refs[base + 1 : base + 1 + n_outs]
        tile = refs[base + 1 + n_outs].registers.item()

        tid = mgpu.thread_idx()
        lid = h["lane_id"]()
        group_in_cta = arith.shrui(tid, c32(cg_size.bit_length() - 1))
        lane_in_group = arith.andi(tid, c32(cg_size - 1))
        group_base_lane = arith.andi(lid, c32(32 - cg_size))
        is_leader = arith.cmpi(arith.CmpIPredicate.eq, lane_in_group, c32(0))

        qrow = arith.addi(arith.muli(tile, c32(queries_per_cta)), group_in_cta)
        in_bounds = arith.cmpi(arith.CmpIPredicate.ult, qrow, c32(batch_size))
        safe_qrow = arith.select(in_bounds, qrow, c32(0))
        q_addr = addr1(safe_qrow)

        init_act = arith.andi(
            in_bounds,
            arith.cmpi(arith.CmpIPredicate.ne, memref.load(act_in, q_addr), c8(0)),
        )

        # Leader hashes once per CG and broadcasts via 1-cycle shfl_idx_sync.
        need_hash = arith.andi(is_leader, in_bounds if emit_hash_fields else init_act)
        hash_if = scf.IfOp(need_hash, [i32, i32, i32], has_else=True)
        with ir.InsertionPoint(hash_if.then_block):
            h1, h2, fp = h["emit_hash_dual_u32_rows"](q_refs, leaf_cols, safe_qrow, seed1, seed2)
            ib = arith.andi(h1, c32(cap_mask))
            st = arith.ori(arith.andi(h2, c32(cap_mask)), c32(1))
            scf.yield_([ib, st, fp])
        with ir.InsertionPoint(hash_if.else_block):
            scf.yield_([c32(0), c32(1), c32(0)])

        init_b = h["shfl_idx_sync"](hash_if.results[0], group_base_lane)
        step = h["shfl_idx_sync"](hash_if.results[1], group_base_lane)
        qfp = h["shfl_idx_sync"](hash_if.results[2], group_base_lane)

        fin_b, fin_s, fin_fnd, fin_pr = _emit_cg_probe_loop(
            h,
            fp_tbl=fp_tbl,
            fill_tbl=fill_tbl,
            t_refs=t_refs,
            q_refs=q_refs,
            leaf_meta=leaf_meta,
            safe_qrow=safe_qrow,
            lane_in_group=lane_in_group,
            group_base_lane=group_base_lane,
            is_leader=is_leader,
            init_b=init_b,
            init_out_s=c32(0),
            init_fnd=c1(False),
            init_running=arith.andi(init_act, c1(max_probes > 0)),
            step=step,
            qfp=qfp,
            cg_size=cg_size,
            cap_mask=cap_mask,
            max_probes=max_probes,
        )

        with mgpu.when(arith.andi(in_bounds, is_leader)):
            if emit_hash_fields:
                memref.store(fin_b, outs[0], q_addr)
                memref.store(arith.trunci(i8, fin_s), outs[1], q_addr)
                memref.store(arith.extui(i8, fin_fnd), outs[2], q_addr)
                memref.store(fin_pr, outs[3], q_addr)
                memref.store(init_b, outs[4], q_addr)
                memref.store(step, outs[5], q_addr)
                memref.store(qfp, outs[6], q_addr)
            else:
                flat_out = arith.select(
                    init_act,
                    arith.addi(arith.muli(fin_b, c32(cg_size)), fin_s),
                    c32(0),
                )
                memref.store(flat_out, outs[0], q_addr)
                memref.store(arith.extui(i8, arith.andi(init_act, fin_fnd)), outs[1], q_addr)

    def kernel(*all_refs):
        body(*all_refs, jax.lax.axis_index("tile"))

    out_types: tuple[jax.ShapeDtypeStruct, ...] = (
        (
            jax.ShapeDtypeStruct((batch_size,), SIZE_DTYPE),
            jax.ShapeDtypeStruct((batch_size,), SLOT_IDX_DTYPE),
            jax.ShapeDtypeStruct((batch_size,), jnp.uint8),
            jax.ShapeDtypeStruct((batch_size,), SIZE_DTYPE),
            jax.ShapeDtypeStruct((batch_size,), SIZE_DTYPE),
            jax.ShapeDtypeStruct((batch_size,), SIZE_DTYPE),
            jax.ShapeDtypeStruct((batch_size,), jnp.uint32),
        )
        if emit_hash_fields
        else (
            jax.ShapeDtypeStruct((batch_size,), SIZE_DTYPE),
            jax.ShapeDtypeStruct((batch_size,), jnp.uint8),
        )
    )

    res = plgpu.kernel(
        kernel,
        out_type=out_types,
        grid=(num_tiles,),
        grid_names=("tile",),
        compiler_params=plgpu.CompilerParams(lowering_semantics=mgpu.LoweringSemantics.Lane),
    )(fingerprints_tbl, bucket_fill_levels, *packed_t, *packed_q, in_active.astype(jnp.uint8))

    if emit_hash_fields:
        return res[0], res[1], res[2].astype(jnp.bool_), res[3], res[4], res[5], res[6]
    return res[0], res[1].astype(jnp.bool_)
