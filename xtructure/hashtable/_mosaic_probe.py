"""Read-only fused Mosaic GPU probe kernels (HT-1) for bucketed HashTable.

Provides two CUDA SM80+ Lane-semantics kernels that are 100% bit-identical to the
pure-XLA ``_hashtable_lookup_parallel_internal`` path:
- ``probe_bucketed_scalar``: 1 thread per query (128 queries/warpgroup, zero warp syncs)
- ``probe_bucketed_cg``: sub-warp cooperative group (cg_size == bucket_size in {8, 16, 32})
  with coalesced fingerprint loads and 1-cycle ``nvvm.vote_sync(ballot)``.
"""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
from jax.experimental.mosaic import gpu as mgpu
from jax.pallas import mosaic_gpu as plgpu

from ..core.dtype_facts import SIZE_DTYPE
from ..core.mosaic_utils import (
    leaves_supported_by_mosaic,
    mlir_helpers,
    pack_leaf_for_mosaic,
    supports_mosaic_cuda,
)
from .constants import SLOT_IDX_DTYPE

_LANES = 128


def can_use_mosaic_probe(table: Any, inputs: Any) -> bool:
    if not supports_mosaic_cuda():
        return False
    table_leaves = jax.tree.leaves(table.table)
    input_leaves = jax.tree.leaves(inputs)
    if len(table_leaves) != len(input_leaves):
        return False
    return leaves_supported_by_mosaic(table_leaves) and leaves_supported_by_mosaic(input_leaves)


def _prepare_leaf_pairs(table_tree: Any, input_tree: Any):
    table_leaves = jax.tree.leaves(table_tree)
    input_leaves = jax.tree.leaves(input_tree)
    packed_t = []
    packed_q = []
    meta = []
    for tl, ql in zip(table_leaves, input_leaves):
        pt, is_flt, cols = pack_leaf_for_mosaic(tl)
        pq, _, _ = pack_leaf_for_mosaic(ql)
        packed_t.append(pt)
        packed_q.append(pq)
        meta.append((is_flt, cols))
    return tuple(packed_t), tuple(packed_q), tuple(meta)


def probe_bucketed_scalar(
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
    """1-thread-per-query fused probe kernel (bit-identical to XLA)."""
    batch_size = int(in_buckets.shape[0])
    num_tiles = (batch_size + _LANES - 1) // _LANES
    packed_t, packed_q, leaf_meta = _prepare_leaf_pairs(table_tree, input_tree)
    n_leaves = len(packed_t)

    in_founds_u8 = in_founds.astype(jnp.uint8)
    in_active_u8 = in_active.astype(jnp.uint8)
    in_slots_u8 = in_slots.astype(SLOT_IDX_DTYPE)
    cap_mask = capacity - 1

    reader = plgpu.RefType(write=False)
    writer = plgpu.RefType(read=False)

    # Arguments:
    # 0: fp_tbl, 1: fill_levels, 2..2+L-1: table_leaves,
    # 2+L..2+2L-1: query_leaves,
    # 2+2L: in_buckets, +1: in_slots, +2: steps, +3: query_fps, +4: in_founds, +5: in_active,
    # +6: out_buckets, +7: out_slots, +8: out_founds, +9: out_probes, +10: tile_idx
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
        ir, arith, memref, scf = h["ir"], h["arith"], h["memref"], h["scf"]
        i1, i8, i32 = h["i1"], h["i8"], h["i32"]
        c1, c8, c32, addr1 = h["c1"], h["c8"], h["c32"], h["addr1"]

        fp_tbl = refs[0]
        fill_tbl = refs[1]
        t_refs = refs[2 : 2 + n_leaves]
        q_refs = refs[2 + n_leaves : 2 + 2 * n_leaves]
        base = 2 + 2 * n_leaves
        b_in, s_in, st_in, qfp_in, fnd_in, act_in = refs[base : base + 6]
        b_out, s_out, fnd_out, pr_out = refs[base + 6 : base + 10]
        tile = refs[base + 10].registers.item()

        qrow = arith.addi(arith.muli(tile, c32(_LANES)), mgpu.thread_idx())
        in_bounds = arith.cmpi(arith.CmpIPredicate.ult, qrow, c32(batch_size))

        with mgpu.when(in_bounds):
            q_addr = addr1(qrow)
            init_b = memref.load(b_in, q_addr)
            init_s = memref.load(s_in, q_addr)
            init_fnd_u8 = memref.load(fnd_in, q_addr)
            init_act_u8 = memref.load(act_in, q_addr)
            init_fnd = arith.cmpi(arith.CmpIPredicate.ne, init_fnd_u8, c8(0))
            init_act = arith.cmpi(arith.CmpIPredicate.ne, init_act_u8, c8(0))

            run_probe = arith.andi(
                init_act,
                arith.andi(
                    arith.xori(init_fnd, c1(True)),
                    c1(max_probes > 0),
                ),
            )

            if_op = scf.IfOp(run_probe, [i32, i8, i8, i32], has_else=True)
            with ir.InsertionPoint(if_op.then_block):
                step = memref.load(st_in, q_addr)
                qfp = memref.load(qfp_in, q_addr)

                # Outer probe while loop: carry = (bucket, out_slot_i32, found_i1, probes_i32, done_i1)
                wloop = scf.WhileOp(
                    [i32, i32, i1, i32, i1],
                    [init_b, c32(0), c1(False), c32(0), c1(False)],
                )
                before_blk = wloop.before.blocks.append(i32, i32, i1, i32, i1)
                with ir.InsertionPoint(before_blk):
                    done_v = before_blk.arguments[4]
                    scf.condition(arith.xori(done_v, c1(True)), list(before_blk.arguments))

                after_blk = wloop.after.blocks.append(i32, i32, i1, i32, i1)
                with ir.InsertionPoint(after_blk):
                    cur_b, cur_os, cur_fnd, cur_pr, _ = after_blk.arguments
                    fill = memref.load(fill_tbl, addr1(cur_b))
                    base_flat = arith.muli(cur_b, c32(bucket_size))

                    # Inner slot loop: carry = (slot_off, found_in_bkt, match_slot)
                    iloop = scf.WhileOp([i32, i1, i32], [c32(0), c1(False), c32(0)])
                    ibef = iloop.before.blocks.append(i32, i1, i32)
                    with ir.InsertionPoint(ibef):
                        s_off, f_in, m_s = ibef.arguments
                        cont_s = arith.andi(
                            arith.xori(f_in, c1(True)),
                            arith.cmpi(arith.CmpIPredicate.ult, s_off, fill),
                        )
                        scf.condition(cont_s, [s_off, f_in, m_s])

                    iaft = iloop.after.blocks.append(i32, i1, i32)
                    with ir.InsertionPoint(iaft):
                        s_off, f_in, m_s = iaft.arguments
                        flat = arith.addi(base_flat, s_off)
                        stored_fp = memref.load(fp_tbl, addr1(flat))
                        fp_eq = arith.cmpi(arith.CmpIPredicate.eq, stored_fp, qfp)
                        cmp_if = scf.IfOp(fp_eq, [i1], has_else=True)
                        with ir.InsertionPoint(cmp_if.then_block):
                            key_eq = h["emit_scalar_keys_equal"](
                                t_refs, q_refs, leaf_meta, flat, qrow
                            )
                            scf.yield_([key_eq])
                        with ir.InsertionPoint(cmp_if.else_block):
                            scf.yield_([c1(False)])
                        matched = cmp_if.result
                        next_m = arith.select(matched, s_off, m_s)
                        scf.yield_([arith.addi(s_off, c32(1)), matched, next_m])

                    bkt_found = iloop.results[1]
                    bkt_slot = iloop.results[2]

                    bkt_full = arith.cmpi(arith.CmpIPredicate.eq, fill, c32(bucket_size))
                    can_adv = (
                        arith.cmpi(
                            arith.CmpIPredicate.ult,
                            cur_pr,
                            c32(max_probes - bucket_size),
                        )
                        if max_probes > bucket_size
                        else c1(False)
                    )
                    advance = arith.andi(
                        arith.xori(bkt_found, c1(True)),
                        arith.andi(bkt_full, can_adv),
                    )
                    next_b = arith.select(
                        advance,
                        arith.andi(arith.addi(cur_b, step), c32(cap_mask)),
                        cur_b,
                    )
                    next_pr = arith.select(advance, arith.addi(cur_pr, c32(bucket_size)), cur_pr)
                    fin_slot = arith.select(bkt_found, bkt_slot, fill)
                    next_os = arith.select(advance, c32(0), fin_slot)
                    next_done = arith.xori(advance, c1(True))
                    scf.yield_([next_b, next_os, bkt_found, next_pr, next_done])

                res_b = wloop.results[0]
                res_s_u8 = arith.trunci(i8, wloop.results[1])
                res_f_u8 = arith.extui(i8, wloop.results[2])
                res_pr = wloop.results[3]
                scf.yield_([res_b, res_s_u8, res_f_u8, res_pr])

            with ir.InsertionPoint(if_op.else_block):
                scf.yield_([init_b, init_s, init_fnd_u8, c32(0)])

            memref.store(if_op.results[0], b_out, q_addr)
            memref.store(if_op.results[1], s_out, q_addr)
            memref.store(if_op.results[2], fnd_out, q_addr)
            memref.store(if_op.results[3], pr_out, q_addr)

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
        in_slots_u8,
        probe_steps.astype(SIZE_DTYPE),
        query_fps.astype(jnp.uint32),
        in_founds_u8,
        in_active_u8,
    )
    return out_b, out_s, out_f_u8.astype(jnp.bool_), out_pr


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
    """Sub-warp cooperative group fused probe (cg_size == bucket_size in {8, 16, 32}).

    All ``cg_size`` lanes load the bucket's contiguous fingerprints in one coalesced
    transaction and find fingerprint hits via 1-cycle ``nvvm.vote_sync(ballot)``.
    Bit-identical to ``probe_bucketed_scalar`` and XLA.
    """
    if bucket_size not in (8, 16, 32):
        return probe_bucketed_scalar(
            fingerprints_tbl,
            bucket_fill_levels,
            table_tree,
            input_tree,
            in_buckets,
            in_slots,
            probe_steps,
            query_fps,
            in_founds,
            in_active,
            capacity=capacity,
            bucket_size=bucket_size,
            max_probes=max_probes,
        )

    cg_size = bucket_size
    queries_per_cta = _LANES // cg_size
    batch_size = int(in_buckets.shape[0])
    num_tiles = (batch_size + queries_per_cta - 1) // queries_per_cta
    packed_t, packed_q, leaf_meta = _prepare_leaf_pairs(table_tree, input_tree)
    n_leaves = len(packed_t)

    in_founds_u8 = in_founds.astype(jnp.uint8)
    in_active_u8 = in_active.astype(jnp.uint8)
    in_slots_u8 = in_slots.astype(SLOT_IDX_DTYPE)
    cap_mask = capacity - 1
    group_mask = (1 << cg_size) - 1 if cg_size < 32 else 0xFFFFFFFF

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
        ir, arith, memref, scf = h["ir"], h["arith"], h["memref"], h["scf"]
        i1, i8, i32 = h["i1"], h["i8"], h["i32"]
        c1, c8, c32, addr1 = h["c1"], h["c8"], h["c32"], h["addr1"]

        fp_tbl = refs[0]
        fill_tbl = refs[1]
        t_refs = refs[2 : 2 + n_leaves]
        q_refs = refs[2 + n_leaves : 2 + 2 * n_leaves]
        base = 2 + 2 * n_leaves
        b_in, s_in, st_in, qfp_in, fnd_in, act_in = refs[base : base + 6]
        b_out, s_out, fnd_out, pr_out = refs[base + 6 : base + 10]
        tile = refs[base + 10].registers.item()

        tid = mgpu.thread_idx()
        lid = h["lane_id"]()
        cg_shift_bits = cg_size.bit_length() - 1
        group_in_cta = arith.shrui(tid, c32(cg_shift_bits))
        lane_in_group = arith.andi(tid, c32(cg_size - 1))
        group_base_lane = arith.andi(lid, c32(32 - cg_size))
        is_leader = arith.cmpi(arith.CmpIPredicate.eq, lane_in_group, c32(0))

        qrow = arith.addi(arith.muli(tile, c32(queries_per_cta)), group_in_cta)
        in_bounds = arith.cmpi(arith.CmpIPredicate.ult, qrow, c32(batch_size))
        safe_qrow = arith.select(in_bounds, qrow, c32(0))
        q_addr = addr1(safe_qrow)

        init_b = memref.load(b_in, q_addr)
        init_s = memref.load(s_in, q_addr)
        init_fnd_u8 = memref.load(fnd_in, q_addr)
        init_act_u8 = memref.load(act_in, q_addr)
        step = memref.load(st_in, q_addr)
        qfp = memref.load(qfp_in, q_addr)

        init_fnd = arith.cmpi(arith.CmpIPredicate.ne, init_fnd_u8, c8(0))
        init_act = arith.cmpi(arith.CmpIPredicate.ne, init_act_u8, c8(0))
        init_running = arith.andi(
            in_bounds,
            arith.andi(
                init_act,
                arith.andi(arith.xori(init_fnd, c1(True)), c1(max_probes > 0)),
            ),
        )
        init_out_s = arith.extui(i32, init_s)

        # Warp-convergent outer while loop: ALL 32 lanes stay in lockstep for ballot_sync!
        wloop = scf.WhileOp(
            [i32, i32, i1, i32, i1],
            [init_b, init_out_s, init_fnd, c32(0), init_running],
        )
        wbef = wloop.before.blocks.append(i32, i32, i1, i32, i1)
        with ir.InsertionPoint(wbef):
            run_v = wbef.arguments[4]
            any_warp_run = arith.cmpi(arith.CmpIPredicate.ne, h["ballot_sync"](run_v), c32(0))
            scf.condition(any_warp_run, list(wbef.arguments))

        waft = wloop.after.blocks.append(i32, i32, i1, i32, i1)
        with ir.InsertionPoint(waft):
            cur_b, cur_os, cur_fnd, cur_pr, running = waft.arguments

            # Safe load only for running groups (predicated without vote_sync inside)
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

            fill_v = ld_if.results[0]
            hit_v = ld_if.results[1]

            # 1-cycle warp-convergent ballot across all 32 lanes, sliced to this CG!
            full_ballot = h["ballot_sync"](hit_v)
            cg_ballot = arith.andi(
                arith.shrui(full_ballot, group_base_lane),
                c32(group_mask),
            )

            # Leader checks candidate matching slots in ascending slot order (exact bit-parity)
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
                    # Clear lowest set bit: bm & (bm - 1)
                    next_bm = arith.andi(bm, arith.subi(bm, c32(1)))
                    scf.yield_([next_bm, eq, arith.select(eq, s_off, ms)])
                scf.yield_([cloop.results[1], cloop.results[2]])
            with ir.InsertionPoint(chk_if.else_block):
                scf.yield_([c1(False), c32(0)])

            # Broadcast leader's (found, slot) to all lanes in the CG (warp-convergent shfl!)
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
            next_b = arith.select(
                advance, arith.andi(arith.addi(cur_b, step), c32(cap_mask)), cur_b
            )
            next_pr = arith.select(advance, arith.addi(cur_pr, c32(cg_size)), cur_pr)
            fin_slot = arith.select(bkt_found, bkt_slot, fill_v)
            next_os = arith.select(running, arith.select(advance, c32(0), fin_slot), cur_os)
            next_fnd = arith.select(running, bkt_found, cur_fnd)
            scf.yield_([next_b, next_os, next_fnd, next_pr, advance])

        # Only leader lane of each in-bounds CG writes results
        with mgpu.when(arith.andi(in_bounds, is_leader)):
            memref.store(wloop.results[0], b_out, q_addr)
            memref.store(arith.trunci(i8, wloop.results[1]), s_out, q_addr)
            memref.store(arith.extui(i8, wloop.results[2]), fnd_out, q_addr)
            memref.store(wloop.results[3], pr_out, q_addr)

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
        in_slots_u8,
        probe_steps.astype(SIZE_DTYPE),
        query_fps.astype(jnp.uint32),
        in_founds_u8,
        in_active_u8,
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
    """1-kernel fused in-register dual hash + cg_size==bucket_size probe on coupled HashTable.

    Eliminates XLA hash kernel, ``uint32ed`` materialization, and intermediate HBM traffic
    while staying 100% bit-identical to ``get_new_idx_byterized_batched`` + XLA probe!
    """
    cg_size = bucket_size
    queries_per_cta = _LANES // cg_size
    packed_t, packed_q, leaf_meta = _prepare_leaf_pairs(table_tree, input_tree)
    leaf_cols = tuple(cols for _, cols in leaf_meta)
    batch_size = int(packed_q[0].shape[0])
    num_tiles = (batch_size + queries_per_cta - 1) // queries_per_cta
    n_leaves = len(packed_t)
    in_active_u8 = in_active.astype(jnp.uint8)
    cap_mask = capacity - 1
    group_mask = (1 << cg_size) - 1 if cg_size < 32 else 0xFFFFFFFF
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
        i1, i8, i32 = h["i1"], h["i8"], h["i32"]
        c1, c8, c32, addr1 = h["c1"], h["c8"], h["c32"], h["addr1"]

        fp_tbl = refs[0]
        fill_tbl = refs[1]
        t_refs = refs[2 : 2 + n_leaves]
        q_refs = refs[2 + n_leaves : 2 + 2 * n_leaves]
        base = 2 + 2 * n_leaves
        act_in = refs[base]
        outs = refs[base + 1 : base + 1 + n_outs]
        tile = refs[base + 1 + n_outs].registers.item()

        tid = mgpu.thread_idx()
        lid = h["lane_id"]()
        cg_shift_bits = cg_size.bit_length() - 1
        group_in_cta = arith.shrui(tid, c32(cg_shift_bits))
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
        init_running = arith.andi(init_act, c1(max_probes > 0))

        wloop = scf.WhileOp(
            [i32, i32, i1, i32, i1],
            [init_b, c32(0), c1(False), c32(0), init_running],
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
                    scf.yield_(
                        [arith.andi(bm, arith.subi(bm, c32(1))), eq, arith.select(eq, s_off, ms)]
                    )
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
            next_b = arith.select(
                advance, arith.andi(arith.addi(cur_b, step), c32(cap_mask)), cur_b
            )
            next_pr = arith.select(advance, arith.addi(cur_pr, c32(cg_size)), cur_pr)
            fin_slot = arith.select(bkt_found, bkt_slot, fill_v)
            next_os = arith.select(running, arith.select(advance, c32(0), fin_slot), cur_os)
            next_fnd = arith.select(running, bkt_found, cur_fnd)
            scf.yield_([next_b, next_os, next_fnd, next_pr, advance])

        with mgpu.when(arith.andi(in_bounds, is_leader)):
            fin_b = wloop.results[0]
            fin_s = wloop.results[1]
            fin_fnd = wloop.results[2]
            fin_pr = wloop.results[3]
            flat_out = arith.select(
                init_act,
                arith.addi(arith.muli(fin_b, c32(cg_size)), fin_s),
                c32(0),
            )
            if emit_hash_fields:
                memref.store(fin_b, outs[0], q_addr)
                memref.store(arith.trunci(i8, fin_s), outs[1], q_addr)
                memref.store(arith.extui(i8, fin_fnd), outs[2], q_addr)
                memref.store(fin_pr, outs[3], q_addr)
                memref.store(init_b, outs[4], q_addr)
                memref.store(step, outs[5], q_addr)
                memref.store(qfp, outs[6], q_addr)
            else:
                memref.store(flat_out, outs[0], q_addr)
                memref.store(arith.extui(i8, arith.andi(init_act, fin_fnd)), outs[1], q_addr)

    def kernel(*all_refs):
        body(*all_refs, jax.lax.axis_index("tile"))

    if emit_hash_fields:
        out_types: tuple[jax.ShapeDtypeStruct, ...] = (
            jax.ShapeDtypeStruct((batch_size,), SIZE_DTYPE),
            jax.ShapeDtypeStruct((batch_size,), SLOT_IDX_DTYPE),
            jax.ShapeDtypeStruct((batch_size,), jnp.uint8),
            jax.ShapeDtypeStruct((batch_size,), SIZE_DTYPE),
            jax.ShapeDtypeStruct((batch_size,), SIZE_DTYPE),
            jax.ShapeDtypeStruct((batch_size,), SIZE_DTYPE),
            jax.ShapeDtypeStruct((batch_size,), jnp.uint32),
        )
    else:
        out_types = (
            jax.ShapeDtypeStruct((batch_size,), SIZE_DTYPE),
            jax.ShapeDtypeStruct((batch_size,), jnp.uint8),
        )

    res = plgpu.kernel(
        kernel,
        out_type=out_types,
        grid=(num_tiles,),
        grid_names=("tile",),
        compiler_params=plgpu.CompilerParams(lowering_semantics=mgpu.LoweringSemantics.Lane),
    )(fingerprints_tbl, bucket_fill_levels, *packed_t, *packed_q, in_active_u8)

    if emit_hash_fields:
        return res[0], res[1], res[2].astype(jnp.bool_), res[3], res[4], res[5], res[6]
    return res[0], res[1].astype(jnp.bool_)
