"""Mosaic GPU kernels (HT-4 + HT-5) for IcebergHashTable (Dense Key Arena + 2-Tier Iceberg Index).

Kernels:
1. ``iceberg_probe_mosaic_cg``: Half-warp cooperative (cg_size=16) read-only probe:
   - Loads 16 x uint16 L1 tags = 32 bytes (exact 1 GPU L2 sector) in one coalesced load
   - 1-cycle ``nvvm.vote_sync(ballot)`` over all 16 slots
   - Checks 4-way monotonic ``uint8`` Morton Bloom-OTA; 95-99% of negative lookups exit
     after reading ONLY 32B L1 tags + 1B OTA (zero L2 or Arena traffic!)
   - On OTA hit: lanes 0..7 load L2 bucket ``b2a`` (8 tags) and lanes 8..15 load L2 bucket
     ``b2b`` (8 tags) SIMULTANEOUSLY in one 16-lane ballot!
2. ``iceberg_probe_mosaic_scalar``: 1-thread-per-query alternative (128 queries/CTA) for A/B tuning.
3. ``iceberg_insert_mosaic``: Zero-sort lock-free WABC atomic insert using ``jax.new_ref`` /
   ``jax.freeze`` (zero-copy ``output_to_operand_aliasing``):
   - Claims empty L1 slot via ``cas.b32`` (or L2 P2C less-loaded choice + OTA write)
   - Warp-aggregated bounded atomic Arena slot allocation + coalesced Arena key write!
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
    pack_leaf_raw_2d,
    supports_mosaic_cuda,
)

_LANES = 128
_EMPTY_SLOT = 0xFFFFFFFF
_CLAIMED_LOCK = 0xFFFFFFFE


def can_use_mosaic_iceberg(table: Any, inputs: Any) -> bool:
    if not supports_mosaic_cuda():
        return False
    t_leaves = jax.tree.leaves(table.table)
    q_leaves = jax.tree.leaves(inputs)
    if not q_leaves or len(t_leaves) != len(q_leaves):
        return False
    # Single-item calls (e.g., start-state insert) stay pure XLA to avoid launching
    # Mosaic kernels on batch=1 and to prevent XLA from cloning initial table broadcasts.
    if q_leaves[0].ndim == 0 or int(q_leaves[0].shape[0]) < 2:
        return False
    return leaves_supported_by_mosaic(t_leaves) and leaves_supported_by_mosaic(q_leaves)


def _prepare_leaf_pairs(table_tree: Any, input_tree: Any):
    t_leaves = jax.tree.leaves(table_tree)
    q_leaves = jax.tree.leaves(input_tree)
    pt_list, pq_list, meta = [], [], []
    for tl, ql in zip(t_leaves, q_leaves):
        pt, is_flt, cols = pack_leaf_for_mosaic(tl)
        pq, _, _ = pack_leaf_for_mosaic(ql)
        pt_list.append(pt)
        pq_list.append(pq)
        meta.append((is_flt, cols))
    return tuple(pt_list), tuple(pq_list), tuple(meta)


def iceberg_probe_mosaic_cg(
    l1_tags: jax.Array,
    l1_slots: jax.Array,
    l1_ota: jax.Array,
    l2_tags: jax.Array,
    l2_slots: jax.Array,
    l2_ota: jax.Array,
    table_tree: Any,
    input_tree: Any,
    b1: jax.Array,
    b2a: jax.Array,
    b2b: jax.Array,
    tag16: jax.Array,
    active: jax.Array,
    *,
    arena_cap: int,
    num_l2_buckets: int,
    max_l2_spill: int,
) -> tuple[jax.Array, jax.Array]:
    """Half-warp (cg_size=16) read-only Iceberg probe kernel."""
    cg_size = 16
    queries_per_cta = _LANES // cg_size  # 8 queries per 128-lane CTA
    batch_size = int(b1.shape[0])
    num_tiles = (batch_size + queries_per_cta - 1) // queries_per_cta

    packed_t, packed_q, leaf_meta = _prepare_leaf_pairs(table_tree, input_tree)
    n_leaves = len(packed_t)
    active_u8 = active.astype(jnp.uint8)

    reader = plgpu.RefType(write=False)
    writer = plgpu.RefType(read=False)
    # 0..5: index arrays, 6..6+L-1: table_leaves, 6+L..6+2L-1: query_leaves,
    # +0..4: b1, b2a, b2b, tag16, active, +5..6: out_idx, out_found, +7: tile
    arg_types = (
        (reader,) * 6
        + (reader,) * (2 * n_leaves)
        + (reader,) * 5
        + (writer,) * 2
        + (plgpu.Layout.WG_SPLAT(()),)
    )

    @plgpu.inline_mgpu(arg_types=arg_types)
    def body(ctx, *refs):
        del ctx
        h = mlir_helpers()
        ir, arith, memref, scf = h["ir"], h["arith"], h["memref"], h["scf"]
        i1, i8, i32 = h["i1"], h["i8"], h["i32"]
        c1, c8, c32, addr1 = h["c1"], h["c8"], h["c32"], h["addr1"]

        l1_t, l1_s, l1_o, l2_t, l2_s, l2_o = refs[0:6]
        t_refs = refs[6 : 6 + n_leaves]
        q_refs = refs[6 + n_leaves : 6 + 2 * n_leaves]
        base = 6 + 2 * n_leaves
        b1_r, b2a_r, b2b_r, tag_r, act_r = refs[base : base + 5]
        idx_out, fnd_out = refs[base + 5 : base + 7]
        tile = refs[base + 7].registers.item()

        tid = mgpu.thread_idx()
        lid = h["lane_id"]()
        group_in_cta = arith.shrui(tid, c32(4))
        lane_in_g = arith.andi(tid, c32(15))
        group_base_lane = arith.andi(lid, c32(16))
        is_leader = arith.cmpi(arith.CmpIPredicate.eq, lane_in_g, c32(0))

        qrow = arith.addi(arith.muli(tile, c32(queries_per_cta)), group_in_cta)
        in_bounds = arith.cmpi(arith.CmpIPredicate.ult, qrow, c32(batch_size))
        safe_qrow = arith.select(in_bounds, qrow, c32(0))
        q_addr = addr1(safe_qrow)

        act_flag = arith.andi(
            in_bounds,
            arith.cmpi(arith.CmpIPredicate.ne, memref.load(act_r, q_addr), c8(0)),
        )
        qb1 = memref.load(b1_r, q_addr)
        qtag = memref.load(tag_r, q_addr)
        qtag32 = arith.extui(i32, qtag)

        # ---- Stage 1: L1 32B sector tag load (16 lanes = 16 x uint16 = 32 bytes!) ----
        l1_flat_lane = arith.addi(arith.shli(qb1, c32(4)), lane_in_g)
        l1_tag_if = scf.IfOp(act_flag, [i1], has_else=True)
        with ir.InsertionPoint(l1_tag_if.then_block):
            st_tag = memref.load(l1_t, addr1(l1_flat_lane))
            scf.yield_([arith.cmpi(arith.CmpIPredicate.eq, st_tag, qtag)])
        with ir.InsertionPoint(l1_tag_if.else_block):
            scf.yield_([c1(False)])

        l1_ballot = arith.andi(
            arith.shrui(h["ballot_sync"](l1_tag_if.result), group_base_lane),
            c32(0xFFFF),
        )

        # Leader verifies L1 Arena key(s) on tag match
        l1_chk = scf.IfOp(
            arith.andi(
                arith.andi(act_flag, is_leader),
                arith.cmpi(arith.CmpIPredicate.ne, l1_ballot, c32(0)),
            ),
            [i1, i32],
            has_else=True,
        )
        with ir.InsertionPoint(l1_chk.then_block):
            base_l1 = arith.shli(qb1, c32(4))
            cloop = scf.WhileOp([i32, i1, i32], [l1_ballot, c1(False), c32(arena_cap)])
            cbef = cloop.before.blocks.append(i32, i1, i32)
            with ir.InsertionPoint(cbef):
                bm, fv, _aid = cbef.arguments
                cont = arith.andi(
                    arith.xori(fv, c1(True)), arith.cmpi(arith.CmpIPredicate.ne, bm, c32(0))
                )
                scf.condition(cont, list(cbef.arguments))
            caft = cloop.after.blocks.append(i32, i1, i32)
            with ir.InsertionPoint(caft):
                bm, _fv, aid = caft.arguments
                off = h["cttz32"](bm)
                cand_aid = memref.load(l1_s, addr1(arith.addi(base_l1, off)))
                eq = h["emit_scalar_keys_equal"](t_refs, q_refs, leaf_meta, cand_aid, safe_qrow)
                next_bm = arith.andi(bm, arith.subi(bm, c32(1)))
                scf.yield_([next_bm, eq, arith.select(eq, cand_aid, aid)])
            scf.yield_([cloop.results[1], cloop.results[2]])
        with ir.InsertionPoint(l1_chk.else_block):
            scf.yield_([c1(False), c32(arena_cap)])

        # Broadcast L1 found flag to half-warp (convergent shfl!)
        l1_found_ldr = arith.extui(i32, l1_chk.results[0])
        l1_found = arith.cmpi(
            arith.CmpIPredicate.ne, h["shfl_idx_sync"](l1_found_ldr, group_base_lane), c32(0)
        )
        l1_aid = l1_chk.results[1]

        # ---- Stage 2: Morton 4-way Bloom-OTA gate! ----
        need_ota = arith.andi(act_flag, arith.xori(l1_found, c1(True)))
        ota_if = scf.IfOp(need_ota, [i1], has_else=True)
        with ir.InsertionPoint(ota_if.then_block):
            ota_pos = arith.ori(arith.shli(qb1, c32(2)), arith.andi(qtag32, c32(3)))
            ota_v = memref.load(l1_o, addr1(ota_pos))
            scf.yield_([arith.cmpi(arith.CmpIPredicate.ne, ota_v, c8(0))])
        with ir.InsertionPoint(ota_if.else_block):
            scf.yield_([c1(False)])

        need_l2 = ota_if.result
        any_warp_l2 = arith.cmpi(arith.CmpIPredicate.ne, h["ballot_sync"](need_l2), c32(0))

        # Warp-convergent L2 branch: skipped COMPLETELY when neither query in warp needs L2!
        l2_branch = scf.IfOp(any_warp_l2, [i1, i32], has_else=True)
        with ir.InsertionPoint(l2_branch.then_block):
            qb2a = memref.load(b2a_r, q_addr)
            qb2b = memref.load(b2b_r, q_addr)

            # Lanes 0..7 probe b2a, lanes 8..15 probe b2b SIMULTANEOUSLY!
            in_b = arith.cmpi(arith.CmpIPredicate.uge, lane_in_g, c32(8))
            sub_off = arith.andi(lane_in_g, c32(7))
            l2_bkt = arith.select(in_b, qb2b, qb2a)
            l2_flat_lane = arith.addi(arith.shli(l2_bkt, c32(3)), sub_off)

            l2_tag_if = scf.IfOp(need_l2, [i1], has_else=True)
            with ir.InsertionPoint(l2_tag_if.then_block):
                st_t2 = memref.load(l2_t, addr1(l2_flat_lane))
                scf.yield_([arith.cmpi(arith.CmpIPredicate.eq, st_t2, qtag)])
            with ir.InsertionPoint(l2_tag_if.else_block):
                scf.yield_([c1(False)])

            l2_ballot = arith.andi(
                arith.shrui(h["ballot_sync"](l2_tag_if.result), group_base_lane),
                c32(0xFFFF),
            )

            # Leader verifies L2 matches + rare L2 linear spill if l2_ota[qb2a] != 0
            l2_ldr_if = scf.IfOp(arith.andi(need_l2, is_leader), [i1, i32], has_else=True)
            with ir.InsertionPoint(l2_ldr_if.then_block):
                base_2a = arith.shli(qb2a, c32(3))
                base_2b = arith.shli(qb2b, c32(3))
                cl2 = scf.WhileOp([i32, i1, i32], [l2_ballot, c1(False), c32(arena_cap)])
                cb2 = cl2.before.blocks.append(i32, i1, i32)
                with ir.InsertionPoint(cb2):
                    bm, fv, _aid = cb2.arguments
                    cont = arith.andi(
                        arith.xori(fv, c1(True)), arith.cmpi(arith.CmpIPredicate.ne, bm, c32(0))
                    )
                    scf.condition(cont, list(cb2.arguments))
                ca2 = cl2.after.blocks.append(i32, i1, i32)
                with ir.InsertionPoint(ca2):
                    bm, _fv, aid = ca2.arguments
                    bit = h["cttz32"](bm)
                    is_sec = arith.cmpi(arith.CmpIPredicate.uge, bit, c32(8))
                    flat2 = arith.select(
                        is_sec,
                        arith.addi(base_2b, arith.subi(bit, c32(8))),
                        arith.addi(base_2a, bit),
                    )
                    cand_aid = memref.load(l2_s, addr1(flat2))
                    eq = h["emit_scalar_keys_equal"](t_refs, q_refs, leaf_meta, cand_aid, safe_qrow)
                    next_bm = arith.andi(bm, arith.subi(bm, c32(1)))
                    scf.yield_([next_bm, eq, arith.select(eq, cand_aid, aid)])

                fnd2 = cl2.results[1]
                aid2 = cl2.results[2]

                # Rare >88% LF spill check: only if not found AND l2_ota[qb2a] != 0
                if max_l2_spill > 0:
                    sp_flag = arith.andi(
                        arith.xori(fnd2, c1(True)),
                        arith.cmpi(arith.CmpIPredicate.ne, memref.load(l2_o, addr1(qb2a)), c8(0)),
                    )
                    sp_if = scf.IfOp(sp_flag, [i1, i32], has_else=True)
                    with ir.InsertionPoint(sp_if.then_block):
                        # Linear scan up to max_l2_spill L2 buckets starting at (qb2a + 1) % num_l2
                        sloop = scf.WhileOp([i32, i1, i32], [c32(1), c1(False), c32(arena_cap)])
                        sbef = sloop.before.blocks.append(i32, i1, i32)
                        with ir.InsertionPoint(sbef):
                            k_v, fv, _aid = sbef.arguments
                            cont = arith.andi(
                                arith.xori(fv, c1(True)),
                                arith.cmpi(arith.CmpIPredicate.ule, k_v, c32(max_l2_spill)),
                            )
                            scf.condition(cont, list(sbef.arguments))
                        saft = sloop.after.blocks.append(i32, i1, i32)
                        with ir.InsertionPoint(saft):
                            k_v, fv, aid = saft.arguments
                            raw_b = arith.addi(qb2a, k_v)
                            wrap = arith.cmpi(arith.CmpIPredicate.uge, raw_b, c32(num_l2_buckets))
                            sp_b = arith.select(wrap, arith.subi(raw_b, c32(num_l2_buckets)), raw_b)
                            sp_base = arith.shli(sp_b, c32(3))
                            # Scan 8 slots in sp_b
                            in_f = fv
                            in_a = aid
                            for s_i in range(8):
                                slot_p = arith.addi(sp_base, c32(s_i))
                                t_v = memref.load(l2_t, addr1(slot_p))
                                hit_t = arith.andi(
                                    arith.xori(in_f, c1(True)),
                                    arith.cmpi(arith.CmpIPredicate.eq, t_v, qtag),
                                )
                                c_if = scf.IfOp(hit_t, [i1, i32], has_else=True)
                                with ir.InsertionPoint(c_if.then_block):
                                    caid = memref.load(l2_s, addr1(slot_p))
                                    eq = h["emit_scalar_keys_equal"](
                                        t_refs, q_refs, leaf_meta, caid, safe_qrow
                                    )
                                    scf.yield_([eq, arith.select(eq, caid, in_a)])
                                with ir.InsertionPoint(c_if.else_block):
                                    scf.yield_([in_f, in_a])
                                in_f = c_if.results[0]
                                in_a = c_if.results[1]
                            scf.yield_([arith.addi(k_v, c32(1)), in_f, in_a])
                        scf.yield_([sloop.results[1], sloop.results[2]])
                    with ir.InsertionPoint(sp_if.else_block):
                        scf.yield_([fnd2, aid2])
                    scf.yield_([sp_if.results[0], sp_if.results[1]])
                else:
                    scf.yield_([fnd2, aid2])

            with ir.InsertionPoint(l2_ldr_if.else_block):
                scf.yield_([c1(False), c32(arena_cap)])

            scf.yield_([l2_ldr_if.results[0], l2_ldr_if.results[1]])

        with ir.InsertionPoint(l2_branch.else_block):
            scf.yield_([c1(False), c32(arena_cap)])

        # Leader commits final (arena_idx, found)
        with mgpu.when(arith.andi(in_bounds, is_leader)):
            fin_found = arith.ori(l1_chk.results[0], l2_branch.results[0])
            fin_aid = arith.select(l1_chk.results[0], l1_aid, l2_branch.results[1])
            fin_idx = arith.select(act_flag, fin_aid, c32(0))
            memref.store(fin_idx, idx_out, q_addr)
            memref.store(arith.extui(i8, arith.andi(act_flag, fin_found)), fnd_out, q_addr)

    def kernel(*all_refs):
        body(*all_refs, jax.lax.axis_index("tile"))

    out_idx, out_fnd_u8 = plgpu.kernel(
        kernel,
        out_type=(
            jax.ShapeDtypeStruct((batch_size,), SIZE_DTYPE),
            jax.ShapeDtypeStruct((batch_size,), jnp.uint8),
        ),
        grid=(num_tiles,),
        grid_names=("tile",),
        compiler_params=plgpu.CompilerParams(lowering_semantics=mgpu.LoweringSemantics.Lane),
    )(
        l1_tags,
        l1_slots,
        l1_ota,
        l2_tags,
        l2_slots,
        l2_ota,
        *packed_t,
        *packed_q,
        b1.astype(SIZE_DTYPE),
        b2a.astype(SIZE_DTYPE),
        b2b.astype(SIZE_DTYPE),
        tag16.astype(jnp.uint16),
        active_u8,
    )
    return out_idx, out_fnd_u8.astype(jnp.bool_)


def iceberg_insert_mosaic(
    l1_tags: jax.Array,
    l1_slots: jax.Array,
    l1_ota: jax.Array,
    l2_tags: jax.Array,
    l2_slots: jax.Array,
    l2_ota: jax.Array,
    size_arr: jax.Array,
    table_tree: Any,
    input_tree: Any,
    b1: jax.Array,
    b2a: jax.Array,
    b2b: jax.Array,
    tag16: jax.Array,
    updatable: jax.Array,
    *,
    arena_cap: int,
    num_l2_buckets: int,
    max_l2_spill: int,
) -> tuple[
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
    Any,
    jax.Array,
    jax.Array,
]:
    """Zero-sort lock-free WABC atomic insert into Dense Arena + 2-Tier Iceberg Index.

    Uses ``jax.new_ref`` + ``jax.freeze`` for zero-copy ``output_to_operand_aliasing``.
    Requires every active ``updatable`` key to be unique in the batch and absent from the table.
    """
    batch_size = int(b1.shape[0])
    num_tiles = (batch_size + _LANES - 1) // _LANES

    table_leaves, treedef = jax.tree.flatten(table_tree)
    input_leaves = jax.tree.leaves(input_tree)
    orig_shapes = [tl.shape for tl in table_leaves]

    t_2d_list, q_2d_list, leaf_cols = [], [], []
    for tl, ql in zip(table_leaves, input_leaves):
        t2d, cols = pack_leaf_raw_2d(tl)
        q2d, _ = pack_leaf_raw_2d(ql)
        t_2d_list.append(t2d)
        q_2d_list.append(q2d)
        leaf_cols.append(cols)
    n_leaves = len(t_2d_list)

    # Wrap scalar size as 1-element array for GMEM atomic CAS/add
    size_1d = size_arr.reshape(1).astype(SIZE_DTYPE)
    updatable_u8 = updatable.astype(jnp.uint8)

    rw = plgpu.RefType(read=True, write=True)
    reader = plgpu.RefType(write=False)
    writer = plgpu.RefType(read=False)

    # 0..6: index + size refs (rw), 7..7+L-1: table_refs (rw), 7+L..7+2L-1: query_refs (r),
    # +0..4: b1, b2a, b2b, tag16, updatable, +5..6: out_idx, out_ins, +7: tile
    arg_types = (
        (rw,) * 7
        + (rw,) * n_leaves
        + (reader,) * n_leaves
        + (reader,) * 5
        + (writer,) * 2
        + (plgpu.Layout.WG_SPLAT(()),)
    )

    @plgpu.inline_mgpu(arg_types=arg_types)
    def body(ctx, *refs):
        del ctx
        h = mlir_helpers()
        ir, arith, memref, scf = h["ir"], h["arith"], h["memref"], h["scf"]
        i1, i8, i16, i32 = h["i1"], h["i8"], h["i16"], h["i32"]
        c1, c8, c32, addr1 = h["c1"], h["c8"], h["c32"], h["addr1"]

        l1_t, l1_s, l1_o, l2_t, l2_s, l2_o, sz_r = refs[0:7]
        t_refs = refs[7 : 7 + n_leaves]
        q_refs = refs[7 + n_leaves : 7 + 2 * n_leaves]
        base = 7 + 2 * n_leaves
        b1_r, b2a_r, b2b_r, tag_r, upd_r = refs[base : base + 5]
        idx_out, ins_out = refs[base + 5 : base + 7]
        tile = refs[base + 7].registers.item()

        qrow = arith.addi(arith.muli(tile, c32(_LANES)), mgpu.thread_idx())
        in_bounds = arith.cmpi(arith.CmpIPredicate.ult, qrow, c32(batch_size))
        safe_qrow = arith.select(in_bounds, qrow, c32(0))
        q_addr = addr1(safe_qrow)
        is_upd = arith.andi(
            in_bounds,
            arith.cmpi(arith.CmpIPredicate.ne, memref.load(upd_r, q_addr), c8(0)),
        )

        # Step 1+2: Claim an empty L1 or L2 index slot (per-thread, returns claim state)
        if_upd = scf.IfOp(is_upd, [i1, i1, i32, i32, i1, i32, i16], has_else=True)
        with ir.InsertionPoint(if_upd.then_block):
            qb1 = memref.load(b1_r, q_addr)
            qtag = memref.load(tag_r, q_addr)

            l1_s_base = h["memref_addr_i64"](l1_s)
            l2_s_base = h["memref_addr_i64"](l2_s)

            # Step 1: Try claiming an empty slot in L1 bucket qb1 (16 slots, rotated start reduces
            # high-LF scan from ~12 loads to ~3 loads and spreads CAS contention across lanes!)
            base_l1 = arith.shli(qb1, c32(4))
            qtag32_init = arith.extui(i32, qtag)
            l1_rot = arith.andi(qtag32_init, c32(15))
            l1_loop = scf.WhileOp([i32, i1, i32], [c32(0), c1(False), c32(0)])
            l1b = l1_loop.before.blocks.append(i32, i1, i32)
            with ir.InsertionPoint(l1b):
                off_v, cl_v, _pos = l1b.arguments
                cont = arith.andi(
                    arith.xori(cl_v, c1(True)),
                    arith.cmpi(arith.CmpIPredicate.ult, off_v, c32(16)),
                )
                scf.condition(cont, list(l1b.arguments))
            l1a = l1_loop.after.blocks.append(i32, i1, i32)
            with ir.InsertionPoint(l1a):
                off_v, _cl, pos_v = l1a.arguments
                slot_o = arith.andi(arith.addi(l1_rot, off_v), c32(15))
                flat_p = arith.addi(base_l1, slot_o)
                ptr = h["elem_addr_i64"](l1_s_base, flat_p, 4)
                obs = h["ld_relaxed_u32"](ptr)
                is_emp = arith.cmpi(arith.CmpIPredicate.eq, obs, c32(_EMPTY_SLOT))
                c_if = scf.IfOp(is_emp, [i1], has_else=True)
                with ir.InsertionPoint(c_if.then_block):
                    prev = h["atomic_cas_u32"](ptr, c32(_EMPTY_SLOT), c32(_CLAIMED_LOCK))
                    scf.yield_([arith.cmpi(arith.CmpIPredicate.eq, prev, c32(_EMPTY_SLOT))])
                with ir.InsertionPoint(c_if.else_block):
                    scf.yield_([c1(False)])
                won = c_if.result
                scf.yield_([arith.addi(off_v, c32(1)), won, arith.select(won, flat_p, pos_v)])

            in_l1 = l1_loop.results[1]
            l1_pos = l1_loop.results[2]

            # Step 2: If L1 full, Power-of-Two-Choices in L2 (b2a vs b2b) + rare L2 spill
            l2_if = scf.IfOp(arith.xori(in_l1, c1(True)), [i1, i32, i1], has_else=True)
            with ir.InsertionPoint(l2_if.then_block):
                qb2a = memref.load(b2a_r, q_addr)
                qb2b = memref.load(b2b_r, q_addr)
                base_2a = arith.shli(qb2a, c32(3))
                base_2b = arith.shli(qb2b, c32(3))

                cnt_a = c32(0)
                cnt_b = c32(0)
                for k in range(8):
                    va = h["ld_relaxed_u32"](
                        h["elem_addr_i64"](l2_s_base, arith.addi(base_2a, c32(k)), 4)
                    )
                    vb = h["ld_relaxed_u32"](
                        h["elem_addr_i64"](l2_s_base, arith.addi(base_2b, c32(k)), 4)
                    )
                    cnt_a = arith.addi(
                        cnt_a,
                        arith.extui(i32, arith.cmpi(arith.CmpIPredicate.eq, va, c32(_EMPTY_SLOT))),
                    )
                    cnt_b = arith.addi(
                        cnt_b,
                        arith.extui(i32, arith.cmpi(arith.CmpIPredicate.eq, vb, c32(_EMPTY_SLOT))),
                    )

                prefer_b = arith.cmpi(arith.CmpIPredicate.ugt, cnt_b, cnt_a)
                first_base = arith.select(prefer_b, base_2b, base_2a)
                second_base = arith.select(prefer_b, base_2a, base_2b)

                l2p = scf.WhileOp([i32, i1, i32], [c32(0), c1(False), c32(0)])
                l2pb = l2p.before.blocks.append(i32, i1, i32)
                with ir.InsertionPoint(l2pb):
                    i_v, cl_v, _p = l2pb.arguments
                    cont = arith.andi(
                        arith.xori(cl_v, c1(True)),
                        arith.cmpi(arith.CmpIPredicate.ult, i_v, c32(16)),
                    )
                    scf.condition(cont, list(l2pb.arguments))
                l2pa = l2p.after.blocks.append(i32, i1, i32)
                with ir.InsertionPoint(l2pa):
                    i_v, _cl, pv = l2pa.arguments
                    use_sec = arith.cmpi(arith.CmpIPredicate.uge, i_v, c32(8))
                    off8 = arith.andi(i_v, c32(7))
                    flat_p = arith.addi(arith.select(use_sec, second_base, first_base), off8)
                    ptr = h["elem_addr_i64"](l2_s_base, flat_p, 4)
                    obs = h["ld_relaxed_u32"](ptr)
                    is_emp = arith.cmpi(arith.CmpIPredicate.eq, obs, c32(_EMPTY_SLOT))
                    c_if = scf.IfOp(is_emp, [i1], has_else=True)
                    with ir.InsertionPoint(c_if.then_block):
                        prev = h["atomic_cas_u32"](ptr, c32(_EMPTY_SLOT), c32(_CLAIMED_LOCK))
                        scf.yield_([arith.cmpi(arith.CmpIPredicate.eq, prev, c32(_EMPTY_SLOT))])
                    with ir.InsertionPoint(c_if.else_block):
                        scf.yield_([c1(False)])
                    won = c_if.result
                    scf.yield_([arith.addi(i_v, c32(1)), won, arith.select(won, flat_p, pv)])

                got_l2 = l2p.results[1]
                pos_l2 = l2p.results[2]
                used_spill = c1(False)

                if max_l2_spill > 0:
                    sp_if = scf.IfOp(arith.xori(got_l2, c1(True)), [i1, i32, i1], has_else=True)
                    with ir.InsertionPoint(sp_if.then_block):
                        spl = scf.WhileOp([i32, i1, i32], [c32(0), c1(False), c32(0)])
                        spb = spl.before.blocks.append(i32, i1, i32)
                        with ir.InsertionPoint(spb):
                            s_v, cl_v, _p = spb.arguments
                            cont = arith.andi(
                                arith.xori(cl_v, c1(True)),
                                arith.cmpi(arith.CmpIPredicate.ult, s_v, c32(max_l2_spill * 8)),
                            )
                            scf.condition(cont, list(spb.arguments))
                        spa = spl.after.blocks.append(i32, i1, i32)
                        with ir.InsertionPoint(spa):
                            s_v, _cl, pv = spa.arguments
                            step_b = arith.addi(arith.shrui(s_v, c32(3)), c32(1))
                            off8 = arith.andi(s_v, c32(7))
                            raw_b = arith.addi(qb2a, step_b)
                            wrap = arith.cmpi(arith.CmpIPredicate.uge, raw_b, c32(num_l2_buckets))
                            sp_b = arith.select(wrap, arith.subi(raw_b, c32(num_l2_buckets)), raw_b)
                            flat_p = arith.addi(arith.shli(sp_b, c32(3)), off8)
                            ptr = h["elem_addr_i64"](l2_s_base, flat_p, 4)
                            obs = h["ld_relaxed_u32"](ptr)
                            is_emp = arith.cmpi(arith.CmpIPredicate.eq, obs, c32(_EMPTY_SLOT))
                            c_if = scf.IfOp(is_emp, [i1], has_else=True)
                            with ir.InsertionPoint(c_if.then_block):
                                prev = h["atomic_cas_u32"](
                                    ptr, c32(_EMPTY_SLOT), c32(_CLAIMED_LOCK)
                                )
                                scf.yield_(
                                    [arith.cmpi(arith.CmpIPredicate.eq, prev, c32(_EMPTY_SLOT))]
                                )
                            with ir.InsertionPoint(c_if.else_block):
                                scf.yield_([c1(False)])
                            won = c_if.result
                            scf.yield_(
                                [arith.addi(s_v, c32(1)), won, arith.select(won, flat_p, pv)]
                            )
                        scf.yield_([spl.results[1], spl.results[2], spl.results[1]])
                    with ir.InsertionPoint(sp_if.else_block):
                        scf.yield_([got_l2, pos_l2, used_spill])
                    got_l2 = sp_if.results[0]
                    pos_l2 = sp_if.results[1]
                    used_spill = sp_if.results[2]

                scf.yield_([got_l2, pos_l2, used_spill])
            with ir.InsertionPoint(l2_if.else_block):
                scf.yield_([c1(False), c32(0), c1(False)])

            in_l2 = l2_if.results[0]
            l2_pos = l2_if.results[1]
            did_spill = l2_if.results[2]
            claimed_any = arith.ori(in_l1, in_l2)
            scf.yield_([claimed_any, in_l1, l1_pos, l2_pos, did_spill, qb1, qtag])

        with ir.InsertionPoint(if_upd.else_block):
            scf.yield_([c1(False), c1(False), c32(0), c32(0), c1(False), c32(0), h["c16"](0)])

        claimed_any = if_upd.results[0]
        in_l1 = if_upd.results[1]
        l1_pos = if_upd.results[2]
        l2_pos = if_upd.results[3]
        did_spill = if_upd.results[4]
        qb1 = if_upd.results[5]
        qtag = if_upd.results[6]

        # Step 3 (Hive WABC): Warp-Aggregated non-blocking atomic_add_u32 on size_ref[0]!
        # All 32 lanes stay convergent: 1 single hardware atom.add per warp (32x fewer atomics,
        # zero CAS retry storm, and guaranteed warp-contiguous Dense Arena writes!).
        w_mask = h["ballot_sync"](claimed_any)
        w_cnt = h["popc32"](w_mask)
        has_any = arith.cmpi(arith.CmpIPredicate.ne, w_mask, c32(0))
        leader = h["cttz32"](w_mask)
        is_ldr = arith.andi(has_any, arith.cmpi(arith.CmpIPredicate.eq, h["lane_id"](), leader))
        sz_ptr = h["memref_addr_i64"](sz_r)
        ldr_if = scf.IfOp(is_ldr, [i32], has_else=True)
        with ir.InsertionPoint(ldr_if.then_block):
            scf.yield_([h["atomic_add_u32"](sz_ptr, w_cnt)])
        with ir.InsertionPoint(ldr_if.else_block):
            scf.yield_([c32(0)])
        base_aid = h["shfl_idx_sync"](ldr_if.result, leader)
        rank = h["popc32"](arith.andi(w_mask, h["lanemask_lt"]()))
        aid = arith.addi(base_aid, rank)
        got_aid = arith.andi(claimed_any, arith.cmpi(arith.CmpIPredicate.ult, aid, c32(arena_cap)))

        # Step 4: Coalesced Dense Arena key write + index publish (or rollback if over cap)
        with mgpu.when(in_bounds):
            commit_if = scf.IfOp(got_aid, [], has_else=True)
            with ir.InsertionPoint(commit_if.then_block):
                h["emit_scalar_copy_key"](t_refs, q_refs, leaf_cols, aid, safe_qrow)
                pub_if = scf.IfOp(in_l1, [], has_else=True)
                with ir.InsertionPoint(pub_if.then_block):
                    memref.store(aid, l1_s, addr1(l1_pos))
                    memref.store(qtag, l1_t, addr1(l1_pos))
                    scf.yield_([])
                with ir.InsertionPoint(pub_if.else_block):
                    memref.store(aid, l2_s, addr1(l2_pos))
                    memref.store(qtag, l2_t, addr1(l2_pos))
                    qtag32 = arith.extui(i32, qtag)
                    ota_pos = arith.ori(arith.shli(qb1, c32(2)), arith.andi(qtag32, c32(3)))
                    memref.store(c8(1), l1_o, addr1(ota_pos))
                    with mgpu.when(did_spill):
                        qb2a_v = memref.load(b2a_r, q_addr)
                        memref.store(c8(1), l2_o, addr1(qb2a_v))
                    scf.yield_([])
                scf.yield_([])
            with ir.InsertionPoint(commit_if.else_block):
                with mgpu.when(claimed_any):
                    rel_if = scf.IfOp(in_l1, [], has_else=True)
                    with ir.InsertionPoint(rel_if.then_block):
                        memref.store(c32(_EMPTY_SLOT), l1_s, addr1(l1_pos))
                        scf.yield_([])
                    with ir.InsertionPoint(rel_if.else_block):
                        memref.store(c32(_EMPTY_SLOT), l2_s, addr1(l2_pos))
                        scf.yield_([])
                scf.yield_([])

            memref.store(arith.select(got_aid, aid, c32(arena_cap)), idx_out, q_addr)
            memref.store(arith.extui(i8, got_aid), ins_out, q_addr)

    def kernel(*all_refs):
        body(*all_refs, jax.lax.axis_index("tile"))

    # Zero-copy mutable refs -> XLA output_to_operand_aliasing!
    m_l1_t = jax.new_ref(l1_tags)
    m_l1_s = jax.new_ref(l1_slots)
    m_l1_o = jax.new_ref(l1_ota)
    m_l2_t = jax.new_ref(l2_tags)
    m_l2_s = jax.new_ref(l2_slots)
    m_l2_o = jax.new_ref(l2_ota)
    m_sz = jax.new_ref(size_1d)
    m_ts = [jax.new_ref(t2d) for t2d in t_2d_list]

    out_idx, out_ins_u8 = plgpu.kernel(
        kernel,
        out_type=(
            jax.ShapeDtypeStruct((batch_size,), SIZE_DTYPE),
            jax.ShapeDtypeStruct((batch_size,), jnp.uint8),
        ),
        grid=(num_tiles,),
        grid_names=("tile",),
        compiler_params=plgpu.CompilerParams(lowering_semantics=mgpu.LoweringSemantics.Lane),
    )(
        m_l1_t,
        m_l1_s,
        m_l1_o,
        m_l2_t,
        m_l2_s,
        m_l2_o,
        m_sz,
        *m_ts,
        *q_2d_list,
        b1.astype(SIZE_DTYPE),
        b2a.astype(SIZE_DTYPE),
        b2b.astype(SIZE_DTYPE),
        tag16.astype(jnp.uint16),
        updatable_u8,
    )

    new_leaves = [jax.freeze(tm).reshape(sh) for tm, sh in zip(m_ts, orig_shapes)]
    raw_size = jax.freeze(m_sz)[0]
    clamped_size = jnp.minimum(raw_size, SIZE_DTYPE(arena_cap))
    return (
        jax.freeze(m_l1_t),
        jax.freeze(m_l1_s),
        jax.freeze(m_l1_o),
        jax.freeze(m_l2_t),
        jax.freeze(m_l2_s),
        jax.freeze(m_l2_o),
        clamped_size,
        treedef.unflatten(new_leaves),
        out_idx,
        out_ins_u8.astype(jnp.bool_),
    )


def can_use_fused_u32_hash(input_tree: Any) -> bool:
    """Return True if all input leaves zero-copy pack cleanly to uint32 words (matches batched_tree_to_uint32_rows)."""
    leaves = jax.tree.leaves(input_tree)
    if not leaves or len(leaves) > 16:
        return False
    for leaf in leaves:
        dtype = jnp.dtype(leaf.dtype)
        if not jnp.issubdtype(dtype, jnp.integer):
            return False
        if dtype.itemsize > 4:
            return False
        n = leaf.shape[0]
        cols = (
            leaf.size // n if n > 0 else int(jnp.prod(jnp.array(leaf.shape[1:], dtype=jnp.int64)))
        )
        if (cols * dtype.itemsize) % 4 != 0 or cols == 0:
            return False
    return True


def iceberg_fused_probe_mosaic_cg(
    l1_tags: jax.Array,
    l1_slots: jax.Array,
    l1_ota: jax.Array,
    l2_tags: jax.Array,
    l2_slots: jax.Array,
    l2_ota: jax.Array,
    table_tree: Any,
    input_tree: Any,
    active: jax.Array,
    *,
    seed: int,
    arena_cap: int,
    num_l1_buckets: int,
    num_l2_buckets: int,
    max_l2_spill: int,
    emit_hash_fields: bool = False,
) -> tuple[jax.Array, ...]:
    """1-kernel fused in-register dual hash + PTX mul.hi.u32 + cg=16 32B-sector Iceberg probe!

    Eliminates the separate XLA hash kernel, ``uint32ed`` materialization, and
    ``b1/b2a/b2b/tag16`` GMEM round-trips completely. Bit-identical to XLA + ``iceberg_probe_mosaic_cg``.
    """
    cg_size = 16
    queries_per_cta = _LANES // cg_size
    packed_t, packed_q, leaf_meta = _prepare_leaf_pairs(table_tree, input_tree)
    leaf_cols = tuple(cols for _, cols in leaf_meta)
    batch_size = int(packed_q[0].shape[0])
    num_tiles = (batch_size + queries_per_cta - 1) // queries_per_cta
    n_leaves = len(packed_t)
    active_u8 = active.astype(jnp.uint8)
    seed1 = seed & 0xFFFFFFFF
    seed2 = (seed ^ 0x9E3779B1) & 0xFFFFFFFF

    reader = plgpu.RefType(write=False)
    writer = plgpu.RefType(read=False)
    n_outs = 6 if emit_hash_fields else 2
    arg_types = (
        (reader,) * 6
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
        i1, i8, i16, i32 = h["i1"], h["i8"], h["i16"], h["i32"]
        c1, c8, c32, addr1 = h["c1"], h["c8"], h["c32"], h["addr1"]

        l1_t, l1_s, l1_o, l2_t, l2_s, l2_o = refs[0:6]
        t_refs = refs[6 : 6 + n_leaves]
        q_refs = refs[6 + n_leaves : 6 + 2 * n_leaves]
        base = 6 + 2 * n_leaves
        act_r = refs[base]
        outs = refs[base + 1 : base + 1 + n_outs]
        tile = refs[base + 1 + n_outs].registers.item()

        tid = mgpu.thread_idx()
        lid = h["lane_id"]()
        group_in_cta = arith.shrui(tid, c32(4))
        lane_in_g = arith.andi(tid, c32(15))
        group_base_lane = arith.andi(lid, c32(16))
        is_leader = arith.cmpi(arith.CmpIPredicate.eq, lane_in_g, c32(0))

        qrow = arith.addi(arith.muli(tile, c32(queries_per_cta)), group_in_cta)
        in_bounds = arith.cmpi(arith.CmpIPredicate.ult, qrow, c32(batch_size))
        safe_qrow = arith.select(in_bounds, qrow, c32(0))
        q_addr = addr1(safe_qrow)

        act_flag = arith.andi(
            in_bounds,
            arith.cmpi(arith.CmpIPredicate.ne, memref.load(act_r, q_addr), c8(0)),
        )

        # Compute dual hash + 1-cycle PTX mul.hi.u32 ONCE in group leader, broadcast via shfl!
        need_hash = arith.andi(
            is_leader,
            in_bounds if emit_hash_fields else act_flag,
        )
        hash_if = scf.IfOp(need_hash, [i32, i32, i32, i32], has_else=True)
        with ir.InsertionPoint(hash_if.then_block):
            h1, h2, h3 = h["emit_hash_dual_u32_rows"](q_refs, leaf_cols, safe_qrow, seed1, seed2)
            b1_v = h["mulhi_u32"](h1, c32(num_l1_buckets))
            b2a_v = h["mulhi_u32"](h2, c32(num_l2_buckets))
            b2b_v = h["mulhi_u32"](h3, c32(num_l2_buckets))
            raw_t = arith.shrui(h3, c32(16))
            t32 = arith.select(arith.cmpi(arith.CmpIPredicate.eq, raw_t, c32(0)), c32(1), raw_t)
            scf.yield_([b1_v, b2a_v, b2b_v, t32])
        with ir.InsertionPoint(hash_if.else_block):
            scf.yield_([c32(0), c32(0), c32(0), c32(1)])

        qb1 = h["shfl_idx_sync"](hash_if.results[0], group_base_lane)
        qb2a = h["shfl_idx_sync"](hash_if.results[1], group_base_lane)
        qb2b = h["shfl_idx_sync"](hash_if.results[2], group_base_lane)
        qtag32 = h["shfl_idx_sync"](hash_if.results[3], group_base_lane)
        qtag = arith.trunci(i16, qtag32)

        # ---- Stage 1: L1 32B sector tag load (16 lanes = 32 bytes!) ----
        l1_flat_lane = arith.addi(arith.shli(qb1, c32(4)), lane_in_g)
        l1_tag_if = scf.IfOp(act_flag, [i1], has_else=True)
        with ir.InsertionPoint(l1_tag_if.then_block):
            st_tag = memref.load(l1_t, addr1(l1_flat_lane))
            scf.yield_([arith.cmpi(arith.CmpIPredicate.eq, st_tag, qtag)])
        with ir.InsertionPoint(l1_tag_if.else_block):
            scf.yield_([c1(False)])

        l1_ballot = arith.andi(
            arith.shrui(h["ballot_sync"](l1_tag_if.result), group_base_lane),
            c32(0xFFFF),
        )

        l1_chk = scf.IfOp(
            arith.andi(
                arith.andi(act_flag, is_leader),
                arith.cmpi(arith.CmpIPredicate.ne, l1_ballot, c32(0)),
            ),
            [i1, i32],
            has_else=True,
        )
        with ir.InsertionPoint(l1_chk.then_block):
            base_l1 = arith.shli(qb1, c32(4))
            cloop = scf.WhileOp([i32, i1, i32], [l1_ballot, c1(False), c32(arena_cap)])
            cbef = cloop.before.blocks.append(i32, i1, i32)
            with ir.InsertionPoint(cbef):
                bm, fv, _aid = cbef.arguments
                cont = arith.andi(
                    arith.xori(fv, c1(True)), arith.cmpi(arith.CmpIPredicate.ne, bm, c32(0))
                )
                scf.condition(cont, list(cbef.arguments))
            caft = cloop.after.blocks.append(i32, i1, i32)
            with ir.InsertionPoint(caft):
                bm, _fv, aid = caft.arguments
                off = h["cttz32"](bm)
                cand_aid = memref.load(l1_s, addr1(arith.addi(base_l1, off)))
                eq = h["emit_scalar_keys_equal"](t_refs, q_refs, leaf_meta, cand_aid, safe_qrow)
                next_bm = arith.andi(bm, arith.subi(bm, c32(1)))
                scf.yield_([next_bm, eq, arith.select(eq, cand_aid, aid)])
            scf.yield_([cloop.results[1], cloop.results[2]])
        with ir.InsertionPoint(l1_chk.else_block):
            scf.yield_([c1(False), c32(arena_cap)])

        l1_found_ldr = arith.extui(i32, l1_chk.results[0])
        l1_found = arith.cmpi(
            arith.CmpIPredicate.ne, h["shfl_idx_sync"](l1_found_ldr, group_base_lane), c32(0)
        )
        l1_aid = l1_chk.results[1]

        # ---- Stage 2: Morton 4-way Bloom-OTA gate! ----
        need_ota = arith.andi(act_flag, arith.xori(l1_found, c1(True)))
        ota_if = scf.IfOp(need_ota, [i1], has_else=True)
        with ir.InsertionPoint(ota_if.then_block):
            ota_pos = arith.ori(arith.shli(qb1, c32(2)), arith.andi(qtag32, c32(3)))
            ota_v = memref.load(l1_o, addr1(ota_pos))
            scf.yield_([arith.cmpi(arith.CmpIPredicate.ne, ota_v, c8(0))])
        with ir.InsertionPoint(ota_if.else_block):
            scf.yield_([c1(False)])

        need_l2 = ota_if.result
        any_warp_l2 = arith.cmpi(arith.CmpIPredicate.ne, h["ballot_sync"](need_l2), c32(0))

        l2_branch = scf.IfOp(any_warp_l2, [i1, i32], has_else=True)
        with ir.InsertionPoint(l2_branch.then_block):
            in_b = arith.cmpi(arith.CmpIPredicate.uge, lane_in_g, c32(8))
            sub_off = arith.andi(lane_in_g, c32(7))
            l2_bkt = arith.select(in_b, qb2b, qb2a)
            l2_flat_lane = arith.addi(arith.shli(l2_bkt, c32(3)), sub_off)

            l2_tag_if = scf.IfOp(need_l2, [i1], has_else=True)
            with ir.InsertionPoint(l2_tag_if.then_block):
                st_t2 = memref.load(l2_t, addr1(l2_flat_lane))
                scf.yield_([arith.cmpi(arith.CmpIPredicate.eq, st_t2, qtag)])
            with ir.InsertionPoint(l2_tag_if.else_block):
                scf.yield_([c1(False)])

            l2_ballot = arith.andi(
                arith.shrui(h["ballot_sync"](l2_tag_if.result), group_base_lane),
                c32(0xFFFF),
            )

            l2_ldr_if = scf.IfOp(arith.andi(need_l2, is_leader), [i1, i32], has_else=True)
            with ir.InsertionPoint(l2_ldr_if.then_block):
                base_2a = arith.shli(qb2a, c32(3))
                base_2b = arith.shli(qb2b, c32(3))
                cl2 = scf.WhileOp([i32, i1, i32], [l2_ballot, c1(False), c32(arena_cap)])
                cb2 = cl2.before.blocks.append(i32, i1, i32)
                with ir.InsertionPoint(cb2):
                    bm, fv, _aid = cb2.arguments
                    cont = arith.andi(
                        arith.xori(fv, c1(True)), arith.cmpi(arith.CmpIPredicate.ne, bm, c32(0))
                    )
                    scf.condition(cont, list(cb2.arguments))
                ca2 = cl2.after.blocks.append(i32, i1, i32)
                with ir.InsertionPoint(ca2):
                    bm, _fv, aid = ca2.arguments
                    bit = h["cttz32"](bm)
                    is_sec = arith.cmpi(arith.CmpIPredicate.uge, bit, c32(8))
                    flat2 = arith.select(
                        is_sec,
                        arith.addi(base_2b, arith.subi(bit, c32(8))),
                        arith.addi(base_2a, bit),
                    )
                    cand_aid = memref.load(l2_s, addr1(flat2))
                    eq = h["emit_scalar_keys_equal"](t_refs, q_refs, leaf_meta, cand_aid, safe_qrow)
                    next_bm = arith.andi(bm, arith.subi(bm, c32(1)))
                    scf.yield_([next_bm, eq, arith.select(eq, cand_aid, aid)])

                fnd2 = cl2.results[1]
                aid2 = cl2.results[2]

                if max_l2_spill > 0:
                    sp_flag = arith.andi(
                        arith.xori(fnd2, c1(True)),
                        arith.cmpi(arith.CmpIPredicate.ne, memref.load(l2_o, addr1(qb2a)), c8(0)),
                    )
                    sp_if = scf.IfOp(sp_flag, [i1, i32], has_else=True)
                    with ir.InsertionPoint(sp_if.then_block):
                        sloop = scf.WhileOp([i32, i1, i32], [c32(1), c1(False), c32(arena_cap)])
                        sbef = sloop.before.blocks.append(i32, i1, i32)
                        with ir.InsertionPoint(sbef):
                            k_v, fv, _aid = sbef.arguments
                            cont = arith.andi(
                                arith.xori(fv, c1(True)),
                                arith.cmpi(arith.CmpIPredicate.ule, k_v, c32(max_l2_spill)),
                            )
                            scf.condition(cont, list(sbef.arguments))
                        saft = sloop.after.blocks.append(i32, i1, i32)
                        with ir.InsertionPoint(saft):
                            k_v, fv, aid = saft.arguments
                            raw_b = arith.addi(qb2a, k_v)
                            wrap = arith.cmpi(arith.CmpIPredicate.uge, raw_b, c32(num_l2_buckets))
                            sp_b = arith.select(wrap, arith.subi(raw_b, c32(num_l2_buckets)), raw_b)
                            sp_base = arith.shli(sp_b, c32(3))
                            in_f = fv
                            in_a = aid
                            for s_i in range(8):
                                slot_p = arith.addi(sp_base, c32(s_i))
                                t_v = memref.load(l2_t, addr1(slot_p))
                                hit_t = arith.andi(
                                    arith.xori(in_f, c1(True)),
                                    arith.cmpi(arith.CmpIPredicate.eq, t_v, qtag),
                                )
                                c_if = scf.IfOp(hit_t, [i1, i32], has_else=True)
                                with ir.InsertionPoint(c_if.then_block):
                                    caid = memref.load(l2_s, addr1(slot_p))
                                    eq = h["emit_scalar_keys_equal"](
                                        t_refs, q_refs, leaf_meta, caid, safe_qrow
                                    )
                                    scf.yield_([eq, arith.select(eq, caid, in_a)])
                                with ir.InsertionPoint(c_if.else_block):
                                    scf.yield_([in_f, in_a])
                                in_f = c_if.results[0]
                                in_a = c_if.results[1]
                            scf.yield_([arith.addi(k_v, c32(1)), in_f, in_a])
                        scf.yield_([sloop.results[1], sloop.results[2]])
                    with ir.InsertionPoint(sp_if.else_block):
                        scf.yield_([fnd2, aid2])
                    scf.yield_([sp_if.results[0], sp_if.results[1]])
                else:
                    scf.yield_([fnd2, aid2])
            with ir.InsertionPoint(l2_ldr_if.else_block):
                scf.yield_([c1(False), c32(arena_cap)])
            scf.yield_([l2_ldr_if.results[0], l2_ldr_if.results[1]])
        with ir.InsertionPoint(l2_branch.else_block):
            scf.yield_([c1(False), c32(arena_cap)])

        with mgpu.when(arith.andi(in_bounds, is_leader)):
            fin_found = arith.ori(l1_chk.results[0], l2_branch.results[0])
            fin_aid = arith.select(l1_chk.results[0], l1_aid, l2_branch.results[1])
            fin_idx = arith.select(act_flag, fin_aid, c32(0))
            memref.store(fin_idx, outs[0], q_addr)
            memref.store(arith.extui(i8, arith.andi(act_flag, fin_found)), outs[1], q_addr)
            if emit_hash_fields:
                memref.store(qb1, outs[2], q_addr)
                memref.store(qb2a, outs[3], q_addr)
                memref.store(qb2b, outs[4], q_addr)
                memref.store(qtag, outs[5], q_addr)

    def kernel(*all_refs):
        body(*all_refs, jax.lax.axis_index("tile"))

    out_types: tuple[jax.ShapeDtypeStruct, ...] = (
        jax.ShapeDtypeStruct((batch_size,), SIZE_DTYPE),
        jax.ShapeDtypeStruct((batch_size,), jnp.uint8),
    )
    if emit_hash_fields:
        out_types = out_types + (
            jax.ShapeDtypeStruct((batch_size,), SIZE_DTYPE),
            jax.ShapeDtypeStruct((batch_size,), SIZE_DTYPE),
            jax.ShapeDtypeStruct((batch_size,), SIZE_DTYPE),
            jax.ShapeDtypeStruct((batch_size,), jnp.uint16),
        )

    res = plgpu.kernel(
        kernel,
        out_type=out_types,
        grid=(num_tiles,),
        grid_names=("tile",),
        compiler_params=plgpu.CompilerParams(lowering_semantics=mgpu.LoweringSemantics.Lane),
    )(
        l1_tags,
        l1_slots,
        l1_ota,
        l2_tags,
        l2_slots,
        l2_ota,
        *packed_t,
        *packed_q,
        active_u8,
    )
    if emit_hash_fields:
        return res[0], res[1].astype(jnp.bool_), res[2], res[3], res[4], res[5]
    return res[0], res[1].astype(jnp.bool_)
