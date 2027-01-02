"""Zero-sort in-place Mosaic GPU atomic insert kernel for current bucketed HashTable.

Uses ``jax.new_ref`` + ``plgpu.RefType(read=True, write=True)`` + ``jax.freeze`` so
XLA aliases the table buffers in-place (zero D2D copy), and claims slots via bounded
``atom.global.gpu.cas.b32`` on ``bucket_fill_levels`` inside a single Lane kernel.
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
    pack_leaf_raw_2d,
    supports_mosaic_cuda,
)
from .constants import SLOT_IDX_DTYPE

_LANES = 128


def can_use_mosaic_insert_coupled(table: Any, inputs: Any) -> bool:
    if not supports_mosaic_cuda():
        return False
    table_leaves = jax.tree.leaves(table.table)
    input_leaves = jax.tree.leaves(inputs)
    if len(table_leaves) != len(input_leaves):
        return False
    return leaves_supported_by_mosaic(table_leaves) and leaves_supported_by_mosaic(input_leaves)


def insert_bucketed_atomic(
    fingerprints_tbl: jax.Array,
    bucket_fill_levels: jax.Array,
    table_tree: Any,
    input_tree: Any,
    start_buckets: jax.Array,
    probe_steps: jax.Array,
    query_fps: jax.Array,
    initial_probes: jax.Array,
    updatable: jax.Array,
    *,
    capacity: int,
    bucket_size: int,
    max_probes: int,
) -> tuple[jax.Array, jax.Array, Any, jax.Array, jax.Array, jax.Array]:
    """Claim slots via bounded atomic CAS on bucket_fill_levels and write keys in-place.

    Requires every active ``updatable`` key to be unique within the batch and absent from
    the table snapshot (satisfied by ``parallel_insert`` after probe + dedup and by
    ``parallel_insert_resolved``).
    """
    batch_size = int(start_buckets.shape[0])
    num_tiles = (batch_size + _LANES - 1) // _LANES
    cap_mask = capacity - 1

    table_leaves, treedef = jax.tree.flatten(table_tree)
    input_leaves = jax.tree.leaves(input_tree)
    orig_shapes = [tl.shape for tl in table_leaves]

    t_2d_list = []
    q_2d_list = []
    leaf_cols = []
    for tl, ql in zip(table_leaves, input_leaves):
        t2d, cols = pack_leaf_raw_2d(tl)
        q2d, _ = pack_leaf_raw_2d(ql)
        t_2d_list.append(t2d)
        q_2d_list.append(q2d)
        leaf_cols.append(cols)
    n_leaves = len(t_2d_list)

    updatable_u8 = updatable.astype(jnp.uint8)

    rw = plgpu.RefType(read=True, write=True)
    reader = plgpu.RefType(write=False)
    writer = plgpu.RefType(read=False)

    # Args:
    # 0: fp_ref (rw), 1: fill_ref (rw), 2..2+L-1: table_refs (rw),
    # 2+L..2+2L-1: query_refs (r),
    # +0: start_b, +1: steps, +2: qfps, +3: init_probes, +4: updatable,
    # +5: out_buckets (w), +6: out_slots (w), +7: out_inserted (w), +8: tile
    arg_types = (
        (rw, rw)
        + (rw,) * n_leaves
        + (reader,) * n_leaves
        + (reader,) * 5
        + (writer,) * 3
        + (plgpu.Layout.WG_SPLAT(()),)
    )

    @plgpu.inline_mgpu(arg_types=arg_types)
    def body(ctx, *refs):
        del ctx
        h = mlir_helpers()
        ir, arith, memref, scf = h["ir"], h["arith"], h["memref"], h["scf"]
        i1, i8, i32 = h["i1"], h["i8"], h["i32"]
        c1, c8, c32, addr1 = h["c1"], h["c8"], h["c32"], h["addr1"]

        fp_ref = refs[0]
        fill_ref = refs[1]
        t_refs = refs[2 : 2 + n_leaves]
        q_refs = refs[2 + n_leaves : 2 + 2 * n_leaves]
        base = 2 + 2 * n_leaves
        b_in, st_in, qfp_in, pr_in, upd_in = refs[base : base + 5]
        b_out, s_out, ins_out = refs[base + 5 : base + 8]
        tile = refs[base + 8].registers.item()

        qrow = arith.addi(arith.muli(tile, c32(_LANES)), mgpu.thread_idx())
        in_bounds = arith.cmpi(arith.CmpIPredicate.ult, qrow, c32(batch_size))

        with mgpu.when(in_bounds):
            q_addr = addr1(qrow)
            init_b = memref.load(b_in, q_addr)
            init_pr = memref.load(pr_in, q_addr)
            upd = arith.cmpi(arith.CmpIPredicate.ne, memref.load(upd_in, q_addr), c8(0))
            can_run = arith.andi(upd, arith.cmpi(arith.CmpIPredicate.ult, init_pr, c32(max_probes)))

            if_op = scf.IfOp(can_run, [i32, i8, i8], has_else=True)
            with ir.InsertionPoint(if_op.then_block):
                step = memref.load(st_in, q_addr)
                qfp = memref.load(qfp_in, q_addr)
                fill_base_ptr = h["memref_addr_i64"](fill_ref)

                # Probe loop: carry = (bucket, slot_claimed, probes, claimed_i1, done_i1)
                wloop = scf.WhileOp(
                    [i32, i32, i32, i1, i1],
                    [init_b, c32(0), init_pr, c1(False), c1(False)],
                )
                wbef = wloop.before.blocks.append(i32, i32, i32, i1, i1)
                with ir.InsertionPoint(wbef):
                    done_v = wbef.arguments[4]
                    scf.condition(arith.xori(done_v, c1(True)), list(wbef.arguments))

                waft = wloop.after.blocks.append(i32, i32, i32, i1, i1)
                with ir.InsertionPoint(waft):
                    cur_b, _cur_s, cur_pr, _cl, _dn = waft.arguments
                    b_ptr = h["elem_addr_i64"](fill_base_ptr, cur_b, 4)

                    # Bounded atomic increment CAS on fill_ref[cur_b]:
                    # carry = (observed_cur, got_slot, cas_done)
                    init_cur = h["ld_relaxed_u32"](b_ptr)
                    cloop = scf.WhileOp([i32, i1, i1], [init_cur, c1(False), c1(False)])
                    cbef = cloop.before.blocks.append(i32, i1, i1)
                    with ir.InsertionPoint(cbef):
                        obs_c, _g, cd = cbef.arguments
                        keep_cas = arith.andi(
                            arith.xori(cd, c1(True)),
                            arith.cmpi(arith.CmpIPredicate.ult, obs_c, c32(bucket_size)),
                        )
                        scf.condition(keep_cas, list(cbef.arguments))

                    caft = cloop.after.blocks.append(i32, i1, i1)
                    with ir.InsertionPoint(caft):
                        obs_c, _g, _cd = caft.arguments
                        prev = h["atomic_cas_u32"](b_ptr, obs_c, arith.addi(obs_c, c32(1)))
                        won = arith.cmpi(arith.CmpIPredicate.eq, prev, obs_c)
                        scf.yield_([prev, won, won])

                    claimed_slot = cloop.results[0]
                    got_slot = cloop.results[1]

                    can_adv = (
                        arith.cmpi(
                            arith.CmpIPredicate.ult,
                            cur_pr,
                            c32(max_probes - bucket_size),
                        )
                        if max_probes > bucket_size
                        else c1(False)
                    )
                    advance = arith.andi(arith.xori(got_slot, c1(True)), can_adv)
                    next_b = arith.select(
                        advance,
                        arith.andi(arith.addi(cur_b, step), c32(cap_mask)),
                        cur_b,
                    )
                    next_pr = arith.select(advance, arith.addi(cur_pr, c32(bucket_size)), cur_pr)
                    next_done = arith.xori(advance, c1(True))
                    scf.yield_([next_b, claimed_slot, next_pr, got_slot, next_done])

                fin_b = wloop.results[0]
                fin_s = wloop.results[1]
                fin_ok = wloop.results[3]

                with mgpu.when(fin_ok):
                    flat = arith.addi(arith.muli(fin_b, c32(bucket_size)), fin_s)
                    memref.store(qfp, fp_ref, addr1(flat))
                    h["emit_scalar_copy_key"](t_refs, q_refs, leaf_cols, flat, qrow)

                scf.yield_(
                    [
                        fin_b,
                        arith.trunci(i8, arith.select(fin_ok, fin_s, c32(0))),
                        arith.extui(i8, fin_ok),
                    ]
                )

            with ir.InsertionPoint(if_op.else_block):
                scf.yield_([init_b, c8(0), c8(0)])

            memref.store(if_op.results[0], b_out, q_addr)
            memref.store(if_op.results[1], s_out, q_addr)
            memref.store(if_op.results[2], ins_out, q_addr)

    def kernel(*all_refs):
        body(*all_refs, jax.lax.axis_index("tile"))

    # Create zero-copy mutable refs -> XLA output_to_operand_aliasing!
    fp_mut = jax.new_ref(fingerprints_tbl)
    fill_mut = jax.new_ref(bucket_fill_levels)
    t_muts = [jax.new_ref(t2d) for t2d in t_2d_list]

    out_b, out_s, out_ins_u8 = plgpu.kernel(
        kernel,
        out_type=(
            jax.ShapeDtypeStruct((batch_size,), SIZE_DTYPE),
            jax.ShapeDtypeStruct((batch_size,), SLOT_IDX_DTYPE),
            jax.ShapeDtypeStruct((batch_size,), jnp.uint8),
        ),
        grid=(num_tiles,),
        grid_names=("tile",),
        compiler_params=plgpu.CompilerParams(lowering_semantics=mgpu.LoweringSemantics.Lane),
    )(
        fp_mut,
        fill_mut,
        *t_muts,
        *q_2d_list,
        start_buckets.astype(SIZE_DTYPE),
        probe_steps.astype(SIZE_DTYPE),
        query_fps.astype(jnp.uint32),
        initial_probes.astype(SIZE_DTYPE),
        updatable_u8,
    )

    new_fp = jax.freeze(fp_mut)
    new_fill = jax.freeze(fill_mut)
    new_leaves = [jax.freeze(tm).reshape(sh) for tm, sh in zip(t_muts, orig_shapes)]
    new_tree = treedef.unflatten(new_leaves)
    return new_fp, new_fill, new_tree, out_b, out_s, out_ins_u8.astype(jnp.bool_)
