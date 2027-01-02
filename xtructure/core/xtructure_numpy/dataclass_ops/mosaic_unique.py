"""L2-resident Mosaic GPU hash-assisted priority-aware deduplication (xnp.unique_mask).

Replaces the 6-to-8-operand bitonic ``jax.lax.sort`` in ``unique_ops.py`` with a single
L2-cache-resident open-addressing hash table using read-only row-index CAS and
``atom.global.gpu.min.u64`` on ``(sortable_priority_u32 << 32) | row_idx``.

Properties:
- 100% exact multi-word key equality (zero false merges even on adversarial collisions)
- 100% bit-identical to ``xnp.unique_mask(val, key, filled, exact=True)``
- Zero ``jax.lax.sort``, zero host sync, ``kCmdBufferCompatible``, ``jax.vmap`` safe.
"""

from __future__ import annotations

from collections.abc import Sequence

import jax
import jax.numpy as jnp
from jax.experimental.mosaic import gpu as mgpu
from jax.pallas import mosaic_gpu as plgpu

from ...hash import canonical_float_bits
from ...mosaic_utils import mlir_helpers, supports_mosaic_cuda

_LANES = 128
_EMPTY = 0xFFFFFFFF
_MIN_BATCH = 256
# Keep scratch L2-friendly (T <= 1M entries = 12 MiB; covers batches up to 524,288)
_MAX_BATCH = 524_288


def _encode_sortable_u32(key: jax.Array) -> jax.Array | None:
    """Map supported 1D priority keys to order-preserving uint32 matching jax.lax.sort.

    Matches XLA total order: -inf < neg < -0.0 == +0.0 < pos < +inf < NaN.
    Returns ``None`` if dtype is unsupported (caller falls back to XLA sort).
    """
    dtype = jnp.dtype(key.dtype)
    if dtype == jnp.uint32:
        return key
    if dtype == jnp.int32:
        return jax.lax.bitcast_convert_type(key, jnp.uint32) ^ jnp.uint32(0x80000000)
    if dtype == jnp.uint16:
        return key.astype(jnp.uint32)
    if dtype == jnp.int16:
        return (jax.lax.bitcast_convert_type(key, jnp.uint16) ^ jnp.uint16(0x8000)).astype(
            jnp.uint32
        )
    if dtype == jnp.uint8:
        return key.astype(jnp.uint32)
    if dtype == jnp.int8:
        return (jax.lax.bitcast_convert_type(key, jnp.uint8) ^ jnp.uint8(0x80)).astype(jnp.uint32)
    if dtype == jnp.bool_:
        return key.astype(jnp.uint32)
    if dtype == jnp.float16:
        is_nan = jnp.isnan(key)
        bits = canonical_float_bits(key)  # uint16, -0.0 -> +0.0
        # Map all NaNs to canonical +NaN (0x7FFF) so they sort strictly after +inf
        bits = jnp.where(is_nan, jnp.uint16(0x7FFF), bits)
        neg = (bits & jnp.uint16(0x8000)) != 0
        ordered = jnp.where(neg, ~bits, bits ^ jnp.uint16(0x8000))
        return ordered.astype(jnp.uint32)
    if dtype == jnp.bfloat16:
        is_nan = jnp.isnan(key)
        bits = canonical_float_bits(key)  # uint16
        bits = jnp.where(is_nan, jnp.uint16(0x7FFF), bits)
        neg = (bits & jnp.uint16(0x8000)) != 0
        ordered = jnp.where(neg, ~bits, bits ^ jnp.uint16(0x8000))
        return ordered.astype(jnp.uint32)
    if dtype == jnp.float32:
        is_nan = jnp.isnan(key)
        bits = canonical_float_bits(key)  # uint32
        bits = jnp.where(is_nan, jnp.uint32(0x7FFFFFFF), bits)
        neg = (bits & jnp.uint32(0x80000000)) != 0
        return jnp.where(neg, ~bits, bits ^ jnp.uint32(0x80000000))
    return None


def can_use_mosaic_unique_mask(
    blocks: Sequence[jax.Array],
    n: int,
    key: jax.Array | None,
    return_index: bool,
    return_inverse: bool,
    *,
    exact: bool = True,
) -> bool:
    if return_index or return_inverse:
        return False
    if not (_MIN_BATCH <= n <= _MAX_BATCH):
        return False
    if not supports_mosaic_cuda():
        return False
    total_cols = sum(int(b.shape[1]) for b in blocks)
    if total_cols == 0 or len(blocks) > 16:
        return False
    # For very wide keys (>64 bytes) with exact=False, XLA's 128-bit hash prefilter
    # beats exact full-word comparison in L2 scratch; keep exact=True on Mosaic.
    if not exact and total_cols > 16:
        return False
    if key is not None and _encode_sortable_u32(key) is None:
        return False
    return True


def mosaic_unique_mask_with_reps(
    blocks: Sequence[jax.Array],
    n: int,
    key: jax.Array | None,
    filled: jax.Array | None,
    row_hash: jax.Array | None = None,
) -> tuple[jax.Array, jax.Array]:
    """Compute exact priority-aware ``(unique_mask, representative_indices)`` via L2 Mosaic GPU table."""
    nonempty_blocks = tuple(b for b in blocks if int(b.shape[1]) > 0)
    n_blocks = len(nonempty_blocks)
    block_cols = tuple(int(b.shape[1]) for b in nonempty_blocks)
    total_cols = sum(block_cols)

    has_key = key is not None
    # Ultra-compact 32-bit packed atomic min when key is 16-bit (f16/bf16/u16/i16) and n <= 65,535!
    # Cuts L2 `best` buffer & memset & atomic bandwidth in HALF (covers all JAxtar B<=16K searches!).
    pack_prio32 = (
        has_key
        and n <= 65535
        and jnp.dtype(key.dtype)
        in (jnp.float16, jnp.bfloat16, jnp.uint16, jnp.int16, jnp.uint8, jnp.int8, jnp.bool_)
    )
    use_u64_best = has_key and not pack_prio32
    has_prehash = row_hash is not None
    prio_u32 = _encode_sortable_u32(key) if has_key else jnp.zeros((n,), dtype=jnp.uint32)
    assert prio_u32 is not None
    prehash_u32 = (
        jnp.asarray(row_hash, dtype=jnp.uint32)
        if has_prehash
        else jnp.zeros((n,), dtype=jnp.uint32)
    )
    filled_u8 = (
        jnp.ones((n,), dtype=jnp.uint8) if filled is None else jnp.asarray(filled, dtype=jnp.uint8)
    )

    # Power-of-two L2 scratch size >= 2*n (LF <= 0.50 -> ~1.5 avg probes)
    t_size = 1 << max(6, (2 * n - 1).bit_length())
    t_mask = t_size - 1
    num_tiles = (n + _LANES - 1) // _LANES

    # Single combined scratch buffer: [0 : t_size] = head_row, [t_size : ...] = best.
    # Cuts two memsets into one and eliminates XLA CSE operand-aliasing copies/warnings.
    # Because t_size is a power of two >= 64, t_size * 4 bytes is >= 256-byte aligned for u64.
    scratch_words = t_size * (3 if use_u64_best else 2)
    scratch_init = jnp.full((scratch_words,), jnp.uint32(_EMPTY), dtype=jnp.uint32)

    rw = plgpu.RefType(read=True, write=True)
    reader = plgpu.RefType(write=False)
    writer = plgpu.RefType(read=False)

    arg_types = (
        (rw,) + (reader,) * n_blocks + (reader, reader, reader, writer, plgpu.Layout.WG_SPLAT(()))
    )
    cache_in_regs = total_cols <= 8

    @plgpu.inline_mgpu(arg_types=arg_types)
    def body(ctx, *refs):
        del ctx
        h = mlir_helpers()
        ir, arith, memref, scf = h["ir"], h["arith"], h["memref"], h["scf"]
        i1, i32, i64 = h["i1"], h["i32"], h["i64"]
        c1, c8, c32, addr1 = h["c1"], h["c8"], h["c32"], h["addr1"]
        u32_to_idx = h["u32_to_idx"]

        scratch_ref = refs[0]
        blk_refs = refs[1 : 1 + n_blocks]
        base = 1 + n_blocks
        prio_ref, prehash_ref, fill_ref, slot_out_ref = refs[base : base + 4]
        tile = refs[base + 4].registers.item()

        row = arith.addi(arith.muli(tile, c32(_LANES)), mgpu.thread_idx())
        in_bounds = arith.cmpi(arith.CmpIPredicate.ult, row, c32(n))

        with mgpu.when(in_bounds):
            r_addr = addr1(row)
            is_act = arith.cmpi(arith.CmpIPredicate.ne, memref.load(fill_ref, r_addr), c8(0))
            if_act = scf.IfOp(is_act, [i32], has_else=True)

            with ir.InsertionPoint(if_act.then_block):
                row_idx = u32_to_idx(row)
                cached_words: list[list[ir.Value]] = []
                if cache_in_regs:
                    # Load query key words ONCE into registers (zero GMEM re-read during probing!)
                    for bref, cols in zip(blk_refs, block_cols):
                        cached_words.append(
                            [
                                memref.load(bref, [row_idx, arith.constant(h["idx_ty"], c)])
                                for c in range(cols)
                            ]
                        )

                if has_prehash:
                    hv = memref.load(prehash_ref, r_addr)
                elif cache_in_regs:
                    hv = c32(0x9E3779B9)
                    for wlist in cached_words:
                        for w in wlist:
                            hv = arith.muli(arith.xori(hv, w), c32(0x9E3779B1))
                    hv = h["emit_avalanche32"](hv)
                else:
                    hv = c32(0x9E3779B9)
                    for bref, cols in zip(blk_refs, block_cols):
                        floop = scf.ForOp(
                            arith.constant(h["idx_ty"], 0),
                            arith.constant(h["idx_ty"], cols),
                            arith.constant(h["idx_ty"], 1),
                            [hv],
                        )
                        with ir.InsertionPoint(floop.body):
                            w = memref.load(bref, [row_idx, floop.induction_variable])
                            acc = floop.inner_iter_args[0]
                            acc = arith.muli(arith.xori(acc, w), c32(0x9E3779B1))
                            scf.yield_([acc])
                        hv = floop.results[0]
                    hv = h["emit_avalanche32"](hv)

                head_base = h["memref_addr_i64"](scratch_ref)
                best_base = arith.addi(head_base, h["c64"](t_size * 4))
                start_s = arith.andi(hv, c32(t_mask))

                ploop = scf.WhileOp([i32, i1], [start_s, c1(False)])
                pbef = ploop.before.blocks.append(i32, i1)
                with ir.InsertionPoint(pbef):
                    scf.condition(arith.xori(pbef.arguments[1], c1(True)), list(pbef.arguments))

                paft = ploop.after.blocks.append(i32, i1)
                with ir.InsertionPoint(paft):
                    cur_s, _ = paft.arguments
                    s_ptr = h["elem_addr_i64"](head_base, cur_s, 4)
                    obs = h["ld_relaxed_u32"](s_ptr)

                    try_cas = arith.cmpi(arith.CmpIPredicate.eq, obs, c32(_EMPTY))
                    cas_if = scf.IfOp(try_cas, [i32, i1], has_else=True)
                    with ir.InsertionPoint(cas_if.then_block):
                        prev = h["atomic_cas_u32"](s_ptr, c32(_EMPTY), row)
                        won = arith.cmpi(arith.CmpIPredicate.eq, prev, c32(_EMPTY))
                        scf.yield_([prev, won])
                    with ir.InsertionPoint(cas_if.else_block):
                        scf.yield_([obs, c1(False)])

                    owner = cas_if.results[0]
                    claimed = cas_if.results[1]

                    cmp_if = scf.IfOp(claimed, [i1], has_else=True)
                    with ir.InsertionPoint(cmp_if.then_block):
                        scf.yield_([c1(True)])
                    with ir.InsertionPoint(cmp_if.else_block):
                        if cache_in_regs:
                            # Compare owner row in GMEM against our already-in-register words!
                            own_idx = u32_to_idx(owner)
                            eq = c1(True)
                            for bref, wlist in zip(blk_refs, cached_words):
                                for c, my_w in enumerate(wlist):
                                    ow = memref.load(
                                        bref, [own_idx, arith.constant(h["idx_ty"], c)]
                                    )
                                    eq = arith.andi(
                                        eq, arith.cmpi(arith.CmpIPredicate.eq, ow, my_w)
                                    )
                            scf.yield_([eq])
                        else:
                            eq = h["emit_scalar_keys_equal"](
                                blk_refs,
                                blk_refs,
                                tuple((False, cols) for cols in block_cols),
                                owner,
                                row,
                            )
                            scf.yield_([eq])

                    matched = cmp_if.result
                    next_s = arith.select(
                        matched, cur_s, arith.andi(arith.addi(cur_s, c32(1)), c32(t_mask))
                    )
                    scf.yield_([next_s, matched])

                fin_s = ploop.results[0]

                if use_u64_best:
                    p_val = memref.load(prio_ref, r_addr)
                    val64 = arith.ori(
                        arith.shli(arith.extui(i64, p_val), h["c64"](32)),
                        arith.extui(i64, row),
                    )
                    b_ptr = h["elem_addr_i64"](best_base, fin_s, 8)
                    _ = h["atomic_min_u64"](b_ptr, val64)
                elif pack_prio32:
                    p_val = memref.load(prio_ref, r_addr)
                    val32 = arith.ori(arith.shli(p_val, c32(16)), row)
                    b_ptr = h["elem_addr_i64"](best_base, fin_s, 4)
                    _ = h["atomic_min_u32"](b_ptr, val32)
                else:
                    b_ptr = h["elem_addr_i64"](best_base, fin_s, 4)
                    _ = h["atomic_min_u32"](b_ptr, row)

                scf.yield_([fin_s])

            with ir.InsertionPoint(if_act.else_block):
                scf.yield_([c32(0)])

            memref.store(if_act.result, slot_out_ref, r_addr)

    def kernel(*all_refs):
        body(*all_refs, jax.lax.axis_index("tile"))

    scratch_mut = jax.new_ref(scratch_init)

    my_slots = plgpu.kernel(
        kernel,
        out_type=jax.ShapeDtypeStruct((n,), jnp.uint32),
        grid=(num_tiles,),
        grid_names=("tile",),
        compiler_params=plgpu.CompilerParams(lowering_semantics=mgpu.LoweringSemantics.Lane),
    )(scratch_mut, *nonempty_blocks, prio_u32, prehash_u32, filled_u8)

    scratch_final = jax.freeze(scratch_mut)

    if use_u64_best:
        winners = scratch_final[jnp.uint32(t_size) + my_slots * jnp.uint32(2)]
    elif pack_prio32:
        winners = scratch_final[jnp.uint32(t_size) + my_slots] & jnp.uint32(0xFFFF)
    else:
        winners = scratch_final[jnp.uint32(t_size) + my_slots]
    rows_u32 = jnp.arange(n, dtype=jnp.uint32)
    is_winner = winners == rows_u32
    if filled is None:
        return is_winner, winners.astype(jnp.int32)
    return jnp.logical_and(filled, is_winner), jnp.where(
        filled, winners.astype(jnp.int32), jnp.int32(0)
    )


def mosaic_unique_mask(
    blocks: Sequence[jax.Array],
    n: int,
    key: jax.Array | None,
    filled: jax.Array | None,
) -> jax.Array:
    """Compute exact priority-aware ``unique_mask`` via an L2-resident Mosaic GPU table."""
    mask, _ = mosaic_unique_mask_with_reps(blocks, n, key, filled)
    return mask
