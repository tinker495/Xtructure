"""Shared Mosaic GPU (CUDA SM80+) capability checks and MLIR/PTX helpers for HashTable."""

from __future__ import annotations

from collections.abc import Sequence

import jax
import jax.numpy as jnp

from . import target_platform

_MOSAIC_SUPPORTED_LEAF_DTYPES = (
    jnp.uint8,
    jnp.int8,
    jnp.uint16,
    jnp.int16,
    jnp.uint32,
    jnp.int32,
    jnp.float16,
    jnp.bfloat16,
    jnp.float32,
)


def supports_mosaic_cuda() -> bool:
    """Return True when the active trace target supports SM80+ Mosaic GPU kernels."""
    if jax.__version_info__ < (0, 12, 1) or target_platform() != "gpu":
        return False

    from jax.extend import backend

    device = backend.get_default_device()
    target = jax.sharding.get_abstract_mesh().abstract_device
    if target is not None and target.device_kind != device.device_kind:
        return False
    return (
        device.client.platform_version.startswith("cuda ")
        and int(device.compute_capability.split(".")[0]) >= 8
    )


def leaves_supported_by_mosaic(leaves: Sequence[jax.Array]) -> bool:
    """Return True when all key leaves have Mosaic-supported static dtypes and non-empty shape."""
    if not leaves or len(leaves) > 16:
        return False
    for leaf in leaves:
        if leaf.ndim < 1:
            return False
        if jnp.dtype(leaf.dtype) not in _MOSAIC_SUPPORTED_LEAF_DTYPES:
            return False
    return True


def pack_leaf_for_mosaic(leaf: jax.Array) -> tuple[jax.Array, bool, int]:
    """Flatten a batched leaf ``(N, *item)`` to 2D ``(N, cols)`` and pack u8/u16 words when aligned.

    Returns ``(arr_2d, is_float, cols)``.
    Integer/unsigned leaves whose row byte width is divisible by 4 are zero-copy bitcast
    to ``uint32`` so key comparisons and copies operate 4x wider with identical bitwise equality.
    Floating-point leaves preserve their exact dtype so MLIR emits IEEE ``cmpf oeq``
    (preserving ``-0.0 == +0.0`` and ``NaN != NaN``).
    """
    n = leaf.shape[0]
    dtype = jnp.dtype(leaf.dtype)
    cols = leaf.size // n if n > 0 else int(jnp.prod(jnp.array(leaf.shape[1:], dtype=jnp.int64)))
    if jnp.issubdtype(dtype, jnp.floating):
        return leaf.reshape(n, cols), True, cols

    itemsize = dtype.itemsize
    row_bytes = cols * itemsize
    if itemsize == 4:
        arr_u32 = jax.lax.bitcast_convert_type(leaf.reshape(n, cols), jnp.uint32)
        return arr_u32, False, cols
    if itemsize == 1 and row_bytes > 0 and row_bytes % 4 == 0:
        u8 = jax.lax.bitcast_convert_type(leaf.reshape(n, row_bytes // 4, 4), jnp.uint8)
        arr_u32 = jax.lax.bitcast_convert_type(u8, jnp.uint32).reshape(n, row_bytes // 4)
        return arr_u32, False, row_bytes // 4
    if itemsize == 2 and row_bytes > 0 and row_bytes % 4 == 0:
        u16 = jax.lax.bitcast_convert_type(leaf.reshape(n, row_bytes // 4, 2), jnp.uint16)
        arr_u32 = jax.lax.bitcast_convert_type(u16, jnp.uint32).reshape(n, row_bytes // 4)
        return arr_u32, False, row_bytes // 4
    # Unaligned u8/i8/u16/i16: bitcast to unsigned of same width
    unsigned = jnp.uint8 if itemsize == 1 else jnp.uint16
    return jax.lax.bitcast_convert_type(leaf.reshape(n, cols), unsigned), False, cols


def pack_leaf_raw_2d(leaf: jax.Array) -> tuple[jax.Array, int]:
    """Flatten ``(N, *item)`` to ``(N, cols)`` preserving exact dtype (for in-place refs)."""
    n = leaf.shape[0]
    cols = leaf.size // n if n > 0 else int(jnp.prod(jnp.array(leaf.shape[1:], dtype=jnp.int64)))
    return leaf.reshape(n, cols), cols


# ---------------------------------------------------------------------------
# MLIR / NVVM / PTX building blocks (imported lazily inside inline_mgpu)
# ---------------------------------------------------------------------------


def mlir_helpers():
    """Return a namespace of tiny MLIR/NVVM/PTX emitters for Mosaic Lane kernels."""
    from jax.experimental.mosaic import gpu as mgpu
    from jax.experimental.mosaic.gpu import utils as mgpu_utils
    from jaxlib.mlir import ir
    from jaxlib.mlir.dialects import arith, llvm, memref, nvvm, scf

    i1 = ir.IntegerType.get_signless(1)
    i8 = ir.IntegerType.get_signless(8)
    i16 = ir.IntegerType.get_signless(16)
    i32 = ir.IntegerType.get_signless(32)
    i64 = ir.IntegerType.get_signless(64)
    idx_ty = ir.IndexType.get()

    def c1(v: bool) -> ir.Value:
        return arith.constant(i1, int(v))

    def c8(v: int) -> ir.Value:
        return arith.constant(i8, v & 0xFF)

    def c16(v: int) -> ir.Value:
        return arith.constant(i16, v & 0xFFFF)

    def c32(v: int) -> ir.Value:
        return arith.constant(i32, v if v < 0x80000000 else v - 0x100000000)

    def c64(v: int) -> ir.Value:
        return arith.constant(i64, v if v < (1 << 63) else v - (1 << 64))

    def u32_to_idx(v: ir.Value) -> ir.Value:
        return arith.index_cast(idx_ty, arith.extui(i64, v))

    def addr1(i: ir.Value) -> list[ir.Value]:
        return [u32_to_idx(i)]

    def addr2(r: ir.Value, c: ir.Value) -> list[ir.Value]:
        return [u32_to_idx(r), u32_to_idx(c)]

    def memref_addr_i64(mref: ir.Value) -> ir.Value:
        return llvm.ptrtoint(i64, mgpu_utils.memref_ptr(mref))

    def elem_addr_i64(base_i64: ir.Value, index_u32: ir.Value, elem_bytes: int) -> ir.Value:
        off = arith.muli(arith.extui(i64, index_u32), c64(elem_bytes))
        return arith.addi(base_i64, off)

    def lane_id() -> ir.Value:
        return nvvm.read_ptx_sreg_laneid()

    def ballot_sync(pred: ir.Value) -> ir.Value:
        return nvvm.vote_sync(c32(0xFFFFFFFF), pred, nvvm.VoteSyncKind.ballot)

    def shfl_idx_sync(val: ir.Value, src_lane: ir.Value) -> ir.Value:
        return nvvm.shfl_sync(c32(0xFFFFFFFF), val, src_lane, c32(0x1F), nvvm.ShflKind.idx)

    def cttz32(val: ir.Value) -> ir.Value:
        return mgpu_utils.inline_ptx(
            "brev.b32 $0, $1;\nclz.b32 $0, $0;",
            val,
            result_types=i32,
        )

    def popc32(val: ir.Value) -> ir.Value:
        return mgpu_utils.inline_ptx("popc.b32 $0, $1;", val, result_types=i32)

    def lanemask_lt() -> ir.Value:
        return nvvm.read_ptx_sreg_lanemask_lt()

    def mulhi_u32(a: ir.Value, b: ir.Value) -> ir.Value:
        return mgpu_utils.inline_ptx("mul.hi.u32 $0, $1, $2;", a, b, result_types=i32)

    def emit_avalanche32(x: ir.Value) -> ir.Value:
        x = arith.xori(x, arith.shrui(x, c32(16)))
        x = arith.muli(x, c32(0x85EBCA77))
        x = arith.xori(x, arith.shrui(x, c32(13)))
        x = arith.muli(x, c32(0xC2B2AE3D))
        return arith.xori(x, arith.shrui(x, c32(16)))

    def emit_hash_dual_u32_rows(
        q_refs: Sequence[ir.Value],
        leaf_cols: Sequence[int],
        qrow_u32: ir.Value,
        seed1: int,
        seed2: int,
    ) -> tuple[ir.Value, ir.Value, ir.Value]:
        """Bit-identical in-register dual hash + mixed fingerprint matching hash_fast_uint32ed_batched_dual."""
        qrow_idx = u32_to_idx(qrow_u32)
        s1 = c32(seed1 & 0xFFFFFFFF)
        s2 = c32(seed2 & 0xFFFFFFFF)
        c_delta = c32(0x9E3779B1)
        acc1 = c32(0)
        acc2 = c32(0)
        word_off = 0
        for qref, cols in zip(q_refs, leaf_cols):
            if cols <= 8:
                for c in range(cols):
                    w = memref.load(qref, [qrow_idx, arith.constant(idx_ty, c)])
                    salt = c32(((word_off + c) * 0x9E3779B1) & 0xFFFFFFFF)
                    salted = arith.xori(w, salt)
                    acc1 = arith.xori(acc1, emit_avalanche32(arith.xori(salted, s1)))
                    acc2 = arith.xori(acc2, emit_avalanche32(arith.xori(salted, s2)))
            else:
                floop = scf.ForOp(
                    arith.constant(idx_ty, 0),
                    arith.constant(idx_ty, cols),
                    arith.constant(idx_ty, 1),
                    [acc1, acc2],
                )
                with ir.InsertionPoint(floop.body):
                    c_idx = floop.induction_variable
                    a1, a2 = floop.inner_iter_args
                    w = memref.load(qref, [qrow_idx, c_idx])
                    c_u32 = arith.addi(
                        arith.trunci(i32, arith.index_cast(i64, c_idx)), c32(word_off)
                    )
                    salted = arith.xori(w, arith.muli(c_u32, c_delta))
                    a1 = arith.xori(a1, emit_avalanche32(arith.xori(salted, s1)))
                    a2 = arith.xori(a2, emit_avalanche32(arith.xori(salted, s2)))
                    scf.yield_([a1, a2])
                acc1, acc2 = floop.results[0], floop.results[1]
            word_off += cols

        k_mix = c32((word_off << 2) & 0xFFFFFFFF)
        h1 = emit_avalanche32(arith.xori(arith.xori(acc1, k_mix), s1))
        h2 = emit_avalanche32(arith.xori(arith.xori(acc2, k_mix), s2))
        # Exact match to hash_utils._mix_fingerprint(h1, h2, word_off)
        mix = arith.xori(h1, c32(0x9E3779B9))
        mix = arith.addi(
            mix,
            arith.addi(
                arith.muli(h2, c32(0x85EBCA6B)),
                c32((word_off * 0xC2B2AE35) & 0xFFFFFFFF),
            ),
        )
        mix = arith.xori(mix, arith.shrui(mix, c32(16)))
        mix = arith.muli(mix, c32(0x7FEB352D))
        h3 = arith.xori(mix, arith.shrui(mix, c32(15)))
        return h1, h2, h3

    def ld_relaxed_u32(addr: ir.Value) -> ir.Value:
        return mgpu_utils.inline_ptx(
            "ld.global.relaxed.gpu.u32 $0, [$1];",
            addr,
            result_types=i32,
            has_side_effects=True,
        )

    def ld_acquire_u32(addr: ir.Value) -> ir.Value:
        return mgpu_utils.inline_ptx(
            "ld.global.acquire.gpu.u32 $0, [$1];",
            addr,
            result_types=i32,
            has_side_effects=True,
        )

    def atomic_cas_u32(addr: ir.Value, cmp_val: ir.Value, new_val: ir.Value) -> ir.Value:
        return mgpu_utils.inline_ptx(
            "atom.global.gpu.cas.b32 $0, [$1], $2, $3;",
            addr,
            cmp_val,
            new_val,
            result_types=i32,
            has_side_effects=True,
        )

    def atomic_add_u32(addr: ir.Value, delta: ir.Value) -> ir.Value:
        return mgpu_utils.inline_ptx(
            "atom.global.gpu.add.u32 $0, [$1], $2;",
            addr,
            delta,
            result_types=i32,
            has_side_effects=True,
        )

    def atomic_or_u32(addr: ir.Value, bits: ir.Value) -> ir.Value:
        return mgpu_utils.inline_ptx(
            "atom.global.gpu.or.b32 $0, [$1], $2;",
            addr,
            bits,
            result_types=i32,
            has_side_effects=True,
        )

    def atomic_min_u32(addr: ir.Value, val: ir.Value) -> ir.Value:
        return mgpu_utils.inline_ptx(
            "atom.global.gpu.min.u32 $0, [$1], $2;",
            addr,
            val,
            result_types=i32,
            has_side_effects=True,
        )

    def atomic_min_u64(addr: ir.Value, val64: ir.Value) -> ir.Value:
        return mgpu_utils.inline_ptx(
            "atom.global.gpu.min.u64 $0, [$1], $2;",
            addr,
            val64,
            result_types=i64,
            has_side_effects=True,
        )

    def emit_scalar_keys_equal(
        table_refs: Sequence[ir.Value],
        query_refs: Sequence[ir.Value],
        leaf_meta: Sequence[tuple[bool, int]],
        slot_u32: ir.Value,
        qrow_u32: ir.Value,
    ) -> ir.Value:
        """Compare all leaves at ``table_refs[k][slot, :] == query_refs[k][qrow, :]``."""
        slot_idx = u32_to_idx(slot_u32)
        qrow_idx = u32_to_idx(qrow_u32)
        eq_all = c1(True)
        for tref, qref, (is_float, cols) in zip(table_refs, query_refs, leaf_meta):
            if cols == 0:
                continue
            if cols <= 8:
                # Fully unroll small key widths (SlidePuzzle 2-6 words, Rubik's Cube 6 words)
                for col in range(cols):
                    c_idx = arith.constant(idx_ty, col)
                    tv = memref.load(tref, [slot_idx, c_idx])
                    qv = memref.load(qref, [qrow_idx, c_idx])
                    if is_float:
                        eq = arith.cmpf(arith.CmpFPredicate.OEQ, tv, qv)
                    else:
                        eq = arith.cmpi(arith.CmpIPredicate.eq, tv, qv)
                    eq_all = arith.andi(eq_all, eq)
            else:
                # Early-exit scf.WhileOp for wide keys (e.g. 69-word BenchmarkValue)
                wloop = scf.WhileOp([i32, i1], [c32(0), eq_all])
                before_blk = wloop.before.blocks.append(i32, i1)
                with ir.InsertionPoint(before_blk):
                    c_var, ok_var = before_blk.arguments
                    cont = arith.andi(ok_var, arith.cmpi(arith.CmpIPredicate.ult, c_var, c32(cols)))
                    scf.condition(cont, [c_var, ok_var])
                after_blk = wloop.after.blocks.append(i32, i1)
                with ir.InsertionPoint(after_blk):
                    c_var, ok_var = after_blk.arguments
                    c_idx = u32_to_idx(c_var)
                    tv = memref.load(tref, [slot_idx, c_idx])
                    qv = memref.load(qref, [qrow_idx, c_idx])
                    if is_float:
                        eq = arith.cmpf(arith.CmpFPredicate.OEQ, tv, qv)
                    else:
                        eq = arith.cmpi(arith.CmpIPredicate.eq, tv, qv)
                    scf.yield_([arith.addi(c_var, c32(1)), arith.andi(ok_var, eq)])
                eq_all = wloop.results[1]
        return eq_all

    def emit_scalar_copy_key(
        dst_refs: Sequence[ir.Value],
        src_refs: Sequence[ir.Value],
        leaf_cols: Sequence[int],
        dst_slot_u32: ir.Value,
        src_row_u32: ir.Value,
    ) -> None:
        """Copy all leaves from ``src_refs[k][src_row, :]`` into ``dst_refs[k][dst_slot, :]``."""
        dst_idx = u32_to_idx(dst_slot_u32)
        src_idx = u32_to_idx(src_row_u32)
        for dref, sref, cols in zip(dst_refs, src_refs, leaf_cols):
            if cols == 0:
                continue
            if cols <= 8:
                for col in range(cols):
                    c_idx = arith.constant(idx_ty, col)
                    val = memref.load(sref, [src_idx, c_idx])
                    memref.store(val, dref, [dst_idx, c_idx])
            else:
                floop = scf.ForOp(
                    arith.constant(idx_ty, 0),
                    arith.constant(idx_ty, cols),
                    arith.constant(idx_ty, 1),
                )
                with ir.InsertionPoint(floop.body):
                    c_idx = floop.induction_variable
                    val = memref.load(sref, [src_idx, c_idx])
                    memref.store(val, dref, [dst_idx, c_idx])
                    scf.yield_([])

    return {
        "mgpu": mgpu,
        "ir": ir,
        "arith": arith,
        "llvm": llvm,
        "memref": memref,
        "nvvm": nvvm,
        "scf": scf,
        "i1": i1,
        "i8": i8,
        "i16": i16,
        "i32": i32,
        "i64": i64,
        "idx_ty": idx_ty,
        "c1": c1,
        "c8": c8,
        "c16": c16,
        "c32": c32,
        "c64": c64,
        "u32_to_idx": u32_to_idx,
        "addr1": addr1,
        "addr2": addr2,
        "memref_addr_i64": memref_addr_i64,
        "elem_addr_i64": elem_addr_i64,
        "lane_id": lane_id,
        "ballot_sync": ballot_sync,
        "shfl_idx_sync": shfl_idx_sync,
        "cttz32": cttz32,
        "popc32": popc32,
        "lanemask_lt": lanemask_lt,
        "mulhi_u32": mulhi_u32,
        "emit_avalanche32": emit_avalanche32,
        "emit_hash_dual_u32_rows": emit_hash_dual_u32_rows,
        "ld_relaxed_u32": ld_relaxed_u32,
        "ld_acquire_u32": ld_acquire_u32,
        "atomic_cas_u32": atomic_cas_u32,
        "atomic_add_u32": atomic_add_u32,
        "atomic_or_u32": atomic_or_u32,
        "atomic_min_u32": atomic_min_u32,
        "atomic_min_u64": atomic_min_u64,
        "emit_scalar_keys_equal": emit_scalar_keys_equal,
        "emit_scalar_copy_key": emit_scalar_copy_key,
    }
