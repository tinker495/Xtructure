"""Unit and SM80+ GPU differential tests for shared Mosaic GPU utilities."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from xtructure.core.hash import batched_tree_to_uint32_rows, hash_fast_uint32ed_batched
from xtructure.core.mosaic_utils import (
    can_use_fused_u32_hash,
    leaves_supported_by_mosaic,
    mlir_helpers,
    pack_leaf_for_mosaic,
    pack_leaf_raw_2d,
    supports_mosaic_cuda,
)
from xtructure.hashtable.constants import DOUBLE_HASH_SECONDARY_DELTA
from xtructure.hashtable.hash_utils import _mix_fingerprint


def test_leaf_support_and_packing_contracts():
    # Author: tinker495. Verify Mosaic capability guards and zero-copy leaf packing
    # preserve alignment boundaries and float dtypes (required for IEEE -0.0 == +0.0 / NaN != NaN).
    aligned_u8 = jnp.arange(4 * 8, dtype=jnp.uint8).reshape(4, 2, 4)
    packed, is_flt, cols = pack_leaf_for_mosaic(aligned_u8)
    assert not is_flt and packed.dtype == jnp.uint32 and packed.shape == (4, 2) and cols == 2

    unaligned_u8 = jnp.arange(4 * 5, dtype=jnp.uint8).reshape(4, 5)
    packed_u, is_flt_u, cols_u = pack_leaf_for_mosaic(unaligned_u8)
    assert not is_flt_u and packed_u.dtype == jnp.uint8 and packed_u.shape == (4, 5) and cols_u == 5

    flt = jnp.array([[-0.0, 1.0], [0.0, jnp.nan]], dtype=jnp.float32)
    packed_f, is_flt_f, cols_f = pack_leaf_for_mosaic(flt)
    assert is_flt_f and packed_f.dtype == jnp.float32 and packed_f.shape == (2, 2) and cols_f == 2

    raw, raw_cols = pack_leaf_raw_2d(aligned_u8)
    assert raw.dtype == jnp.uint8 and raw.shape == (4, 8) and raw_cols == 8

    assert leaves_supported_by_mosaic([aligned_u8, flt])
    assert not leaves_supported_by_mosaic([])
    assert not leaves_supported_by_mosaic([jnp.array(1, dtype=jnp.uint32)])

    assert can_use_fused_u32_hash((aligned_u8, jnp.zeros((4, 3), dtype=jnp.uint32)))
    assert not can_use_fused_u32_hash(unaligned_u8)
    assert not can_use_fused_u32_hash(flt)


@pytest.mark.gpu
@pytest.mark.parametrize("width", [2, 6, 20])
def test_emit_hash_dual_u32_rows_and_mulhi_match_xla(width: int):
    # Author: tinker495. Verify in-register Mosaic dual hashing (both unrolled <=8 and
    # scf.ForOp >8 paths) and PTX mul.hi.u32 match XLA bit-for-bit before hash kernels rely on them.
    if jax.default_backend() != "gpu" or not supports_mosaic_cuda():
        pytest.skip("SM80+ Mosaic CUDA GPU unavailable")

    from jax.experimental.mosaic import gpu as mgpu
    from jax.pallas import mosaic_gpu as plgpu

    n = 256
    seed1 = 42
    seed2 = int(seed1 ^ int(DOUBLE_HASH_SECONDARY_DELTA))
    modulus = 1_234_567
    keys = jax.random.randint(jax.random.PRNGKey(width), (n, width), 0, 2**30, dtype=jnp.uint32)

    reader = plgpu.RefType(write=False)
    writer = plgpu.RefType(read=False)

    @plgpu.inline_mgpu(
        arg_types=(reader, writer, writer, writer, writer, plgpu.Layout.WG_SPLAT(()))
    )
    def body(ctx, q_ref, h1_out, h2_out, fp_out, mh_out, tile):
        del ctx
        h = mlir_helpers()
        arith, memref = h["arith"], h["memref"]
        c32, addr1 = h["c32"], h["addr1"]
        row = arith.addi(arith.muli(tile.registers.item(), c32(128)), mgpu.thread_idx())
        with mgpu.when(arith.cmpi(arith.CmpIPredicate.ult, row, c32(n))):
            h1, h2, h3 = h["emit_hash_dual_u32_rows"]([q_ref], [width], row, seed1, seed2)
            mh = h["mulhi_u32"](h1, c32(modulus))
            a = addr1(row)
            memref.store(h1, h1_out, a)
            memref.store(h2, h2_out, a)
            memref.store(h3, fp_out, a)
            memref.store(mh, mh_out, a)

    def kernel(*refs):
        body(*refs, jax.lax.axis_index("tile"))

    out_spec = jax.ShapeDtypeStruct((n,), jnp.uint32)
    got_h1, got_h2, got_fp, got_mh = jax.jit(
        plgpu.kernel(
            kernel,
            out_type=(out_spec, out_spec, out_spec, out_spec),
            grid=(n // 128,),
            grid_names=("tile",),
            compiler_params=plgpu.CompilerParams(lowering_semantics=mgpu.LoweringSemantics.Lane),
        )
    )(keys)

    u32 = batched_tree_to_uint32_rows(keys)
    ref_h1 = hash_fast_uint32ed_batched(u32, jnp.uint32(seed1))
    ref_h2 = hash_fast_uint32ed_batched(u32, jnp.uint32(seed2))
    ref_fp = _mix_fingerprint(ref_h1, ref_h2, jnp.uint32(width))
    ref_mh = (np.asarray(ref_h1, dtype=np.uint64) * np.uint64(modulus)) >> np.uint64(32)

    assert np.array_equal(np.asarray(got_h1), np.asarray(ref_h1))
    assert np.array_equal(np.asarray(got_h2), np.asarray(ref_h2))
    assert np.array_equal(np.asarray(got_fp), np.asarray(ref_fp))
    assert np.array_equal(np.asarray(got_mh), ref_mh.astype(np.uint32))
