"""Stable two-run merge for CUDA, with one Mosaic GPU lane per input key."""

import jax
import jax.numpy as jnp
from jax.experimental.mosaic import gpu as mgpu
from jax.pallas import mosaic_gpu as plgpu
from jaxlib.mlir import ir
from jaxlib.mlir.dialects import arith, memref, scf

# A Mosaic warpgroup has 128 lanes. Assign whole warpgroups to a single run.
_LANES = 128


def _i32(value: int) -> ir.Value:
    return arith.constant(ir.IntegerType.get_signless(32), value)


def _address(index: ir.Value) -> list[ir.Value]:
    return [arith.index_cast(ir.IndexType.get(), index)]


def _rank(other: ir.Value, length: int, key: ir.Value, from_left: bool) -> ir.Value:
    """Count strictly smaller right keys or smaller-or-equal left keys, with NaNs last."""
    count = _i32(0)
    isnan = arith.cmpf(arith.CmpFPredicate.UNO, key, key)
    for bit in reversed(range(length.bit_length())):
        # Test successive bits of the insertion point without reading past the run.
        end = arith.minui(arith.addi(count, _i32(1 << bit)), _i32(length))
        probe = memref.load(other, _address(arith.subi(end, _i32(1))))
        if from_left:
            advance = arith.select(
                isnan,
                arith.cmpf(arith.CmpFPredicate.ORD, probe, probe),
                arith.cmpf(arith.CmpFPredicate.OLT, probe, key),
            )
        else:
            advance = arith.ori(isnan, arith.cmpf(arith.CmpFPredicate.OLE, probe, key))
        count = arith.select(advance, end, count)
    return count


def merge_mosaic(a: jax.Array, b: jax.Array) -> tuple[jax.Array, jax.Array]:
    """Merge two nonempty sorted runs of equal dtype and return their source indices."""
    n, m = a.size, b.size
    left_tiles = (n + _LANES - 1) // _LANES
    reader = plgpu.RefType(write=False)
    writer = plgpu.RefType(read=False)

    # Lane-dependent probes and stores require scalar addresses inside the warpgroup.
    @plgpu.inline_mgpu(arg_types=(reader, reader, writer, writer, plgpu.Layout.WG_SPLAT(())))
    def merge_tile(ctx, left, right, keys, indices, block):
        def read(src, index):
            return memref.load(src, _address(_i32(index)))

        tile = block.registers.item()
        left_first = arith.cmpf(arith.CmpFPredicate.OLE, read(left, n - 1), read(right, 0))
        right_first = arith.cmpf(arith.CmpFPredicate.OLT, read(right, m - 1), read(left, 0))
        disjoint = arith.ori(left_first, right_first)

        def write_run(source, other, base, from_left):
            size, length = (n, m) if from_left else (m, n)
            lane = arith.addi(arith.muli(base, _i32(_LANES)), mgpu.thread_idx())
            with mgpu.when(arith.cmpi(arith.CmpIPredicate.ult, lane, _i32(size))):
                key = memref.load(source, _address(lane))
                offset = scf.IfOp(disjoint, [ir.IntegerType.get_signless(32)], has_else=True)
                with ir.InsertionPoint(offset.then_block):
                    first = left_first if from_left else right_first
                    scf.yield_([arith.select(first, _i32(0), _i32(length))])
                with ir.InsertionPoint(offset.regions[1].blocks[0]):
                    scf.yield_([_rank(other, length, key, from_left)])
                dest = _address(arith.addi(lane, offset.result))
                memref.store(key, keys, dest)
                memref.store(lane if from_left else arith.addi(_i32(n), lane), indices, dest)

        group = scf.IfOp(arith.cmpi(arith.CmpIPredicate.ult, tile, _i32(left_tiles)), has_else=True)
        with ir.InsertionPoint(group.then_block):
            write_run(left, right, tile, True)
            scf.yield_([])
        with ir.InsertionPoint(group.regions[1].blocks[0]):
            write_run(right, left, arith.subi(tile, _i32(left_tiles)), False)
            scf.yield_([])

    def kernel(left, right, keys, indices):
        # A named axis preserves the tile index under vmap.
        merge_tile(left, right, keys, indices, jax.lax.axis_index("tile"))

    return plgpu.kernel(
        kernel,
        out_type=(
            jax.ShapeDtypeStruct((n + m,), a.dtype),
            jax.ShapeDtypeStruct((n + m,), jnp.int32),
        ),
        grid=(left_tiles + (m + _LANES - 1) // _LANES,),
        grid_names=("tile",),
        compiler_params=plgpu.CompilerParams(lowering_semantics=mgpu.LoweringSemantics.Lane),
    )(a, b)
