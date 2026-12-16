"""Stable parallel merge of two nondecreasing runs on GPU."""

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import triton as pltriton

BLOCK_SIZE = 128


def merge_parallel_kernel(a, b, out_keys, out_indices):
    n, m = a.shape[0], b.shape[0]
    # A tile searches a single opposite run, so each probe needs only one load.
    a_tiles = pl.cdiv(n, BLOCK_SIZE)
    tile = pl.program_id(0)
    # Only A can be copied before B at an equal boundary.
    a_first = a[n - 1] <= b[0]
    b_first = b[m - 1] < a[0]

    def write_run(source, other, block, from_a):
        lane = block * BLOCK_SIZE + jnp.arange(BLOCK_SIZE, dtype=jnp.int32)
        valid = lane < source.shape[0]
        key = pltriton.load(source.at[lane], mask=valid, other=0)
        length = other.shape[0]

        def ranks():
            """Count B < A or A <= B, with NaNs ordered last as in the input sort."""
            count = jnp.zeros_like(lane)
            for bit in reversed(range(length.bit_length())):
                # Try each bit from high to low. The probe stays in [0, length).
                end = jnp.minimum(count + (1 << bit), length)
                probe = pltriton.load(other.at[end - 1])
                if from_a:
                    advance = jnp.where(jnp.isnan(key), ~jnp.isnan(probe), probe < key)
                else:
                    advance = (probe <= key) | jnp.isnan(key)
                count = jnp.where(advance, end, count)
            return count

        def ordered():
            first = a_first if from_a else b_first
            return jnp.full_like(lane, (~first).astype(jnp.int32) * length)

        pos = lane + jax.lax.cond(a_first | b_first, ordered, ranks)
        index = lane if from_a else n + lane
        pltriton.store(out_keys.at[pos], key.astype(out_keys.dtype), mask=valid)
        pltriton.store(out_indices.at[pos], index, mask=valid)

    jax.lax.cond(
        tile < a_tiles,
        lambda: write_run(a, b, tile, True),
        lambda: write_run(b, a, tile - a_tiles, False),
    )


@jax.jit
def merge_arrays_parallel(ak: jax.Array, bk: jax.Array) -> tuple[jax.Array, jax.Array]:
    """Return merged keys and their original indices in the concatenated inputs."""
    if ak.ndim != 1 or bk.ndim != 1:
        raise ValueError("Input arrays ak and bk must be 1D.")

    n, m = ak.shape[0], bk.shape[0]
    if not n or not m:
        return jnp.concatenate((ak, bk)), jnp.arange(n + m, dtype=jnp.int32)

    return pl.pallas_call(
        merge_parallel_kernel,
        grid=(pl.cdiv(n, BLOCK_SIZE) + pl.cdiv(m, BLOCK_SIZE),),
        out_shape=(
            jax.ShapeDtypeStruct((n + m,), jnp.result_type(ak.dtype, bk.dtype)),
            jax.ShapeDtypeStruct((n + m,), jnp.int32),
        ),
    )(ak, bk)
