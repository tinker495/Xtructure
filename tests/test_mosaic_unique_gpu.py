"""SM80+ GPU differential parity tests for L2-resident Mosaic unique_mask deduplication."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from xtructure import numpy as xnp
from xtructure.core.hash import batched_leaf_to_uint32_rows
from xtructure.core.mosaic_utils import supports_mosaic_cuda
from xtructure.core.xtructure_numpy.dataclass_ops.mosaic_unique import (
    mosaic_unique_mask,
    mosaic_unique_mask_with_reps,
)
from xtructure.core.xtructure_numpy.dataclass_ops.unique_ops import _unique_mask_from_uint32_rows
from xtructure.hashtable.hash_utils import (
    _compute_unique_mask_from_uint32eds,
    _compute_unique_mask_from_uint32eds_xla,
)


def _require_mosaic() -> None:
    if jax.default_backend() != "gpu" or not supports_mosaic_cuda():
        pytest.skip("SM80+ Mosaic CUDA GPU unavailable")


def _xla_unique_mask_exact(
    blocks: list[jax.Array], n: int, key: jax.Array | None, filled: jax.Array | None
) -> jax.Array:
    perm, starts = _unique_mask_from_uint32_rows(blocks, n, key, filled, exact=True)
    return jnp.zeros(n, dtype=jnp.bool_).at[perm].set(starts, unique_indices=True)


@pytest.mark.gpu
@pytest.mark.parametrize("width", [1, 2, 6, 12, 69])
@pytest.mark.parametrize("batch_size", [256, 4096])
@pytest.mark.parametrize(
    "prio_dtype", [None, jnp.float16, jnp.bfloat16, jnp.float32, jnp.int32, jnp.uint32]
)
def test_mosaic_unique_mask_matches_xla_exact_across_widths_and_priorities(
    width: int, batch_size: int, prio_dtype
):
    # Author: tinker495. Verify L2 Mosaic deduplication (both 32-bit packed f16/bf16 and
    # 64-bit f32/i32/u32 atomic-min paths, plus in-register <=8 and loop >8 key checks)
    # is 100% bit-identical to exact XLA sorting including -0.0, +0.0, +/-inf, and NaNs.
    _require_mosaic()
    keys = jax.random.randint(
        jax.random.PRNGKey(width * 1000 + batch_size),
        (batch_size, width),
        0,
        2**20,
        dtype=jnp.uint32,
    )
    half = batch_size // 3
    keys = keys.at[batch_size - half :].set(keys[:half])
    filled = jax.random.bernoulli(jax.random.PRNGKey(17), p=0.9, shape=(batch_size,))

    if prio_dtype is None:
        prio = None
    elif jnp.issubdtype(prio_dtype, jnp.integer):
        lo = 0 if jnp.issubdtype(prio_dtype, jnp.unsignedinteger) else -50
        prio = jax.random.randint(jax.random.PRNGKey(23), (batch_size,), lo, 50, dtype=prio_dtype)
    else:
        prio = jax.random.uniform(
            jax.random.PRNGKey(23), (batch_size,), dtype=prio_dtype, minval=-5.0, maxval=5.0
        )
        # Inject signed zeros, infinities, and signed NaNs on duplicate rows.
        specials = jnp.asarray([-0.0, 0.0, np.inf, -np.inf, np.nan, -np.nan], dtype=prio_dtype)
        prio = (
            prio.at[:6]
            .set(specials)
            .at[batch_size - half : batch_size - half + 6]
            .set(specials[::-1])
        )

    blocks = [batched_leaf_to_uint32_rows(keys, batch_size)]
    got = jax.jit(lambda b, k, f: mosaic_unique_mask(b, batch_size, k, f))(blocks, prio, filled)
    ref = jax.jit(lambda b, k, f: _xla_unique_mask_exact(b, batch_size, k, f))(blocks, prio, filled)
    assert np.array_equal(np.asarray(got), np.asarray(ref))


@pytest.mark.gpu
def test_mosaic_unique_mask_forced_hash_collision_and_vmap():
    # Author: tinker495. Adversarial all-zero prehashes must still resolve every multi-word
    # distinct key exactly without false merges, and vmapped batches must match XLA.
    _require_mosaic()
    n = 512
    keys = jax.random.randint(jax.random.PRNGKey(77), (n, 6), 0, 2**18, dtype=jnp.uint32)
    keys = keys.at[256:].set(keys[:256])
    filled = jax.random.bernoulli(jax.random.PRNGKey(78), p=0.85, shape=(n,))
    zeros_hash = jnp.zeros((n,), dtype=jnp.uint32)

    got_m, got_rep = jax.jit(
        lambda u, f, h: mosaic_unique_mask_with_reps((u,), n, None, f, row_hash=h)
    )(keys, filled, zeros_hash)
    ref_m, ref_rep = jax.jit(_compute_unique_mask_from_uint32eds_xla)(keys, filled, zeros_hash)
    assert np.array_equal(np.asarray(got_m), np.asarray(ref_m))
    assert np.array_equal(np.asarray(got_rep), np.asarray(ref_rep))

    # End-to-end public xnp.unique_mask under vmap.
    batch_keys = jax.random.randint(jax.random.PRNGKey(81), (3, n, 4), 0, 200, dtype=jnp.uint32)
    batch_costs = jax.random.uniform(jax.random.PRNGKey(82), (3, n), dtype=jnp.float16)
    batch_filled = jax.random.bernoulli(jax.random.PRNGKey(83), p=0.9, shape=(3, n))
    got_vmap = jax.jit(jax.vmap(lambda k, c, f: xnp.unique_mask(k, c, f, exact=True)))(
        batch_keys, batch_costs, batch_filled
    )
    ref_vmap = jax.jit(
        jax.vmap(
            lambda k, c, f: _xla_unique_mask_exact([batched_leaf_to_uint32_rows(k, n)], n, c, f)
        )
    )(batch_keys, batch_costs, batch_filled)
    assert np.array_equal(np.asarray(got_vmap), np.asarray(ref_vmap))

    # Public hash_utils representative parity on normal hashes.
    got_hm, got_hr = jax.jit(_compute_unique_mask_from_uint32eds)(keys, filled)
    ref_hm, ref_hr = jax.jit(_compute_unique_mask_from_uint32eds_xla)(keys, filled)
    assert np.array_equal(np.asarray(got_hm), np.asarray(ref_hm))
    assert np.array_equal(np.asarray(got_hr), np.asarray(ref_hr))
