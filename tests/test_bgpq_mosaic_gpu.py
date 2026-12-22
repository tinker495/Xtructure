"""GPU differential parity tests for BGPQ Mosaic merge vs XLA reference merge."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from xtructure.bgpq._insert import _merge_xla, _supports_mosaic_cuda


def _require_mosaic_cuda(dtype) -> None:
    if jax.default_backend() != "gpu" or not _supports_mosaic_cuda(dtype):
        pytest.skip(f"Mosaic CUDA SM80+ merge kernel unavailable for dtype={dtype}")


@pytest.mark.gpu
@pytest.mark.parametrize("block_size", [256, 512, 1024, 4096])
@pytest.mark.parametrize("dtype", [jnp.float16, jnp.float32], ids=["float16", "float32"])
def test_merge_mosaic_matches_xla_on_overlapping_ties_and_inf(block_size, dtype):
    # Author: tinker495. Differential check of SM80+ `merge_mosaic` against `_merge_xla`
    # across block sizes and dtypes with heavy key ties and +inf padding tails.
    _require_mosaic_cuda(dtype)
    from xtructure.bgpq._mosaic import merge_mosaic

    rng = np.random.default_rng(block_size + (1 if dtype == jnp.float16 else 2))
    # Draw strictly positive discrete keys with heavy ties + +inf tails so
    # stability (A-before-B on equal keys and +inf padding) is thoroughly exercised.
    a_np = np.sort(rng.integers(1, 32, size=block_size).astype(np.float32))
    b_np = np.sort(rng.integers(1, 32, size=block_size).astype(np.float32))
    a_np[-block_size // 8 :] = np.inf
    b_np[-block_size // 6 :] = np.inf

    a = jnp.asarray(a_np, dtype=dtype)
    b = jnp.asarray(b_np, dtype=dtype)

    got_keys, got_idx = jax.jit(merge_mosaic)(a, b)
    ref_keys, ref_idx = jax.jit(_merge_xla)(a, b)

    assert jnp.array_equal(got_keys, ref_keys)
    assert jnp.array_equal(got_idx, ref_idx)


@pytest.mark.gpu
@pytest.mark.parametrize("dtype", [jnp.float16, jnp.float32], ids=["float16", "float32"])
def test_merge_mosaic_matches_xla_on_non_128_tails_disjoint_and_vmap(dtype):
    # Author: tinker495. Verify non-128 warpgroup tails, both disjoint fast paths
    # (left <= right and right < left), and vmapped tile indexing match `_merge_xla`.
    _require_mosaic_cuda(dtype)
    from xtructure.bgpq._mosaic import merge_mosaic

    jitted_mosaic = jax.jit(merge_mosaic)
    jitted_xla = jax.jit(_merge_xla)

    # Non-128 asymmetric lengths with ties and +inf tails.
    a_tail = jnp.asarray(
        np.sort(np.concatenate([np.arange(1, 281, dtype=np.float32) % 29 + 1.0, [np.inf] * 20])),
        dtype=dtype,
    )
    b_tail = jnp.asarray(
        np.sort(np.concatenate([np.arange(1, 241, dtype=np.float32) % 29 + 1.0, [np.inf] * 20])),
        dtype=dtype,
    )
    got_k, got_i = jitted_mosaic(a_tail, b_tail)
    ref_k, ref_i = jitted_xla(a_tail, b_tail)
    assert jnp.array_equal(got_k, ref_k)
    assert jnp.array_equal(got_i, ref_i)

    # Disjoint fast-path: left <= right (including boundary tie left[-1] == right[0]).
    left_lo = jnp.linspace(1.0, 10.0, 512, dtype=dtype)
    right_hi = jnp.linspace(10.0, 20.0, 512, dtype=dtype)
    for lhs, rhs in ((left_lo, right_hi), (right_hi + jnp.asarray(1.0, dtype=dtype), left_lo)):
        got_k, got_i = jitted_mosaic(lhs, rhs)
        ref_k, ref_i = jitted_xla(lhs, rhs)
        assert jnp.array_equal(got_k, ref_k)
        assert jnp.array_equal(got_i, ref_i)

    # Batched vmap parity (verifies named "tile" axis inside kernel).
    batch_a = jnp.stack([left_lo, right_hi, left_lo + jnp.asarray(5.0, dtype=dtype)])
    batch_b = jnp.stack([right_hi, left_lo, left_lo + jnp.asarray(2.0, dtype=dtype)])
    got_bk, got_bi = jax.jit(jax.vmap(merge_mosaic))(batch_a, batch_b)
    ref_bk, ref_bi = jax.jit(jax.vmap(_merge_xla))(batch_a, batch_b)
    assert jnp.array_equal(got_bk, ref_bk)
    assert jnp.array_equal(got_bi, ref_bi)


@pytest.mark.gpu
@pytest.mark.parametrize("block_size", [256, 512, 4096])
@pytest.mark.parametrize("dtype", [jnp.float16, jnp.float32], ids=["float16", "float32"])
def test_merge_mosaic_matches_xla_on_signed_zeros_and_nans(block_size, dtype):
    # Author: tinker495. The kernel compares zeros as equal and places NaNs last.
    # `_merge_xla` agrees only because `jax.lax.sort` normalizes both before it
    # compares. A change to that normalization would make pop order depend on
    # the backend, so compare source indices for mixed signs of zero and NaN.
    _require_mosaic_cuda(dtype)
    from xtructure.bgpq._mosaic import merge_mosaic

    np_dtype = np.dtype(dtype)
    quarter = block_size // 4

    def run(seed: int) -> jax.Array:
        rng = np.random.default_rng(seed)
        zeros = np.where(rng.random(quarter) < 0.5, -0.0, 0.0)
        positive = np.sort(rng.integers(1, 9, size=2 * quarter))
        signs = np.where(rng.random(quarter - 8) < 0.5, -1.0, 1.0)
        nans = np.copysign(np.nan, signs)
        keys = np.concatenate([zeros, positive, np.full(8, np.inf), nans]).astype(np_dtype)
        assert len(set(np.signbit(keys[:quarter]))) == 2
        assert len(set(np.signbit(keys[-nans.size :]))) == 2
        return jnp.asarray(keys)

    a, b = run(1), run(2)
    got_keys, got_idx = jax.jit(merge_mosaic)(a, b)
    ref_keys, ref_idx = jax.jit(_merge_xla)(a, b)

    assert jnp.array_equal(got_idx, ref_idx)
    assert jnp.array_equal(got_keys, ref_keys, equal_nan=True)
