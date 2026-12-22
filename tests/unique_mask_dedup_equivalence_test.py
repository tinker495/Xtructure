"""GPU singleton-group deduplication and representative selection."""

import jax
import jax.numpy as jnp
import pytest

from xtructure.hashtable.hash_utils import _compute_unique_mask_from_uint32eds


@pytest.mark.skipif(jax.default_backend() != "gpu", reason="GPU-only shape gate")
def test_gpu_large_singleton_groups_skip_group_materialization():
    batch_len = 4096
    rows = jnp.arange(batch_len * 8, dtype=jnp.uint32).reshape(batch_len, 8)
    filled = jnp.ones((batch_len,), dtype=jnp.bool_)
    row_hash = jnp.arange(batch_len, dtype=jnp.uint32)

    got_mask, got_rep = _compute_unique_mask_from_uint32eds(rows, filled, row_hash=row_hash)

    assert bool(jnp.all(got_mask))
    assert bool(jnp.all(got_rep == jnp.arange(batch_len, dtype=jnp.int32)))
