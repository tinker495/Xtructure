"""BGPQ merge backend policy."""

import jax

from ..core._backend import target_platform
from .merge_split import merge_arrays_parallel, merge_sort_split_idx

PARALLEL_MERGE_MIN_ELEMENTS = 1024


def merge_array_backend(ak: jax.Array, bk: jax.Array) -> tuple[jax.Array, jax.Array]:
    """Use Triton only for GPU merges large enough to amortize launch overhead."""
    total_len = ak.shape[0] + bk.shape[0]
    if total_len >= PARALLEL_MERGE_MIN_ELEMENTS and target_platform() == "gpu":
        return merge_arrays_parallel(ak, bk)
    return merge_sort_split_idx(ak, bk)
