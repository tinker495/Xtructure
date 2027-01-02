"""Hash helpers for bucketed double hashing."""

from __future__ import annotations

import os
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from ..core import target_platform
from ..core.dtype_facts import SIZE_DTYPE
from ..core.hash import (
    batched_tree_to_uint32_rows,
    hash_fast_uint32ed,
    hash_fast_uint32ed_batched,
    hash_fast_uint32ed_batched_dual,
    tree_to_uint32,
)
from .constants import (
    DOUBLE_HASH_SECONDARY_DELTA,
    FINGERPRINT_MIX_CONSTANT_A,
    FINGERPRINT_MIX_CONSTANT_B,
)
from .types import HashTableProbe


def _normalize_batch_mask(
    filled: jax.typing.ArrayLike | bool | None,
    batch_shape: tuple[int, ...],
) -> tuple[bool, jax.Array | None]:
    """Validate and normalize a public batch ``filled`` mask once at the HashTable boundary.

    Returns ``(disabled, mask)`` where:
    - ``disabled=True, mask=None`` for a static Python/NumPy ``False``;
    - ``disabled=False, mask=None`` for ``None`` or a static ``True`` (all rows active);
    - ``disabled=False, mask=arr`` for a validated scalar ``()`` or 1D ``batch_shape`` bool array.
    """
    if filled is None:
        return False, None
    if isinstance(filled, (bool, np.bool_)):
        return (not bool(filled)), None
    mask = jnp.asarray(filled, dtype=jnp.bool_)
    if mask.shape not in ((), batch_shape):
        raise ValueError(f"filled shape {mask.shape} does not match batch shape {batch_shape}")
    return False, mask


def _mix_fingerprint(primary: jax.Array, secondary: jax.Array, length: jax.Array) -> jax.Array:
    mix = jnp.asarray(primary, dtype=jnp.uint32)
    secondary = jnp.asarray(secondary, dtype=jnp.uint32)
    length = jnp.asarray(length, dtype=jnp.uint32)

    mix ^= jnp.uint32(0x9E3779B9)
    mix = jnp.uint32(
        mix + secondary * FINGERPRINT_MIX_CONSTANT_A + length * FINGERPRINT_MIX_CONSTANT_B
    )
    mix ^= mix >> jnp.uint32(16)
    mix *= jnp.uint32(0x7FEB352D)
    mix ^= mix >> jnp.uint32(15)
    return mix


def _unique_mask_from_group_ids(
    inverse: jax.Array,
    filled: jax.Array,
) -> tuple[jax.Array, jax.Array]:
    """Representative selection shared by the exact and fast dedup paths.

    ``inverse`` assigns one group id per batch row; rows in the same group are
    duplicates. The representative is the lowest active batch index in the group.
    """
    batch_len = filled.shape[0]
    indices = jnp.arange(batch_len, dtype=jnp.int32)

    representative_per_group = (
        jnp.full((batch_len,), batch_len, dtype=jnp.int32)
        .at[inverse]
        .min(jnp.where(filled, indices, batch_len))
    )
    representative_per_group = jnp.where(
        representative_per_group == batch_len, 0, representative_per_group
    )

    representative_indices = representative_per_group[inverse]
    representative_indices = jnp.where(filled, representative_indices, 0)

    unique_mask = jnp.logical_and(filled, indices == representative_indices)
    return unique_mask, representative_indices


def _unique_groups_exact(uint32eds: jax.Array, filled: jax.Array) -> jax.Array:
    """Exact row grouping via full-row unique (multi-column lexsort)."""
    batch_len = filled.shape[0]
    if uint32eds.shape[1] == 0:
        return jnp.zeros((batch_len,), dtype=jnp.int32)
    sentinel_row = jnp.full_like(uint32eds, jnp.uint32(0xFFFFFFFF))
    safe_uint32eds = jnp.where(filled[:, None], uint32eds, sentinel_row)
    fill_row = jnp.full((uint32eds.shape[1],), jnp.uint32(0xFFFFFFFF))
    _, inverse = jnp.unique(
        safe_uint32eds,
        axis=0,
        size=batch_len,
        fill_value=fill_row,
        return_inverse=True,
    )
    # jnp.unique returns int64 under JAX x64 mode; keep group IDs int32 to match fast-path cond.
    return inverse.astype(jnp.int32)


# Seed for the intra-batch dedup row hash. Independent of the table seed —
# dedup grouping is per-batch and never persisted.
_UNIQUE_HASH_SEED = jnp.uint32(0xA5A5_A5A5)


def _compute_unique_mask_from_uint32eds(
    uint32eds: jax.Array,
    filled: jax.Array,
    row_hash: jax.Array | None = None,
) -> tuple[jax.Array, jax.Array]:
    """Elect one representative per distinct active row for a non-empty 1D batch."""
    if filled.dtype != jnp.bool_:
        filled = jnp.asarray(filled, dtype=jnp.bool_)
    batch_len = filled.shape[0]

    if uint32eds.ndim == 1:
        uint32eds = uint32eds[:, None]

    word_count = uint32eds.shape[1]
    if (
        word_count > 0
        and 256 <= batch_len <= 524_288
        and os.environ.get("XTRUCTURE_UNIQUE_MODE", "mosaic") == "mosaic"
    ):
        from ..core.mosaic_utils import supports_mosaic_cuda
        from ..core.xtructure_numpy.dataclass_ops.mosaic_unique import mosaic_unique_mask_with_reps

        if supports_mosaic_cuda():

            def _cuda_dedup(u32, f_m, rh):
                return mosaic_unique_mask_with_reps((u32,), batch_len, None, f_m, row_hash=rh)

            def _xla_dedup(u32, f_m, rh):
                return _compute_unique_mask_from_uint32eds_xla(u32, f_m, rh)

            return jax.lax.platform_dependent(
                uint32eds, filled, row_hash, cuda=_cuda_dedup, default=_xla_dedup
            )

    return _compute_unique_mask_from_uint32eds_xla(uint32eds, filled, row_hash)


def _compute_unique_mask_from_uint32eds_xla(
    uint32eds: jax.Array,
    filled: jax.Array,
    row_hash: jax.Array | None = None,
) -> tuple[jax.Array, jax.Array]:
    batch_len = filled.shape[0]
    word_count = uint32eds.shape[1]
    if 1 <= word_count <= 2:
        keys = tuple(uint32eds[:, i] for i in range(word_count))
        indices = jnp.arange(batch_len, dtype=jnp.int32)
        *sorted_keys, perm = jax.lax.sort((*keys, indices), num_keys=word_count)
        changed = sorted_keys[0][1:] != sorted_keys[0][:-1]
        if word_count == 2:
            changed |= sorted_keys[1][1:] != sorted_keys[1][:-1]
        group_starts = jnp.concatenate([jnp.array([True]), changed])
        sorted_groups = jnp.cumsum(group_starts.astype(jnp.int32)) - 1
        inverse = jnp.empty_like(indices).at[perm].set(sorted_groups)
        return _unique_mask_from_group_ids(inverse, filled)

    # Fast path: group by one 32-bit row hash (u32 keys sort ~L× cheaper than
    # the full-row lexsort), then verify each row equals its group's first
    # member. Row-equal rows always hash equal, so groups can only be too
    # coarse — and any coarseness is caught by the verification and routed to
    # the exact full-row unique. Dedup stays EXACT for adversarial inputs.
    if row_hash is None:
        row_hash = hash_fast_uint32ed_batched(uint32eds, _UNIQUE_HASH_SEED)
    row_hash = jnp.asarray(row_hash, dtype=jnp.uint32)
    indices = jnp.arange(batch_len, dtype=jnp.int32)
    masked_hash = jnp.where(filled, row_hash, jnp.uint32(0xFFFFFFFF))
    sorted_hash, sorted_idx = jax.lax.sort_key_val(masked_hash, indices, is_stable=True)
    sorted_filled = filled[sorted_idx]
    new_group = jnp.concatenate([jnp.array([True]), sorted_hash[1:] != sorted_hash[:-1]])
    has_multi_filled_group = jnp.any(~new_group[1:] & (sorted_filled[1:] | sorted_filled[:-1]))

    def group_ids() -> jax.Array:
        # If padding shares UINT32_MAX with a live hash, at least two positions
        # share a sort key, so all live dense ids are strictly below batch_len-1.
        dense = jnp.cumsum(new_group.astype(jnp.int32)) - 1
        gids = jnp.where(sorted_filled, dense, batch_len - 1)
        return jnp.zeros((batch_len,), dtype=jnp.int32).at[sorted_idx].set(gids)

    def verified_group_ids(inverse_fast: jax.Array) -> jax.Array:
        first_member = (
            jnp.full((batch_len,), batch_len, dtype=jnp.int32).at[inverse_fast].min(indices)
        )
        rep_rows = uint32eds[first_member[inverse_fast]]
        row_matches_rep = jnp.all(uint32eds == rep_rows, axis=1)
        hash_collision = jnp.any(jnp.logical_and(filled, jnp.logical_not(row_matches_rep)))
        return jax.lax.cond(
            hash_collision,
            lambda: _unique_groups_exact(uint32eds, filled),
            lambda: inverse_fast,
        )

    # Smaller shapes lost the saved scans to branch overhead on the GPU gate.
    use_singleton_shortcut = (
        batch_len >= 8192 or (batch_len >= 4096 and word_count >= 8)
    ) and target_platform() == "gpu"
    if use_singleton_shortcut:

        def _grouped_result() -> tuple[jax.Array, jax.Array]:
            return _unique_mask_from_group_ids(verified_group_ids(group_ids()), filled)

        return jax.lax.cond(
            has_multi_filled_group,
            _grouped_result,
            lambda: (filled, jnp.where(filled, indices, 0)),
        )

    inverse = jax.lax.cond(has_multi_filled_group, verified_group_ids, lambda ids: ids, group_ids())
    return _unique_mask_from_group_ids(inverse, filled)


def _modulus_reduce(value: jax.typing.ArrayLike, modulus: int) -> jax.Array:
    """Reduce ``value`` modulo ``modulus`` using a bitmask fast path for powers of two."""
    modulus_u32 = jnp.asarray(modulus, dtype=SIZE_DTYPE)
    modulus_u32 = jnp.maximum(modulus_u32, SIZE_DTYPE(1))
    mask = modulus_u32 - SIZE_DTYPE(1)
    is_pow2 = jnp.logical_and(modulus_u32 > 0, (modulus_u32 & mask) == 0)
    value_u32 = jnp.asarray(value, dtype=SIZE_DTYPE)
    return jax.lax.select(is_pow2, value_u32 & mask, value_u32 % modulus_u32)


def _normalize_probe_step(step: jax.Array, modulus: int) -> jax.Array:
    step = _modulus_reduce(step, modulus)
    step = jnp.bitwise_or(step, SIZE_DTYPE(1))
    return step


def get_new_idx_byterized(
    input: Any,
    modulus: int,
    seed: int,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Hash one key, padding each array leaf to whole uint32 lanes."""
    uint32ed = tree_to_uint32(input)
    hash_value = hash_fast_uint32ed(uint32ed, seed)
    seed_u32 = jnp.asarray(seed, dtype=jnp.uint32)
    secondary_seed = jnp.bitwise_xor(seed_u32, DOUBLE_HASH_SECONDARY_DELTA)
    secondary_hash = hash_fast_uint32ed(uint32ed, secondary_seed)
    idx = _modulus_reduce(hash_value, modulus)
    step = _normalize_probe_step(secondary_hash, modulus)
    length = jnp.uint32(uint32ed.size)
    fingerprint = _mix_fingerprint(hash_value, secondary_hash, length)
    return idx, step, uint32ed, fingerprint


def get_new_idx_byterized_batched(
    inputs: Any,
    modulus: int,
    seed: int,
) -> HashTableProbe:
    """Encode a validated 1D batch once for both parallel lookup and insertion."""
    uint32ed = batched_tree_to_uint32_rows(inputs)
    seed_u32 = jnp.asarray(seed, dtype=jnp.uint32)
    secondary_seed = jnp.bitwise_xor(seed_u32, DOUBLE_HASH_SECONDARY_DELTA)
    if os.environ.get("XTRUCTURE_HT_FUSED_HASH", "1") != "0":
        hash_value, secondary_hash = hash_fast_uint32ed_batched_dual(
            uint32ed, seed_u32, secondary_seed
        )
    else:
        hash_value = hash_fast_uint32ed_batched(uint32ed, seed)
        secondary_hash = hash_fast_uint32ed_batched(uint32ed, secondary_seed)  # (n,)
    idx = _modulus_reduce(hash_value, modulus)  # (n,)
    step = _normalize_probe_step(secondary_hash, modulus)  # (n,)
    length = jnp.uint32(uint32ed.shape[1])  # scalar (per-row lane count)
    fingerprint = _mix_fingerprint(hash_value, secondary_hash, length)  # (n,)
    return HashTableProbe(index=idx, step=step, uint32ed=uint32ed, fingerprint=fingerprint)


def _check_probe_matches_inputs(probe: HashTableProbe, batch_shape: tuple[int, ...]) -> None:
    """Reject misaligned probe arrays before tracing a lookup or insertion."""
    checks = (
        ("index", probe.index, batch_shape, SIZE_DTYPE),
        ("step", probe.step, batch_shape, SIZE_DTYPE),
        ("fingerprint", probe.fingerprint, batch_shape, jnp.uint32),
    )
    for name, arr, shape, dtype in checks:
        if arr.shape != shape:
            raise ValueError(
                f"HashTableProbe.{name} shape {arr.shape} does not match batch {shape}"
            )
        if arr.dtype != dtype:
            raise ValueError(
                f"HashTableProbe.{name} dtype {arr.dtype} does not match expected {dtype}"
            )
    if probe.uint32ed.ndim != 2 or probe.uint32ed.shape[:1] != batch_shape:
        raise ValueError(
            f"HashTableProbe.uint32ed shape {probe.uint32ed.shape} is not "
            f"{batch_shape + ('lanes',)} for the batch"
        )
    if probe.uint32ed.dtype != jnp.uint32:
        raise ValueError(
            f"HashTableProbe.uint32ed dtype {probe.uint32ed.dtype} does not match expected uint32"
        )
