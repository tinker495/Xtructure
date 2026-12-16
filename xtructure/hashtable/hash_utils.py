"""Hash helpers for bucketed double hashing."""

from __future__ import annotations

import jax
import jax.numpy as jnp

from ..core._backend import target_platform
from ..core.dtype_facts import SIZE_DTYPE
from ..core.hash import hash_fast_uint32ed, hash_fast_uint32ed_batched
from ..core.protocol import Xtructurable
from .constants import (
    DOUBLE_HASH_SECONDARY_DELTA,
    FINGERPRINT_MIX_CONSTANT_A,
    FINGERPRINT_MIX_CONSTANT_B,
)
from .types import HashTableProbe

# Seed for the intra-batch dedup row hash. Independent of the table seed —
# dedup grouping is per-batch and never persisted.
_UNIQUE_HASH_SEED = jnp.uint32(0xA5A5_A5A5)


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
    unique_key: jax.typing.ArrayLike | None,
) -> tuple[jax.Array, jax.Array]:
    """Representative selection shared by the exact and fast dedup paths.

    ``inverse`` assigns one group id per batch row; rows in the same group are
    duplicates. The representative is the lowest batch index in the group
    (among minimum-``unique_key`` holders when a key is given).
    """
    batch_len = filled.shape[0]
    indices = jnp.arange(batch_len, dtype=jnp.int32)

    if unique_key is not None:
        masked_key = jnp.where(filled, unique_key, jnp.inf)
        min_keys = (
            jnp.full((batch_len,), jnp.inf, dtype=masked_key.dtype).at[inverse].min(masked_key)
        )
        candidate_indices = jnp.where(
            jnp.logical_and(filled, masked_key == min_keys[inverse]), indices, batch_len
        )
    else:
        candidate_indices = jnp.where(filled, indices, batch_len)

    representative_per_group = (
        jnp.full((batch_len,), batch_len, dtype=jnp.int32).at[inverse].min(candidate_indices)
    )
    representative_per_group = jnp.where(
        representative_per_group == batch_len, 0, representative_per_group
    )

    representative_indices = representative_per_group[inverse]
    representative_indices = jnp.where(filled, representative_indices, 0)

    unique_mask = jnp.logical_and(filled, indices == representative_indices)
    return unique_mask, representative_indices


def _short_row_fp16_representatives(
    inverse: jax.Array, filled: jax.Array, costs: jax.Array
) -> tuple[jax.Array, jax.Array]:
    batch_len = filled.shape[0]
    indices = jnp.arange(batch_len, dtype=jnp.int32)
    # One unsigned minimum elects both the lowest cost and the earliest row.
    # Ascending IEEE order complements negative bits and flips positive sign bits.
    bits = jax.lax.bitcast_convert_type(jnp.where(costs == 0, jnp.float16(0), costs), jnp.uint16)
    sign = jnp.uint16(0x8000)
    rank = bits ^ jnp.where((bits & sign) != 0, jnp.uint16(0xFFFF), sign)
    candidate = (rank.astype(jnp.uint32) << jnp.uint32(16)) | indices.astype(jnp.uint32)
    # A live NaN poisons the original group's minimum and returns row zero.
    sentinel = jnp.uint32(0xFFFFFFFF)
    candidate = jnp.where(filled, jnp.where(jnp.isnan(costs), jnp.uint32(0), candidate), sentinel)
    winners = jnp.full((batch_len,), sentinel).at[inverse].min(candidate)
    winner = winners[inverse]
    representatives = jnp.where(
        filled & (winner != sentinel), winner & jnp.uint32(0xFFFF), 0
    ).astype(jnp.int32)
    return filled & (indices == representatives), representatives


def _unique_groups_exact(uint32eds: jax.Array, filled: jax.Array) -> jax.Array:
    """Exact row grouping via full-row unique (multi-column lexsort)."""
    batch_len = filled.shape[0]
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
    return inverse


def _compute_unique_mask_from_uint32eds(
    uint32eds: jax.Array,
    filled: jax.Array,
    unique_key: jax.typing.ArrayLike | None,
    row_hash: jax.Array | None = None,
) -> tuple[jax.Array, jax.Array]:
    filled = jnp.asarray(filled, dtype=jnp.bool_)
    batch_len = filled.shape[0]

    if uint32eds.ndim == 1:
        uint32eds = uint32eds[:, None]

    # One or two words already form a compact, collision-free sort key.
    # Padding can retain its own word values because representative election
    # ignores every unfilled row, including rows with the same key as a live row.
    word_count = uint32eds.shape[1]
    if 1 <= word_count <= 2 and batch_len:
        keys = tuple(uint32eds[:, i] for i in range(word_count))
        indices = jnp.arange(batch_len, dtype=jnp.int32)
        *sorted_keys, perm = jax.lax.sort((*keys, indices), num_keys=word_count)
        changed = sorted_keys[0][1:] != sorted_keys[0][:-1]
        if word_count == 2:
            changed |= sorted_keys[1][1:] != sorted_keys[1][:-1]
        group_starts = jnp.concatenate([jnp.array([True]), changed])
        sorted_groups = jnp.cumsum(group_starts.astype(jnp.int32)) - 1
        inverse = jnp.empty_like(indices).at[perm].set(sorted_groups)
        # Wider rows use fingerprint verification with a different live-buffer footprint.
        if unique_key is not None and batch_len <= 65536:
            costs = jnp.asarray(unique_key)
            if costs.dtype == jnp.float16:
                return _short_row_fp16_representatives(inverse, filled, costs)
        return _unique_mask_from_group_ids(inverse, filled, unique_key)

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

    def group_ids():
        # If padding shares UINT32_MAX with a live hash, at least two positions
        # share a sort key, so all live dense ids are strictly below batch_len-1.
        dense = jnp.cumsum(new_group.astype(jnp.int32)) - 1
        gids = jnp.where(sorted_filled, dense, batch_len - 1)
        return jnp.zeros((batch_len,), dtype=jnp.int32).at[sorted_idx].set(gids)

    # Smaller shapes lost the saved scans to branch overhead on the GPU gate.
    use_singleton_shortcut = (
        unique_key is None
        and (batch_len >= 8192 or (batch_len >= 4096 and uint32eds.shape[1] >= 8))
        and target_platform() == "gpu"
    )
    if use_singleton_shortcut:

        def _grouped_result() -> tuple[jax.Array, jax.Array]:
            inverse_fast = group_ids()
            first_member = (
                jnp.full((batch_len,), batch_len, dtype=jnp.int32).at[inverse_fast].min(indices)
            )
            rep_rows = uint32eds[first_member[inverse_fast]]
            row_matches_rep = jnp.all(uint32eds == rep_rows, axis=1)
            hash_collision = jnp.any(jnp.logical_and(filled, jnp.logical_not(row_matches_rep)))
            inverse = jax.lax.cond(
                hash_collision,
                lambda: _unique_groups_exact(uint32eds, filled),
                lambda: inverse_fast,
            )
            return _unique_mask_from_group_ids(inverse, filled, unique_key)

        return jax.lax.cond(
            has_multi_filled_group,
            _grouped_result,
            lambda: (filled, jnp.where(filled, indices, 0)),
        )

    inverse_fast = group_ids()

    def _verified_inverse() -> jax.Array:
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

    inverse = jax.lax.cond(has_multi_filled_group, _verified_inverse, lambda: inverse_fast)
    return _unique_mask_from_group_ids(inverse, filled, unique_key)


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
    input: Xtructurable,
    modulus: int,
    seed: int,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Hash a Xtructurable and return index, step, byte representation, and fingerprint."""
    hash_value, uint32ed = input.hash_with_uint32ed(seed)
    seed_u32 = jnp.asarray(seed, dtype=jnp.uint32)
    secondary_seed = jnp.bitwise_xor(seed_u32, DOUBLE_HASH_SECONDARY_DELTA)
    secondary_hash = hash_fast_uint32ed(uint32ed, secondary_seed)
    idx = _modulus_reduce(hash_value, modulus)
    step = _normalize_probe_step(secondary_hash, modulus)
    length = jnp.uint32(uint32ed.size)
    fingerprint = _mix_fingerprint(hash_value, secondary_hash, length)
    return idx, step, uint32ed, fingerprint


def get_new_idx_byterized_batched(
    inputs: Xtructurable,
    modulus: int,
    seed: int,
) -> HashTableProbe:
    """Batched twin of :func:`get_new_idx_byterized`.

    Consumes the **Instance Layout-aware** ``.hash_with_uint32ed`` BATCHED
    surface (returns ``((n,), (n, lanes))``) and the row-wise hash reducer to
    avoid the per-row ``jax.vmap(get_new_idx_byterized, in_axes=(0, None, None))``
    wrapper that BATCHED parallel insert / lookup paths previously needed.

    Returns a :class:`HashTableProbe` bundling ``(index, step, uint32ed,
    fingerprint)`` so parallel lookup and parallel insert can consume one shared
    hash pass. This is the single canonical producer of that probe.
    """
    hash_value, uint32ed = inputs.hash_with_uint32ed(seed)  # ((n,), (n, lanes))
    seed_u32 = jnp.asarray(seed, dtype=jnp.uint32)
    secondary_seed = jnp.bitwise_xor(seed_u32, DOUBLE_HASH_SECONDARY_DELTA)
    secondary_hash = hash_fast_uint32ed_batched(uint32ed, secondary_seed)  # (n,)
    idx = _modulus_reduce(hash_value, modulus)  # (n,)
    step = _normalize_probe_step(secondary_hash, modulus)  # (n,)
    length = jnp.uint32(uint32ed.shape[1])  # scalar (per-row lane count)
    fingerprint = _mix_fingerprint(hash_value, secondary_hash, length)  # (n,)
    return HashTableProbe(index=idx, step=step, uint32ed=uint32ed, fingerprint=fingerprint)


def _check_probe_matches_inputs(probe: HashTableProbe, inputs: Xtructurable) -> None:
    """Fail fast when a supplied probe does not match the input batch.

    The probe must be exactly what :func:`get_new_idx_byterized_batched` would
    have produced for ``inputs``; a mismatch means the caller threaded intermediates
    from a different batch or table, which would silently corrupt results. Reject
    it at trace time rather than recomputing behind the caller's back.
    """
    batch_shape = inputs.shape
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
