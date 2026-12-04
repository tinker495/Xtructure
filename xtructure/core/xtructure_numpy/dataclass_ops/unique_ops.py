"""Optimized unique_mask implementation using wide hashing and Lexsort."""

from __future__ import annotations

from typing import Any, Callable, Union

import jax
import jax.numpy as jnp

from ...protocol import Xtructurable


def _hash_to_wide(keys: jnp.ndarray) -> list[jnp.ndarray]:
    """Hash (N, K) uint32 keys into a fixed-width wide hash."""
    n, k = keys.shape

    if k == 0:
        return [jnp.zeros((n,), dtype=jnp.uint32)]

    # Check if x64 is enabled
    use_x64 = jax.config.read("jax_enable_x64")

    # If k is small, no need to hash
    max_direct_cols = 2 if use_x64 else 4
    if k <= max_direct_cols:
        return [keys[:, i] for i in range(k)]

    if use_x64:
        # 128-bit via two uint64
        h1 = keys[:, 0].astype(jnp.uint64)
        h2 = keys[:, 0].astype(jnp.uint64)
        for i in range(1, k):
            h1 = h1 * jnp.uint64(0x9E3779B1) + keys[:, i].astype(jnp.uint64)
            h2 = h2 * jnp.uint64(0x85EBCA6B) + keys[:, i].astype(jnp.uint64)
        return [h1, h2]
    else:
        # 128-bit via four uint32
        h1 = keys[:, 0].astype(jnp.uint32)
        h2 = keys[:, 0].astype(jnp.uint32)
        h3 = keys[:, 0].astype(jnp.uint32)
        h4 = keys[:, 0].astype(jnp.uint32)
        for i in range(1, k):
            h1 = h1 * jnp.uint32(0x9E3779B1) + keys[:, i].astype(jnp.uint32)
            h2 = h2 * jnp.uint32(0x85EBCA6B) + keys[:, i].astype(jnp.uint32)
            h3 = jnp.bitwise_xor(h3, keys[:, i].astype(jnp.uint32)) * jnp.uint32(0xC2B2AE35)
            h4 = jnp.bitwise_xor(h4, keys[:, i].astype(jnp.uint32)) * jnp.uint32(0x278DDE6E)
        return [h1, h2, h3, h4]


def _compact_unique_indices(
    perm: jnp.ndarray,
    mask_sorted: jnp.ndarray,
    batch_len: int,
) -> jnp.ndarray:
    """Return fixed-size selected indices, padded with ``batch_len``.

    Boolean indexing would create a dynamic-length result and fail under JIT.
    This static compaction keeps JAX shapes fixed while preserving the selected
    index order from the sorted groups.
    """
    sentinel = jnp.asarray(batch_len, dtype=perm.dtype)
    slots = jnp.cumsum(mask_sorted.astype(jnp.int32)) - 1
    slots = jnp.maximum(slots, 0)
    values = jnp.where(mask_sorted, perm, sentinel)
    return jnp.full((batch_len,), sentinel, dtype=perm.dtype).at[slots].min(values)


def _unique_indices_from_mask(final_mask: jnp.ndarray, batch_len: int) -> jnp.ndarray:
    indices = jnp.arange(batch_len, dtype=jnp.int32)
    return _compact_unique_indices(indices, final_mask, batch_len)


def _unique_mask_exact(
    unique_keys: jnp.ndarray,
    key: jnp.ndarray | None,
    filled: jnp.ndarray | None,
    batch_len: int,
    return_index: bool,
    return_inverse: bool,
) -> Union[jnp.ndarray, tuple]:
    """Exact non-uint32 path backed by ``jnp.unique``.

    This preserves full precision for custom key functions that return
    non-uint32 values. Default Value Uint32 Encoding keys stay on the lexsort
    path where profiling shows steadier performance across duplicate
    distributions.
    """
    unique_input = unique_keys
    if filled is not None:
        flat_keys = unique_keys.reshape(batch_len, -1)
        filled_col = filled.reshape(batch_len, 1).astype(flat_keys.dtype)
        unique_input = jnp.concatenate([flat_keys, filled_col], axis=1)

    if key is None and not return_inverse:
        _, unique_indices = jnp.unique(
            unique_input,
            axis=0,
            size=batch_len,
            return_index=True,
        )
        final_mask = jnp.zeros(batch_len, dtype=jnp.bool_).at[unique_indices].set(True)
        if filled is not None:
            final_mask = jnp.logical_and(final_mask, filled)

        if not return_index:
            return final_mask
        return (final_mask, _unique_indices_from_mask(final_mask, batch_len))

    batch_idx = jnp.arange(batch_len, dtype=jnp.int32)

    if key is None:
        _, inv = jnp.unique(
            unique_input,
            axis=0,
            size=batch_len,
            return_inverse=True,
        )
        candidate_indices = (
            jnp.where(filled, batch_idx, batch_len) if filled is not None else batch_idx
        )

        representative_per_group = (
            jnp.full((batch_len,), batch_len, dtype=jnp.int32).at[inv].min(candidate_indices)
        )
        representative_per_group = jnp.where(
            representative_per_group == batch_len, 0, representative_per_group
        )
        representative_for_item = representative_per_group[inv]
        final_mask = batch_idx == representative_for_item
        if filled is not None:
            final_mask = jnp.logical_and(final_mask, filled)

        if not return_index and not return_inverse:
            return final_mask

        returns = (final_mask,)
        if return_index:
            returns += (_unique_indices_from_mask(final_mask, batch_len),)
        if return_inverse:
            returns += (inv,)
        return returns

    # Cost-aware exact path intentionally asks for both index and inverse:
    # asking jnp.unique for both return_index and return_inverse is faster for
    # duplicate-heavy exact workloads than the inverse-only lowering.
    _, _unique_indices, inv = jnp.unique(
        unique_input,
        axis=0,
        size=batch_len,
        return_index=True,
        return_inverse=True,
    )

    if filled is not None:
        inf_fill = jnp.array(jnp.inf, dtype=key.dtype)
        masked_key = jnp.where(filled, key, inf_fill)
    else:
        masked_key = key

    min_costs_per_group = jnp.full((batch_len,), jnp.inf, dtype=key.dtype)
    min_costs_per_group = min_costs_per_group.at[inv].min(masked_key)

    min_cost_for_each_item = min_costs_per_group[inv]
    is_min_cost = masked_key == min_cost_for_each_item

    can_be_considered = jnp.logical_and(is_min_cost, filled) if filled is not None else is_min_cost
    indices_to_consider = jnp.where(can_be_considered, batch_idx, batch_len)

    winning_indices_per_group = jnp.full((batch_len,), batch_len, dtype=jnp.int32)
    winning_indices_per_group = winning_indices_per_group.at[inv].min(indices_to_consider)

    winning_index_for_each_item = winning_indices_per_group[inv]
    final_mask = batch_idx == winning_index_for_each_item

    if filled is None:
        final_mask = jnp.logical_and(final_mask, key < jnp.inf)

    if not return_index and not return_inverse:
        return final_mask

    returns = (final_mask,)
    if return_index:
        returns += (_unique_indices_from_mask(final_mask, batch_len),)
    if return_inverse:
        returns += (inv,)
    return returns


def _unique_mask_from_uint32_rows(
    keys_flat: jnp.ndarray,
    key: jnp.ndarray | None,
    filled: jnp.ndarray | None,
    batch_len: int,
) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Core uint32 lexsort dedup returning ``(final_mask, perm, mask_sorted)``."""
    if batch_len == 0:
        empty_bool = jnp.zeros((0,), dtype=jnp.bool_)
        empty_idx = jnp.zeros((0,), dtype=jnp.int32)
        return empty_bool, empty_idx, empty_bool

    hashes = _hash_to_wide(keys_flat)
    filled_mask = None if filled is None else jnp.asarray(filled, dtype=jnp.bool_)

    if filled_mask is not None:
        for i in range(len(hashes)):
            dtype = hashes[i].dtype
            max_val = jnp.array(jnp.iinfo(dtype).max, dtype=dtype)
            hashes[i] = jnp.where(filled_mask, hashes[i], max_val)

    sort_keys = []

    if key is not None:
        if filled_mask is not None:
            inf_fill = jnp.array(jnp.inf, dtype=key.dtype)
            valid_key = jnp.where(filled_mask, key, inf_fill)
        else:
            valid_key = key
        sort_keys.append(valid_key)

    # Stable lexsort preserves input order for equal hashes and equal optional keys.
    sort_keys.extend(reversed(hashes))

    perm = jnp.lexsort(sort_keys)
    sorted_hashes = [h[perm] for h in hashes]

    diffs = [h[1:] != h[:-1] for h in sorted_hashes]
    is_diff = diffs[0]
    for d in diffs[1:]:
        is_diff = jnp.logical_or(is_diff, d)

    run_start = jnp.concatenate([jnp.array([True]), is_diff])

    if filled_mask is not None:
        # Only the all-ones hash tuple can mix live rows with padding. Elect its
        # first live row even when +inf or NaN priorities place it after padding.
        is_valid_sorted = filled_mask[perm]
        iota = jnp.arange(batch_len, dtype=jnp.int32)
        hash_dtype = sorted_hashes[0].dtype
        sentinel = jnp.array(jnp.iinfo(hash_dtype).max, dtype=hash_dtype)
        sentinel_run = sorted_hashes[0] == sentinel
        for column in sorted_hashes[1:]:
            sentinel_run &= column == sentinel
        first_live_sentinel = jnp.min(jnp.where(sentinel_run & is_valid_sorted, iota, batch_len))
        mask_sorted = jnp.where(sentinel_run, iota == first_live_sentinel, run_start)
    else:
        mask_sorted = run_start

    final_mask = jnp.zeros(batch_len, dtype=jnp.bool_).at[perm].set(mask_sorted)
    return final_mask, perm, mask_sorted


def _unique_mask_uint32_lexsort(
    keys_flat: jnp.ndarray,
    key: jnp.ndarray | None,
    filled: jnp.ndarray | None,
    batch_len: int,
    return_index: bool,
    return_inverse: bool,
) -> Union[jnp.ndarray, tuple]:
    """Uint32 Value Encoding path backed by lexsort.

    This is the common default-key implementation. It keeps narrow and wide
    uint32 encodings on one path, avoiding narrow ``jnp.unique`` lowering
    variance while still hashing wider rows down to a fixed-width sort key.
    """
    final_mask, perm, mask_sorted = _unique_mask_from_uint32_rows(
        keys_flat=keys_flat,
        key=key,
        filled=filled,
        batch_len=batch_len,
    )

    if not return_index and not return_inverse:
        return final_mask

    returns = (final_mask,)

    if return_index:
        unique_indices = _compact_unique_indices(perm, mask_sorted, batch_len)
        returns += (unique_indices,)

    if return_inverse:
        group_id_sorted = jnp.cumsum(mask_sorted) - 1
        inv = jnp.zeros(batch_len, dtype=jnp.int32).at[perm].set(group_id_sorted)
        returns += (inv,)

    return returns


def unique_mask(
    val: Xtructurable,
    key: jnp.ndarray | None = None,
    filled: jnp.ndarray | None = None,
    key_fn: Callable[[Any], jnp.ndarray] | None = None,
    batch_len: int | None = None,
    return_index: bool = False,
    return_inverse: bool = False,
) -> Union[jnp.ndarray, tuple]:
    """Mask or index information for selecting unique states.

    Adaptive implementation using exact ``jnp.unique`` for non-uint32 custom
    keys and wide hashing + lexsort for the default uint32 Value Encoding
    path. The wide path reduces multi-column keys into a fixed-width
    representation (128-bit), minimizing sorting passes and comparison
    overhead while maintaining near-zero collision probability for the default
    uint32 encoding.

    Args:
        val: Xtructurable dataclass to deduplicate.
        key: Optional cost array (e.g. priority). If provided, the item with
             the *lowest* key among duplicates is selected.
        filled: Optional boolean mask indicating valid items. Invalid items
                are treated as non-existent (never selected).
        key_fn: Function to generate hash/comparison keys from `val`.
        batch_len: Explicit batch length (optional).
        return_index: Whether to return indices of unique items.
        return_inverse: Whether to return inverse indices.

    Returns:
        Mask (bool array) or tuple (mask, index, inverse).
    """
    if isinstance(val, Xtructurable):
        val.layout
    if batch_len is None:
        try:
            batch_len = val.shape[0]
        except Exception as e:
            raise ValueError(f"key_fn failed to generate hashable keys: {e}")

    if key is not None and len(key) != batch_len:
        raise ValueError(f"key length {len(key)} must match batch_len {batch_len}")

    if batch_len == 0:
        final_mask = jnp.zeros((0,), dtype=jnp.bool_)
        if not return_index and not return_inverse:
            return final_mask

        returns = (final_mask,)
        if return_index:
            returns += (jnp.zeros((0,), dtype=jnp.int32),)
        if return_inverse:
            returns += (jnp.zeros((0,), dtype=jnp.int32),)
        return returns

    # 1. Generate keys for uniqueness.
    #
    # The default key is each row's ``uint32ed`` representation.  ``.uint32ed``
    # is Instance Layout-aware and returns ``(batch, lanes)`` for BATCHED
    # instances, so the common path consumes one decorator-attached seam
    # owned by the hash adapter.  Custom key functions keep the previous vmap
    # contract.
    try:
        if key_fn is None:
            unique_keys = val.uint32ed
        else:
            unique_keys = jax.vmap(key_fn)(val)
    except Exception as e:
        raise ValueError(f"key_fn failed to generate hashable keys: {e}")

    keys_flat = unique_keys.reshape(batch_len, -1)

    use_exact_path = keys_flat.shape[1] > 0 and keys_flat.dtype != jnp.uint32
    if use_exact_path:
        return _unique_mask_exact(
            unique_keys=unique_keys,
            key=key,
            filled=filled,
            batch_len=batch_len,
            return_index=return_index,
            return_inverse=return_inverse,
        )

    return _unique_mask_uint32_lexsort(
        keys_flat=keys_flat,
        key=key,
        filled=filled,
        batch_len=batch_len,
        return_index=return_index,
        return_inverse=return_inverse,
    )
