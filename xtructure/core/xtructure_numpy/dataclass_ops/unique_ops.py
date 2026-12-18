"""Priority-aware deduplication of batched arrays and PyTrees."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import jax
import jax.numpy as jnp

from ...array_ops import _compact_array_with_dst, _compact_positions
from ...hash import batched_leaf_to_uint32_rows
from ...protocol import Xtructurable


def _hash_to_wide(columns: list[jax.Array], *, exact: bool) -> list[jax.Array]:
    """Use a 64-bit prefilter for verified keys and the full 128 bits otherwise."""
    if jax.config.x64_enabled:
        h1 = h2 = columns[0].astype(jnp.uint64)
        for col in columns[1:]:
            h1 = h1 * jnp.uint64(0x9E3779B1) + col.astype(jnp.uint64)
            if not exact:
                h2 = h2 * jnp.uint64(0x85EBCA6B) + col.astype(jnp.uint64)
        return [h1] if exact else [h1, h2]

    h1 = h2 = h3 = h4 = columns[0]
    for col in columns[1:]:
        h1 = h1 * jnp.uint32(0x9E3779B1) + col
        h2 = h2 * jnp.uint32(0x85EBCA6B) + col
        if not exact:
            h3 = (h3 ^ col) * jnp.uint32(0xC2B2AE35)
            h4 = (h4 ^ col) * jnp.uint32(0x278DDE6E)
    return [h1, h2] if exact else [h1, h2, h3, h4]


def _compact_unique_indices(
    perm: jnp.ndarray,
    mask_sorted: jnp.ndarray,
    batch_len: int,
) -> jnp.ndarray:
    """Keep representatives in group order and pad unused slots with the batch length."""
    dst, _ = _compact_positions(mask_sorted, batch_len)
    return _compact_array_with_dst(perm, dst, batch_len, fill_value=batch_len)


def _unique_indices_from_mask(final_mask: jnp.ndarray, batch_len: int) -> jnp.ndarray:
    indices = jnp.arange(batch_len, dtype=jnp.int32)
    return _compact_unique_indices(indices, final_mask, batch_len)


def _unique_mask_from_custom_keys(
    unique_keys: jnp.ndarray,
    key: jnp.ndarray | None,
    filled: jnp.ndarray | None,
    batch_len: int,
    return_index: bool,
    return_inverse: bool,
) -> jax.Array | tuple:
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


def _run_starts(columns: tuple[jax.Array, ...]) -> jax.Array:
    changed = columns[0][1:] != columns[0][:-1]
    for column in columns[1:]:
        changed |= column[1:] != column[:-1]
    return jnp.concatenate((jnp.array([True]), changed))


def _split_collisions(
    rows: jax.Array, perm: jax.Array, starts: jax.Array
) -> tuple[jax.Array, jax.Array]:
    """Refine equal-hash runs without gathering a matrix of representative rows."""
    width = rows.shape[1]

    def mismatch(order: jax.Array, boundaries: jax.Array) -> jax.Array:
        # One differing adjacent pair is enough to split a run. Scan columns
        # sequentially so temporary storage is independent of the key width.
        def check(i: jax.Array, first: jax.Array) -> jax.Array:
            lane = jnp.take(rows[:, i], order, mode="clip")
            differs = jnp.any(~boundaries[1:] & (lane[1:] != lane[:-1]))
            return jnp.where(differs, jnp.minimum(i, first), first)

        return jax.lax.fori_loop(0, width, check, jnp.int32(width))

    def split(state: tuple[jax.Array, jax.Array, jax.Array]):
        order, boundaries, column = state
        groups = jnp.cumsum(boundaries, dtype=jnp.int32)
        lane = jnp.take(rows[:, column], order, mode="clip")
        # Stability preserves the minimum cost and input order within each new group.
        # A split makes this column constant in every run, bounding the loop by width.
        groups, lane, order = jax.lax.sort((groups, lane, order), num_keys=2, is_stable=True)
        boundaries = _run_starts((groups, lane))
        return order, boundaries, mismatch(order, boundaries)

    perm, starts, _ = jax.lax.while_loop(
        lambda state: state[2] < width, split, (perm, starts, mismatch(perm, starts))
    )
    return perm, starts


def _unique_mask_from_uint32_rows(
    blocks: list[jax.Array],
    n: int,
    key: jax.Array | None,
    filled: jax.Array | None,
    exact: bool,
) -> tuple[jax.Array, jax.Array]:
    """Return the permutation and group starts in stable priority order."""
    columns = [block[:, i] for block in blocks for i in range(block.shape[1])]
    max_direct_cols = 2 if jax.config.x64_enabled else 4
    hashed = len(columns) > max_direct_cols
    if hashed:
        hashes = _hash_to_wide(columns, exact=exact)
    else:
        hashes = columns or [jnp.zeros(n, dtype=jnp.uint32)]

    # A separate inactive suffix avoids reserving a hash or cost as a sentinel.
    sort_keys = [] if filled is None else [~filled]
    sort_keys.extend(hashes)
    if key is not None:
        sort_keys.append(key)
    *sorted_keys, perm = jax.lax.sort(
        (*sort_keys, jnp.arange(n, dtype=jnp.int32)), num_keys=len(sort_keys), is_stable=True
    )
    inactive = sorted_keys.pop(0) if filled is not None else None
    starts = _run_starts(tuple(sorted_keys[: len(hashes)]))
    if exact and hashed and n > 1:
        if inactive is not None:
            starts |= inactive
        # Keep leaf buffers separate. Concatenating them here would keep both
        # the padded leaves and a second full row matrix live at the same time.
        for block in blocks:
            if block.shape[1]:
                perm, starts = _split_collisions(block, perm, starts)
    if inactive is not None:
        starts &= ~inactive
    return perm, starts


def _batch_length(val: Any, batch_len: int | None) -> int:
    """Use the public batch shape of structured leaves, including for empty batches."""
    leaves = jax.tree_util.tree_leaves(val, is_leaf=lambda x: isinstance(x, Xtructurable))
    for leaf in leaves:
        shape = leaf.shape if isinstance(leaf, Xtructurable) else jnp.shape(leaf)
        if not shape:
            raise ValueError("unique_mask requires a leading batch dimension on every leaf")
        if batch_len is None:
            batch_len = shape[0]
        if shape[0] != batch_len:
            raise ValueError(f"leaf shape {shape} must share leading batch dimension {batch_len}")
    if not leaves or batch_len is None:
        raise ValueError("unique_mask requires at least one batched leaf")
    return batch_len


def unique_mask(
    val: Any,
    key: jax.Array | None = None,
    filled: jax.Array | None = None,
    key_fn: Callable[[Any], jax.Array] | None = None,
    batch_len: int | None = None,
    return_index: bool = False,
    return_inverse: bool = False,
    *,
    exact: bool = False,
) -> jax.Array | tuple:
    """Select one minimum-cost active row per group, breaking ties by input order.

    Narrow keys are sorted directly. Wide keys use a 128-bit hash by default
    or a 64-bit prefilter followed by exact refinement. For packed keys,
    indices are padded with the batch length. Inactive rows have inverse
    index -1 and cannot win or participate in collision detection.
    """
    n = _batch_length(val, batch_len)
    if key is not None:
        key = jnp.asarray(key)
        if key.ndim != 1:
            raise ValueError(f"key must be 1D, got shape {key.shape}")
        if len(key) != n:
            raise ValueError(f"key length {len(key)} must match batch_len {n}")
    if filled is not None:
        filled = jnp.asarray(filled, dtype=jnp.bool_)
        if filled.shape != (n,):
            raise ValueError(f"filled must have shape ({n},), got {filled.shape}")

    if n == 0:
        empty = jnp.zeros(0, dtype=jnp.bool_)
        if not return_index and not return_inverse:
            return empty
        return (empty,) + (jnp.zeros(0, dtype=jnp.int32),) * (return_index + return_inverse)

    if key_fn is not None:
        val = jax.vmap(key_fn)(val)
        if not exact and val.dtype != jnp.uint32 and val.size:
            return _unique_mask_from_custom_keys(val, key, filled, n, return_index, return_inverse)

    blocks = [
        batched_leaf_to_uint32_rows(leaf, n, normalize_float_zero=True)
        for leaf in jax.tree_util.tree_leaves(val)
    ]
    perm, starts = _unique_mask_from_uint32_rows(blocks, n, key, filled, exact)
    mask = jnp.zeros(n, dtype=jnp.bool_).at[perm].set(starts, unique_indices=True)
    if not return_index and not return_inverse:
        return mask

    result = (mask,)
    if return_index:
        result += (_compact_unique_indices(perm, starts, n),)
    if return_inverse:
        groups = jnp.cumsum(starts, dtype=jnp.int32) - 1
        inverse = jnp.zeros(n, dtype=jnp.int32).at[perm].set(groups, unique_indices=True)
        if filled is not None:
            inverse = jnp.where(filled, inverse, -1)
        result += (inverse,)
    return result
