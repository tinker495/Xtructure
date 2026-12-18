"""Shared PyTree payload normalization and pairing helpers for xtructure_numpy."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from xtructure.core.protocol import Xtructurable
from xtructure.core.structuredtype import StructuredType

_LEAF_TREEDEF = jax.tree_util.tree_structure(0)


def is_payload_leaf(node: Any) -> bool:
    """Treat ``None`` and ``Xtructurable`` instances as atomic PyTree leaves."""
    return node is None or isinstance(node, Xtructurable)


def _is_scalar_item(node: Any, *, allow_0d_arrays: bool = True) -> bool:
    if isinstance(node, (bool, int, float, complex, np.generic)):
        return True
    if allow_0d_arrays and isinstance(node, (jax.Array, np.ndarray)):
        return node.ndim == 0
    return False


def rectangular_scalar_shape(node: Any, *, allow_0d_arrays: bool = True) -> tuple[int, ...] | None:
    """Return the shape if ``node`` is a non-empty rectangular nested sequence of scalars."""
    if not isinstance(node, (list, tuple)) or not node:
        return None
    first = node[0]
    if _is_scalar_item(first, allow_0d_arrays=allow_0d_arrays):
        if all(_is_scalar_item(item, allow_0d_arrays=allow_0d_arrays) for item in node[1:]):
            return (len(node),)
        return None
    sub_shape = rectangular_scalar_shape(first, allow_0d_arrays=allow_0d_arrays)
    if sub_shape is None:
        return None
    for item in node[1:]:
        if rectangular_scalar_shape(item, allow_0d_arrays=allow_0d_arrays) != sub_shape:
            return None
    return (len(node), *sub_shape)


def has_uniform_leaf_dtype(node: Any) -> bool:
    """Return ``True`` if all array/numpy leaves of ``node`` share a single dtype."""
    dtypes = {
        leaf.dtype
        for leaf in jax.tree_util.tree_leaves(node)
        if isinstance(leaf, (jax.Array, np.ndarray, np.generic))
    }
    return len(dtypes) <= 1


def flatten_payload(
    data: Any,
    *,
    allow_0d_arrays: bool = True,
) -> tuple[list[Any], jax.tree_util.PyTreeDef]:
    """Flatten ``data`` while preserving ``Xtructurable``, ``None``, and rectangular scalar sequences."""
    if isinstance(data, Xtructurable):
        return jax.tree_util.tree_flatten(data, is_leaf=is_payload_leaf)
    if isinstance(data, (jax.Array, np.ndarray)):
        return jax.tree_util.tree_flatten(jnp.asarray(data))
    if rectangular_scalar_shape(data, allow_0d_arrays=allow_0d_arrays) is not None:
        return jax.tree_util.tree_flatten(jnp.asarray(data))
    return jax.tree_util.tree_flatten(data, is_leaf=is_payload_leaf)


def require_non_empty_payload(
    data: Any,
    op_name: str,
    *,
    allow_0d_arrays: bool = True,
) -> tuple[list[Any], jax.tree_util.PyTreeDef]:
    """Flatten ``data`` and reject empty or all-``None`` payloads."""
    leaves, treedef = flatten_payload(data, allow_0d_arrays=allow_0d_arrays)
    if not leaves or all(leaf is None for leaf in leaves):
        raise ValueError(f"`{op_name}` requires a non-empty payload.")
    return leaves, treedef


def normalize_1d_payload(
    data: Any,
    length: int,
    op_name: str,
    *,
    length_label: str = "mask",
) -> tuple[list[Any], jax.tree_util.PyTreeDef]:
    """Validate and coerce every non-``None`` leaf of ``data`` to share 1D batch ``length``."""
    leaves, treedef = require_non_empty_payload(data, op_name)
    normalized: list[Any] = []
    for leaf in leaves:
        if leaf is None:
            normalized.append(None)
        elif isinstance(leaf, Xtructurable):
            if leaf.structured_type != StructuredType.BATCHED:
                raise ValueError(f"`{op_name}` requires a BATCHED xtructure dataclass.")
            if len(leaf.shape) != 1:
                raise ValueError(f"`{op_name}` requires a 1D batch shape, got {leaf.shape}.")
            if leaf.shape[0] != length:
                raise ValueError(
                    f"`{length_label}` length {length} must match batch length {leaf.shape[0]}."
                )
            normalized.append(leaf)
        else:
            leaf_arr = jnp.asarray(leaf)
            if leaf_arr.ndim < 1:
                raise ValueError(f"`data` leaf must be at least 1D, got shape {leaf_arr.shape}.")
            if leaf_arr.shape[0] != length:
                raise ValueError(
                    f"`data` leading length {leaf_arr.shape[0]} "
                    f"must match `{length_label}` length {length}."
                )
            normalized.append(leaf_arr)
    return normalized, treedef


def map_payload_leaves(
    leaves: list[Any],
    fn: Callable[[jax.Array], jax.Array],
) -> list[Any]:
    """Apply an array transform ``fn`` to non-``None`` leaves, mapping ``Xtructurable`` fields."""
    out_leaves: list[Any] = []
    for leaf in leaves:
        if leaf is None:
            out_leaves.append(None)
        elif isinstance(leaf, Xtructurable):
            out_leaves.append(leaf._map_data(fn))
        else:
            out_leaves.append(fn(leaf))
    return out_leaves


def normalize_batch_payload(
    data: Any,
    batch_shape: tuple[int, ...],
    op_name: str,
    *,
    ref_name: str = "keys",
) -> tuple[list[Any], jax.tree_util.PyTreeDef]:
    """Validate and coerce every non-``None`` leaf of ``data`` to share ``batch_shape``."""
    leaves, treedef = require_non_empty_payload(data, op_name)
    normalized: list[Any] = []
    for leaf in leaves:
        if leaf is None:
            normalized.append(None)
        elif isinstance(leaf, Xtructurable):
            if leaf.structured_type != StructuredType.BATCHED:
                raise ValueError(f"`{op_name}` requires a BATCHED xtructure dataclass.")
            if leaf.shape != batch_shape:
                raise ValueError(
                    f"`{ref_name}` shape {batch_shape} must match dataclass batch shape {leaf.shape}."
                )
            normalized.append(leaf)
        else:
            leaf_arr = jnp.asarray(leaf)
            if (
                leaf_arr.ndim < len(batch_shape)
                or leaf_arr.shape[: len(batch_shape)] != batch_shape
            ):
                raise ValueError(
                    f"`data` leading shape {leaf_arr.shape[: len(batch_shape)]} "
                    f"must match `{ref_name}` shape {batch_shape}."
                )
            normalized.append(leaf_arr)
    return normalized, treedef


def resolve_paired_or_scalar_arg(
    arg: Any,
    target_treedef: jax.tree_util.PyTreeDef,
    num_leaves: int,
    *,
    arg_name: str,
    target_name: str,
    op_name: str,
) -> tuple[list[Any], bool]:
    """Resolve ``arg`` as either a PyTree matching ``target_treedef`` or a shared leaf value.

    Returns ``(leaves, is_broadcast)`` where ``is_broadcast=True`` marks a single
    non-``Xtructurable``, non-``None`` value replicated across every leaf position.
    """
    raw_leaves, raw_treedef = jax.tree_util.tree_flatten(arg, is_leaf=is_payload_leaf)
    if raw_treedef == target_treedef:
        return raw_leaves, False
    flat_leaves, flat_treedef = flatten_payload(arg)
    if (
        flat_treedef == _LEAF_TREEDEF
        and not isinstance(flat_leaves[0], Xtructurable)
        and flat_leaves[0] is not None
    ):
        if target_treedef == _LEAF_TREEDEF:
            return flat_leaves, False
        return [flat_leaves[0]] * num_leaves, True
    raise TypeError(
        f"`{arg_name}` tree structure {raw_treedef} must match `{target_name}` "
        f"structure {target_treedef} for {op_name}."
    )
