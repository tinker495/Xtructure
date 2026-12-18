"""Shared PyTree payload normalization and pairing helpers for xtructure_numpy."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from functools import reduce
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


@dataclass(frozen=True)
class ArraySpec:
    """Hashable specification for an array leaf stored with per-item ``shape`` and ``dtype``."""

    shape: tuple[int, ...]
    dtype: jnp.dtype


ItemSpecLeaf = type[Xtructurable] | ArraySpec


def _is_item_spec_leaf(node: Any) -> bool:
    """Treat ``None``, types, ``ShapeDtypeStruct``, and ``ArraySpec`` as ItemSpec leaves."""
    return node is None or isinstance(node, (type, jax.ShapeDtypeStruct, ArraySpec))


def _is_xtructurable_subclass(node: Any) -> bool:
    return isinstance(node, type) and issubclass(node, Xtructurable) and node is not Xtructurable


@dataclass(frozen=True)
class ItemSpec:
    """Hashable normalized container specification supporting Xtructurable and arrays."""

    leaves: tuple[ItemSpecLeaf, ...]
    treedef: jax.tree_util.PyTreeDef

    def allocate(self, batch_shape: tuple[int, ...]) -> Any:
        """Allocate default/zero storage with leading ``batch_shape``."""
        allocated: list[Any] = []
        for leaf in self.leaves:
            if isinstance(leaf, ArraySpec):
                allocated.append(jnp.zeros(batch_shape + leaf.shape, dtype=leaf.dtype))
            else:
                allocated.append(leaf.default(batch_shape))
        return jax.tree_util.tree_unflatten(self.treedef, allocated)


def _has_empty_container(node: Any) -> bool:
    """Return ``True`` if ``node`` contains an empty built-in container."""
    if _is_item_spec_leaf(node):
        return False
    if isinstance(node, dict):
        return len(node) == 0 or any(_has_empty_container(v) for v in node.values())
    if isinstance(node, (list, tuple, set)):
        return len(node) == 0 or any(_has_empty_container(v) for v in node)
    children, treedef = jax.tree_util.tree_flatten(node, is_leaf=_is_item_spec_leaf)
    if treedef == _LEAF_TREEDEF:
        return False
    return not children or any(_has_empty_container(child) for child in children)


def parse_item_spec(spec: Any, *, op_name: str = "spec") -> ItemSpec:
    """Normalize a ``type[Xtructurable]``, ``jax.ShapeDtypeStruct``, or nested PyTree into ``ItemSpec``."""
    if isinstance(spec, ItemSpec):
        return spec
    if _has_empty_container(spec):
        raise ValueError(f"`{op_name}` requires a non-empty item specification.")
    raw_leaves, treedef = jax.tree_util.tree_flatten(spec, is_leaf=_is_item_spec_leaf)
    if not raw_leaves:
        raise ValueError(f"`{op_name}` requires a non-empty item specification.")

    parsed_leaves: list[ItemSpecLeaf] = []
    for leaf in raw_leaves:
        if isinstance(leaf, (ArraySpec, jax.ShapeDtypeStruct)):
            shape = tuple(int(dim) for dim in leaf.shape)
            if any(dim < 0 for dim in shape):
                raise ValueError(f"`{op_name}` array shape must be non-negative, got {shape}.")
            parsed_leaves.append(
                leaf
                if isinstance(leaf, ArraySpec)
                else ArraySpec(shape=shape, dtype=jnp.dtype(leaf.dtype))
            )
        elif _is_xtructurable_subclass(leaf):
            parsed_leaves.append(leaf)
        else:
            raise TypeError(
                f"`{op_name}` leaves must be Xtructurable subclasses or jax.ShapeDtypeStruct, "
                f"got {leaf!r}."
            )
    return ItemSpec(leaves=tuple(parsed_leaves), treedef=treedef)


def infer_batch_shape_from_spec(
    data: Any,
    spec: ItemSpec,
    *,
    op_name: str,
) -> tuple[int, ...]:
    """Validate ``data`` against ``spec`` and return its shared batch shape."""
    leaves, treedef = jax.tree_util.tree_flatten(data, is_leaf=is_payload_leaf)
    if treedef != spec.treedef:
        raise TypeError(
            f"`{op_name}` input structure {treedef} must match key_spec structure {spec.treedef}."
        )

    batch_shape: tuple[int, ...] | None = None
    for leaf, spec_leaf in zip(leaves, spec.leaves):
        if leaf is None:
            raise TypeError(f"`{op_name}` does not support `None` payload leaves.")
        if isinstance(spec_leaf, ArraySpec):
            arr = jnp.asarray(leaf)
            if arr.dtype != spec_leaf.dtype:
                raise TypeError(
                    f"`{op_name}` array leaf dtype {arr.dtype} must match spec dtype {spec_leaf.dtype}."
                )
            item_ndim = len(spec_leaf.shape)
            if arr.ndim < item_ndim or (
                item_ndim > 0 and arr.shape[-item_ndim:] != spec_leaf.shape
            ):
                raise ValueError(
                    f"`{op_name}` array leaf shape {arr.shape} must end with item shape "
                    f"{spec_leaf.shape}."
                )
            leaf_batch = arr.shape if item_ndim == 0 else arr.shape[:-item_ndim]
        else:
            if not isinstance(leaf, spec_leaf):
                raise TypeError(
                    f"`{op_name}` leaf {type(leaf).__name__} must match spec class "
                    f"{spec_leaf.__name__}."
                )
            leaf_batch = () if leaf.structured_type == StructuredType.SINGLE else leaf.shape

        if batch_shape is None:
            batch_shape = leaf_batch
        elif leaf_batch != batch_shape:
            raise ValueError(
                f"`{op_name}` input batch shape mismatch across leaves: "
                f"{batch_shape} vs {leaf_batch}."
            )
    assert batch_shape is not None
    return batch_shape


def tree_equal_single(a: Any, b: Any, *, op_name: str = "equality") -> jax.Array:
    """Compare two single items leaf-wise under ``is_payload_leaf`` and reduce with AND."""
    leaves_a, treedef_a = jax.tree_util.tree_flatten(a, is_leaf=is_payload_leaf)
    leaves_b, treedef_b = jax.tree_util.tree_flatten(b, is_leaf=is_payload_leaf)
    if treedef_a != treedef_b:
        raise TypeError(f"`{op_name}` structures must match: {treedef_a} vs {treedef_b}.")
    if not leaves_a:
        raise ValueError(f"`{op_name}` requires non-empty PyTrees.")

    eq_leaves: list[jax.Array] = []
    for leaf_a, leaf_b in zip(leaves_a, leaves_b):
        if leaf_a is None or leaf_b is None:
            raise TypeError(f"`{op_name}` does not support `None` payload leaves.")
        if isinstance(leaf_a, Xtructurable):
            eq_leaves.append(jnp.asarray(leaf_a == leaf_b, dtype=jnp.bool_))
        else:
            eq_leaves.append(jnp.all(jnp.asarray(leaf_a) == jnp.asarray(leaf_b)))
    return reduce(jnp.logical_and, eq_leaves)


def tree_index(tree: Any, index: Any) -> Any:
    """Index every PyTree array leaf at ``index``."""
    return jax.tree_util.tree_map(lambda x: x[index], tree)


def tree_slice(tree: Any, start: int, stop: int) -> Any:
    """Slice axis 0 of every PyTree array leaf over ``[start:stop]``."""
    return jax.tree_util.tree_map(lambda x: x[start:stop], tree)


def tree_concatenate(a: Any, b: Any, axis: int = 0) -> Any:
    """Concatenate matching PyTree leaves along ``axis``."""
    return jax.tree_util.tree_map(lambda x, y: jnp.concatenate((x, y), axis=axis), a, b)


def tree_stack(trees: tuple[Any, ...], axis: int = 0) -> Any:
    """Stack matching PyTrees along ``axis``."""
    return jax.tree_util.tree_map(lambda *xs: jnp.stack(xs, axis=axis), *trees)


def tree_where(cond: jax.Array, a: Any, b: Any) -> Any:
    """Select per-leaf elements from ``a`` or ``b`` using ``cond``."""
    return jax.tree_util.tree_map(lambda x, y: jnp.where(cond, x, y), a, b)


def tree_cast_like(val: Any, ref: Any) -> Any:
    """Coerce ``val`` leaves to match the structure and dtypes of ``ref``."""
    return jax.tree_util.tree_map(lambda v, s: jnp.asarray(v, dtype=s.dtype), val, ref)


def allocate_like_payload(
    payload: Any,
    target_batch_shape: tuple[int, ...],
    *,
    current_batch_ndim: int = 1,
    op_name: str = "payload",
) -> Any:
    """Allocate default/zero storage matching ``payload`` leaves with ``target_batch_shape``."""
    leaves, treedef = require_non_empty_payload(payload, op_name)
    out_leaves: list[Any] = []
    for leaf in leaves:
        if leaf is None:
            raise TypeError(f"`{op_name}` does not support `None` leaves.")
        if isinstance(leaf, Xtructurable):
            out_leaves.append(type(leaf).default(target_batch_shape))
        else:
            arr = jnp.asarray(leaf)
            if arr.ndim < current_batch_ndim:
                raise ValueError(
                    f"`{op_name}` leaf ndim {arr.ndim} is smaller than batch ndim {current_batch_ndim}."
                )
            item_shape = arr.shape[current_batch_ndim:]
            out_leaves.append(jnp.zeros(target_batch_shape + item_shape, dtype=arr.dtype))
    return jax.tree_util.tree_unflatten(treedef, out_leaves)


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
