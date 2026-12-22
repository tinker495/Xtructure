"""Logical helpers for xtructure dataclasses."""

from __future__ import annotations

from typing import Any, TypeVar

import jax
import jax.numpy as jnp
import numpy as np
from jax.typing import ArrayLike

from xtructure.core.array_ops import (
    _apply_resolved_update,
    _resolve_update_indices,
    _where_no_broadcast,
)
from xtructure.core.pytree_ops import (
    flatten_payload,
    has_uniform_leaf_dtype,
    rectangular_scalar_shape,
    require_non_empty_payload,
    resolve_paired_or_scalar_arg,
)

from ...protocol import Xtructurable

T = TypeVar("T", bound=Xtructurable)
_TreeT = TypeVar("_TreeT")


def where(condition: ArrayLike, x: T, y: T | ArrayLike) -> T:
    """Apply jnp.where across every field of a dataclass."""
    condition_array = jnp.asarray(condition, dtype=jnp.bool_)

    def _align_condition(target_shape: tuple[int, ...]) -> jnp.ndarray:
        if condition_array.shape == target_shape:
            return condition_array
        try:
            return jnp.broadcast_to(condition_array, target_shape)
        except ValueError as err:
            raise ValueError(
                f"`condition` with shape {condition_array.shape} cannot be broadcast to target shape {target_shape}."
            ) from err

    if isinstance(y, Xtructurable):

        def _apply_dataclass_where(x_field, y_field):
            cond = _align_condition(x_field.shape)
            y_array = jnp.asarray(y_field)
            if y_array.shape != x_field.shape:
                try:
                    y_array = jnp.broadcast_to(y_array, x_field.shape)
                except ValueError as err:
                    raise ValueError(
                        f"`y` field with shape {y_array.shape} cannot be"
                        "broadcast to match `x` field shape {x_field.shape}."
                        f"Original `y` shape: {y_array.shape}, `x` shape: {x_field.shape}."
                    ) from err
            target_dtype = jnp.result_type(x_field.dtype, y_array.dtype)
            return _where_no_broadcast(
                cond,
                jnp.asarray(x_field, dtype=target_dtype),
                jnp.asarray(y_array, dtype=target_dtype),
            )

        return x._map_data(_apply_dataclass_where, y)

    scalar_value = jnp.asarray(y)

    def _apply_scalar_where(x_field):
        cond = _align_condition(x_field.shape)
        try:
            y_array = jnp.broadcast_to(scalar_value, x_field.shape)
        except ValueError as err:
            raise ValueError(
                f"`y` value with shape {scalar_value.shape} cannot be"
                "broadcast to match `x` field shape {x_field.shape}."
                f"Original `y` shape: {scalar_value.shape}, `x` shape: {x_field.shape}."
            ) from err
        target_dtype = jnp.result_type(x_field.dtype, y_array.dtype)
        return _where_no_broadcast(
            cond,
            jnp.asarray(x_field, dtype=target_dtype),
            jnp.asarray(y_array, dtype=target_dtype),
        )

    return x._map_data(_apply_scalar_where)


def where_no_broadcast(
    condition: Any,
    x: _TreeT,
    y: _TreeT,
) -> _TreeT:
    """Apply a strict where across dataclasses, arrays, or matching PyTrees without broadcasting."""
    x_rect = rectangular_scalar_shape(x, allow_0d_arrays=True)
    y_rect = rectangular_scalar_shape(y, allow_0d_arrays=True)
    coerce_0d_xy = False
    if (
        x_rect is not None
        and x_rect == y_rect
        and has_uniform_leaf_dtype(x)
        and has_uniform_leaf_dtype(y)
    ):
        if rectangular_scalar_shape(x, allow_0d_arrays=False) is not None:
            coerce_0d_xy = True
        elif isinstance(condition, (jax.Array, np.ndarray)) and condition.shape == x_rect:
            coerce_0d_xy = True
        elif (
            isinstance(x, list)
            and isinstance(y, list)
            and isinstance(condition, list)
            and rectangular_scalar_shape(condition, allow_0d_arrays=True) == x_rect
        ):
            coerce_0d_xy = True

    x_leaves, x_treedef = require_non_empty_payload(
        x, "where_no_broadcast", allow_0d_arrays=coerce_0d_xy
    )
    y_leaves, y_treedef = flatten_payload(y, allow_0d_arrays=coerce_0d_xy)
    if x_treedef != y_treedef:
        raise TypeError("`x` and `y` must share the same tree structure for where_no_broadcast.")

    for xl, yl in zip(x_leaves, y_leaves, strict=True):
        if (xl is None) != (yl is None):
            raise TypeError("`x` and `y` must have matching None leaves for where_no_broadcast.")
        if isinstance(xl, Xtructurable) or isinstance(yl, Xtructurable):
            if type(xl) is not type(yl):
                raise TypeError(
                    "`x` and `y` must be instances of the same dataclass for where_no_broadcast."
                )

    cond_leaves, is_broadcast = resolve_paired_or_scalar_arg(
        condition,
        x_treedef,
        len(x_leaves),
        arg_name="condition",
        target_name="x",
        op_name="where_no_broadcast",
    )

    out_leaves: list[Any] = []
    for cl, xl, yl in zip(cond_leaves, x_leaves, y_leaves, strict=True):
        if xl is None:
            if not is_broadcast and cl is not None:
                raise TypeError(
                    "`condition` leaf must be None when corresponding `x` and `y` leaves are None."
                )
            out_leaves.append(None)
        elif isinstance(xl, Xtructurable):
            if cl is None:
                raise TypeError(
                    "`condition` leaf must not be None when corresponding `x` leaf is an xtructure dataclass."
                )
            if isinstance(cl, Xtructurable):
                if jax.tree_util.tree_structure(cl) != jax.tree_util.tree_structure(xl):
                    raise TypeError(
                        "`condition` must share the same dataclass structure as `x` and `y` "
                        "when provided as a dataclass."
                    )
                out_leaves.append(
                    cl._map_data(
                        lambda cond_field, x_field, y_field: _where_no_broadcast(
                            cond_field, x_field, y_field
                        ),
                        xl,
                        yl,
                    )
                )
            else:
                cond_arr = jnp.asarray(cl, dtype=jnp.bool_)
                out_leaves.append(
                    xl._map_data(
                        lambda x_field, y_field: _where_no_broadcast(cond_arr, x_field, y_field),
                        yl,
                    )
                )
        else:
            if cl is None or isinstance(cl, Xtructurable):
                raise TypeError(
                    "`condition` leaf must be a boolean array compatible with array payload leaf."
                )
            out_leaves.append(
                _where_no_broadcast(
                    jnp.asarray(cl, dtype=jnp.bool_),
                    jnp.asarray(xl),
                    jnp.asarray(yl),
                )
            )
    return jax.tree_util.tree_unflatten(x_treedef, out_leaves)


def update_on_condition(
    dataclass_instance: _TreeT,
    indices: Any,
    condition: ArrayLike,
    values_to_set: Any,
    *,
    unique_indices: bool = False,
) -> _TreeT:
    """Xtructure extension (no direct numpy/jax.numpy counterpart): first-True-wins scatter.

    Unlike raw ``arr.at[indices].set(...)``, this filters writes by ``condition``
    and deterministically elects the first active writer once when ``indices``
    collide across an ``Xtructurable``, array, or multi-payload PyTree.
    """
    if isinstance(indices, tuple) and not indices:
        raise ValueError("`indices` tuple must be non-empty.")
    batch_rank = len(indices) if isinstance(indices, tuple) else 1

    leaves, treedef = require_non_empty_payload(dataclass_instance, "update_on_condition")
    normalized_leaves: list[Any] = []
    batch_shape: tuple[int, ...] | None = None
    for leaf in leaves:
        if leaf is None:
            normalized_leaves.append(None)
            continue
        if isinstance(leaf, Xtructurable):
            leaf.layout  # Trigger lazy InstanceLayout validation on Xtructurable leaf.
            leaf_shape = leaf.shape
            norm_leaf: Any = leaf
        else:
            norm_leaf = jnp.asarray(leaf)
            leaf_shape = norm_leaf.shape
        if len(leaf_shape) < batch_rank:
            raise ValueError(
                f"`dataclass_instance` leaf batch shape {leaf_shape} must have at least "
                f"rank {batch_rank} matching `indices`."
            )
        leaf_batch = leaf_shape[:batch_rank]
        if batch_shape is None:
            batch_shape = leaf_batch
        elif leaf_batch != batch_shape:
            raise ValueError(
                f"All leaves in `dataclass_instance` must share batch shape {batch_shape} "
                f"along leading {batch_rank} axis/axes, got {leaf_batch}."
            )
        normalized_leaves.append(norm_leaf)

    assert batch_shape is not None

    val_leaves, is_broadcast = resolve_paired_or_scalar_arg(
        values_to_set,
        treedef,
        len(normalized_leaves),
        arg_name="values_to_set",
        target_name="dataclass_instance",
        op_name="update_on_condition",
    )
    for leaf, val_leaf in zip(normalized_leaves, val_leaves, strict=True):
        if leaf is None:
            if not is_broadcast and val_leaf is not None:
                raise TypeError(
                    "`values_to_set` leaf must be None when corresponding `dataclass_instance` leaf is None."
                )
        elif isinstance(leaf, Xtructurable):
            if val_leaf is None:
                raise TypeError(
                    "`values_to_set` leaf must not be None when updating an xtructure dataclass."
                )
            if isinstance(val_leaf, Xtructurable):
                if type(val_leaf) is not type(leaf) or (
                    jax.tree_util.tree_structure(val_leaf) != jax.tree_util.tree_structure(leaf)
                ):
                    raise TypeError(
                        "values_to_set must have the same tree structure as dataclass_instance."
                    )
        else:
            if val_leaf is None or isinstance(val_leaf, Xtructurable):
                raise TypeError(
                    "values_to_set must not be an xtructure dataclass or None when updating an array."
                )

    safe_indices = _resolve_update_indices(
        batch_shape,
        indices,
        condition,
        unique_indices=unique_indices,
    )
    if safe_indices is None:
        return jax.tree_util.tree_unflatten(treedef, normalized_leaves)

    out_leaves: list[Any] = []
    for leaf, val_leaf in zip(normalized_leaves, val_leaves, strict=True):
        if leaf is None:
            out_leaves.append(None)
        elif isinstance(leaf, Xtructurable):
            if isinstance(val_leaf, Xtructurable):
                out_leaves.append(
                    leaf._map_data(
                        lambda field, values_field: _apply_resolved_update(
                            field, safe_indices, batch_rank, values_field
                        ),
                        val_leaf,
                    )
                )
            else:
                out_leaves.append(
                    leaf._map_data(
                        lambda field: _apply_resolved_update(
                            field, safe_indices, batch_rank, val_leaf
                        )
                    )
                )
        else:
            out_leaves.append(_apply_resolved_update(leaf, safe_indices, batch_rank, val_leaf))
    return jax.tree_util.tree_unflatten(treedef, out_leaves)
