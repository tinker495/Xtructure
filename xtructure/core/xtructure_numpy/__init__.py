from __future__ import annotations

import inspect
from typing import Any, Callable, Iterable, Sequence, SupportsIndex, TypeVar, overload

import jax
import jax.numpy as jnp
from jax.typing import ArrayLike, DTypeLike

from xtructure.core.array_ops import (
    _segment_reduce_array,
    _segmented_scan_tree,
    _segmented_sort_array,
    _topk_array,
    _update_array_on_condition,
)
from xtructure.core.protocol import Xtructurable

from .dataclass_ops import batch_ops as _dc_batch
from .dataclass_ops import fill_ops as _dc_fill
from .dataclass_ops import logical_ops as _dc_logical
from .dataclass_ops import order_ops as _dc_order
from .dataclass_ops import segment_ops as _dc_segment
from .dataclass_ops import shape_ops as _dc_shape
from .dataclass_ops import unique_ops as _dc_unique

_XtructureT = TypeVar("_XtructureT", bound=Xtructurable)
_TreeT = TypeVar("_TreeT")


def _check_homogeneous_inputs(func_name: str, arrays_list: list[Any]) -> bool:
    if not arrays_list:
        raise ValueError(f"Cannot {func_name} empty list.")
    is_dataclass = [isinstance(arr, Xtructurable) for arr in arrays_list]
    if any(is_dataclass) and not all(is_dataclass):
        raise TypeError(f"{func_name} inputs must be all xtructure dataclasses or all arrays.")
    return all(is_dataclass)


def _reject_dataclass_kwargs(func_name: str, **kwargs: Any) -> None:
    rejected = {name: value for name, value in kwargs.items() if value is not None}
    if rejected:
        keys = ", ".join(sorted(rejected.keys()))
        raise TypeError(f"{func_name} does not support {keys} for xtructure dataclass inputs.")


def _supports_keyword(func: Any, name: str) -> bool:
    try:
        parameters = inspect.signature(func).parameters.values()
    except (TypeError, ValueError):
        return False
    return any(
        param.name == name or param.kind is inspect.Parameter.VAR_KEYWORD for param in parameters
    )


def _with_out_sharding(
    func_name: str,
    jnp_func: Any,
    kwargs: dict[str, Any],
    out_sharding: Any,
) -> dict[str, Any]:
    if out_sharding is None:
        return kwargs
    if not _supports_keyword(jnp_func, "out_sharding"):
        raise TypeError(
            f"{func_name} out_sharding requires a JAX version whose jnp.{func_name} "
            "supports out_sharding."
        )
    return {**kwargs, "out_sharding": out_sharding}


def _like_kwargs(
    func_name: str,
    jnp_func: Any,
    *,
    dtype: Any | None,
    shape: Any,
    device: Any,
    out_sharding: Any,
) -> dict[str, Any]:
    return _with_out_sharding(
        func_name,
        jnp_func,
        {"dtype": dtype, "shape": shape, "device": device},
        out_sharding,
    )


# ---------------------------------------------------------------------------
# NumPy / jax.numpy mirrors
# ---------------------------------------------------------------------------


def concat(arrays, /, *, axis: int | None = 0):
    arrays_list = list(arrays)
    if _check_homogeneous_inputs("concat", arrays_list):
        if axis is None:
            return arrays_list[0]._map_data(
                lambda *xs: jnp.concatenate(xs, axis=None), *arrays_list[1:]
            )
        return _dc_batch.concat(arrays_list, axis=axis)
    return jnp.concat(arrays_list, axis=axis)


@overload
def concatenate(
    arrays: Iterable[_XtructureT], axis: int | None = 0, dtype: None = None
) -> _XtructureT: ...


@overload
def concatenate(
    arrays: Iterable[ArrayLike], axis: int | None = 0, dtype: DTypeLike | None = None
) -> jax.Array: ...


def concatenate(arrays, axis: int | None = 0, dtype: Any | None = None) -> Xtructurable | jax.Array:
    arrays_list = list(arrays)
    if _check_homogeneous_inputs("concatenate", arrays_list):
        if dtype is not None:
            raise TypeError("concatenate does not support dtype for xtructure dataclass inputs.")
        if axis is None:
            return arrays_list[0]._map_data(
                lambda *xs: jnp.concatenate(xs, axis=None), *arrays_list[1:]
            )
        return _dc_batch.concat(arrays_list, axis=axis)
    return jnp.concatenate(arrays_list, axis=axis, dtype=dtype)


@overload
def pad(
    array: _XtructureT,
    pad_width: Any,
    mode: str | Any = "constant",
    **kwargs: Any,
) -> _XtructureT: ...


@overload
def pad(
    array: ArrayLike,
    pad_width: Any,
    mode: str | Any = "constant",
    **kwargs: Any,
) -> jax.Array: ...


def pad(
    array: _XtructureT | ArrayLike, pad_width: Any, mode: str | Any = "constant", **kwargs: Any
) -> _XtructureT | jax.Array:
    if isinstance(array, Xtructurable):
        return _dc_batch.pad(array, pad_width, mode=mode, **kwargs)
    return jnp.pad(array, pad_width, mode=mode, **kwargs)


@overload
def stack(
    arrays: Iterable[_XtructureT], axis: int = 0, out: None = None, dtype: None = None
) -> _XtructureT: ...


@overload
def stack(
    arrays: Iterable[ArrayLike], axis: int = 0, out: None = None, dtype: DTypeLike | None = None
) -> jax.Array: ...


def stack(
    arrays, axis: int = 0, out: None = None, dtype: Any | None = None
) -> Xtructurable | jax.Array:
    arrays_list = list(arrays)
    if _check_homogeneous_inputs("stack", arrays_list):
        _reject_dataclass_kwargs("stack", out=out, dtype=dtype)
        return _dc_batch.stack(arrays_list, axis=axis)
    return jnp.stack(arrays_list, axis=axis, out=out, dtype=dtype)


@overload
def reshape(
    a: _XtructureT,
    shape: int | tuple[int, ...] | list[int],
    order: str = "C",
    *,
    copy: None = None,
    out_sharding: None = None,
) -> _XtructureT: ...


@overload
def reshape(
    a: ArrayLike,
    shape: Any,
    order: str = "C",
    *,
    copy: bool | None = None,
    out_sharding: Any = None,
) -> jax.Array: ...


def reshape(
    a, shape, order: str = "C", *, copy: bool | None = None, out_sharding=None
) -> Xtructurable | jax.Array:
    if isinstance(a, Xtructurable):
        if order != "C":
            raise ValueError("xtructure reshape only supports order='C'.")
        _reject_dataclass_kwargs("reshape", copy=copy, out_sharding=out_sharding)
        shape_tuple = tuple(shape) if isinstance(shape, (list, tuple)) else (shape,)
        return a.reshape(shape_tuple)
    return jnp.reshape(a, shape, order=order, copy=copy, out_sharding=out_sharding)


def ravel(a, order: str = "C", *, out_sharding=None):
    if isinstance(a, Xtructurable):
        if order != "C":
            raise ValueError("xtructure ravel only supports order='C'.")
        _reject_dataclass_kwargs("ravel", out_sharding=out_sharding)
        return a.flatten()
    return jnp.ravel(a, order=order, out_sharding=out_sharding)


def flatten(array: Any, order: str = "C") -> Any:
    return ravel(array, order=order)


@overload
def where(
    condition: ArrayLike,
    x: _XtructureT,
    y: _XtructureT,
    /,
    *,
    size: None = None,
    fill_value: None = None,
) -> _XtructureT: ...


@overload
def where(
    condition: ArrayLike,
    x: _XtructureT,
    y: ArrayLike,
    /,
    *,
    size: None = None,
    fill_value: None = None,
) -> _XtructureT: ...


@overload
def where(
    condition: ArrayLike,
    x: ArrayLike,
    y: ArrayLike,
    /,
    *,
    size: None = None,
    fill_value: None = None,
) -> jax.Array: ...


@overload
def where(
    condition: ArrayLike,
    x: None = None,
    y: None = None,
    /,
    *,
    size: int | None = None,
    fill_value: ArrayLike | tuple[ArrayLike, ...] | None = None,
) -> tuple[jax.Array, ...]: ...


def where(
    condition: ArrayLike,
    x: _XtructureT | ArrayLike | None = None,
    y: _XtructureT | ArrayLike | None = None,
    /,
    *,
    size: int | None = None,
    fill_value: ArrayLike | tuple[ArrayLike, ...] | None = None,
) -> _XtructureT | jax.Array | tuple[jax.Array, ...]:
    if x is None and y is None:
        return jnp.where(condition, size=size, fill_value=fill_value)
    if isinstance(x, Xtructurable):
        if y is None:
            raise TypeError("x and y must be provided for xtructure dataclass inputs.")
        if isinstance(y, Xtructurable):
            if jax.tree_util.tree_structure(x) != jax.tree_util.tree_structure(y):
                raise TypeError("x and y must have the same tree structure.")
        _reject_dataclass_kwargs("where", size=size, fill_value=fill_value)
        return _dc_logical.where(condition, x, y)
    if isinstance(y, Xtructurable):
        if x is None:
            raise TypeError("x and y must be provided for xtructure dataclass inputs.")
        raise TypeError("x and y must both be xtructure dataclasses for dataclass where.")
    if x is None or y is None:
        raise TypeError("x and y must be provided together for array inputs.")
    if size is not None or fill_value is not None:
        raise ValueError(
            "size and fill_value arguments cannot be used in three-term where function."
        )
    return jnp.where(condition, x, y)


@overload
def take(
    a: _XtructureT,
    indices: ArrayLike,
    axis: int | None = None,
    out: None = None,
    mode: str | None = None,
    unique_indices: bool = False,
    indices_are_sorted: bool = False,
    fill_value=None,
    *,
    out_sharding: None = None,
) -> _XtructureT: ...


@overload
def take(
    a: ArrayLike,
    indices: ArrayLike,
    axis: int | None = None,
    out: None = None,
    mode: str | None = None,
    unique_indices: bool = False,
    indices_are_sorted: bool = False,
    fill_value=None,
    *,
    out_sharding: Any = None,
) -> jax.Array: ...


def take(
    a: _XtructureT | ArrayLike,
    indices: ArrayLike,
    axis: int | None = None,
    out=None,
    mode: str | None = None,
    unique_indices: bool = False,
    indices_are_sorted: bool = False,
    fill_value=None,
    *,
    out_sharding=None,
) -> _XtructureT | jax.Array:
    if isinstance(a, Xtructurable):
        _reject_dataclass_kwargs("take", out=out, out_sharding=out_sharding)
        return a._map_data(
            lambda x: jnp.take(
                x,
                indices,
                axis=axis,
                mode=mode,
                unique_indices=unique_indices,
                indices_are_sorted=indices_are_sorted,
                fill_value=fill_value,
            )
        )
    kwargs = _with_out_sharding(
        "take",
        jnp.take,
        {
            "axis": axis,
            "out": out,
            "mode": mode,
            "unique_indices": unique_indices,
            "indices_are_sorted": indices_are_sorted,
            "fill_value": fill_value,
        },
        out_sharding,
    )
    return jnp.take(a, indices, **kwargs)


def take_along_axis(
    arr,
    indices,
    axis: int | None = -1,
    mode=None,
    fill_value=None,
    *,
    wrap_negative_indices: bool = True,
    out_sharding=None,
):
    if isinstance(arr, Xtructurable):
        _reject_dataclass_kwargs("take_along_axis", out_sharding=out_sharding)
        return _dc_batch.take_along_axis(
            arr,
            indices,
            axis=axis,
            mode=mode,
            fill_value=fill_value,
            wrap_negative_indices=wrap_negative_indices,
        )
    kwargs = _with_out_sharding(
        "take_along_axis",
        jnp.take_along_axis,
        {
            "mode": mode,
            "fill_value": fill_value,
            "wrap_negative_indices": wrap_negative_indices,
        },
        out_sharding,
    )
    return jnp.take_along_axis(arr, indices, axis=axis, **kwargs)


@overload
def tile(A: _XtructureT, reps: SupportsIndex | Sequence[SupportsIndex]) -> _XtructureT: ...


@overload
def tile(A: ArrayLike, reps: SupportsIndex | Sequence[SupportsIndex]) -> jax.Array: ...


def tile(
    A: _XtructureT | ArrayLike, reps: SupportsIndex | Sequence[SupportsIndex]
) -> _XtructureT | jax.Array:
    if isinstance(A, Xtructurable):
        return _dc_batch.tile(A, reps)
    return jnp.tile(A, reps)


def transpose(a, axes: Sequence[int] | None = None):
    if isinstance(a, Xtructurable):
        return a.transpose(axes)
    return jnp.transpose(a, axes=axes)


def swapaxes(a, axis1: int, axis2: int):
    if isinstance(a, Xtructurable):
        return a.swapaxes(axis1, axis2)
    return jnp.swapaxes(a, axis1, axis2)


@overload
def expand_dims(a: _XtructureT, axis: int | Sequence[int]) -> _XtructureT: ...


@overload
def expand_dims(a: ArrayLike, axis: int | Sequence[int]) -> jax.Array: ...


def expand_dims(a, axis: int | Sequence[int]) -> Xtructurable | jax.Array:
    if isinstance(a, Xtructurable):
        return _dc_shape.expand_dims(a, axis=axis)
    return jnp.expand_dims(a, axis=axis)


def squeeze(a, axis: int | Sequence[int] | None = None):
    if isinstance(a, Xtructurable):
        return _dc_shape.squeeze(a, axis=axis)
    return jnp.squeeze(a, axis=axis)


def repeat(
    a,
    repeats,
    axis: int | None = None,
    *,
    total_repeat_length: int | None = None,
    out_sharding=None,
):
    if isinstance(a, Xtructurable):
        _reject_dataclass_kwargs(
            "repeat", total_repeat_length=total_repeat_length, out_sharding=out_sharding
        )
        return _dc_shape.repeat(a, repeats, axis=axis)
    return jnp.repeat(
        a,
        repeats,
        axis=axis,
        total_repeat_length=total_repeat_length,
        out_sharding=out_sharding,
    )


def split(ary, indices_or_sections, axis: int = 0):
    if isinstance(ary, Xtructurable):
        return _dc_batch.split(ary, indices_or_sections, axis=axis)
    return list(jnp.split(ary, indices_or_sections, axis=axis))


def full_like(
    a,
    fill_value,
    dtype: Any | None = None,
    shape: Any = None,
    *,
    device=None,
    out_sharding=None,
):
    if isinstance(a, Xtructurable):
        _reject_dataclass_kwargs(
            "full_like", dtype=dtype, shape=shape, device=device, out_sharding=out_sharding
        )
        return _dc_fill.full_like(a, fill_value)
    return jnp.full_like(
        a,
        fill_value,
        **_like_kwargs(
            "full_like",
            jnp.full_like,
            dtype=dtype,
            shape=shape,
            device=device,
            out_sharding=out_sharding,
        ),
    )


def zeros_like(
    a,
    dtype: Any | None = None,
    shape: Any = None,
    *,
    device=None,
    out_sharding=None,
):
    if isinstance(a, Xtructurable):
        _reject_dataclass_kwargs(
            "zeros_like",
            dtype=dtype,
            shape=shape,
            device=device,
            out_sharding=out_sharding,
        )
        return _dc_fill.zeros_like(a)
    return jnp.zeros_like(
        a,
        **_like_kwargs(
            "zeros_like",
            jnp.zeros_like,
            dtype=dtype,
            shape=shape,
            device=device,
            out_sharding=out_sharding,
        ),
    )


def ones_like(
    a,
    dtype: Any | None = None,
    shape: Any = None,
    *,
    device=None,
    out_sharding=None,
):
    if isinstance(a, Xtructurable):
        _reject_dataclass_kwargs(
            "ones_like",
            dtype=dtype,
            shape=shape,
            device=device,
            out_sharding=out_sharding,
        )
        return _dc_fill.ones_like(a)
    return jnp.ones_like(
        a,
        **_like_kwargs(
            "ones_like",
            jnp.ones_like,
            dtype=dtype,
            shape=shape,
            device=device,
            out_sharding=out_sharding,
        ),
    )


# ---------------------------------------------------------------------------
# Xtructure extensions (no direct numpy / jax.numpy counterpart)
# ---------------------------------------------------------------------------


def where_no_broadcast(condition: Any, x: Any, y: Any) -> Any:
    """Xtructure extension (no direct numpy/jax.numpy counterpart): strict ``where``.

    Unlike ``jnp.where``, this forbids implicit shape broadcasting and implicit
    dtype promotion across ``condition``, ``x``, and ``y`` leaves.
    """
    return _dc_logical.where_no_broadcast(condition, x, y)


def unique_mask(
    val: Any,
    key: Any | None = None,
    filled: Any | None = None,
    key_fn: Any | None = None,
    batch_len: int | None = None,
    return_index: bool = False,
    return_inverse: bool = False,
) -> Any:
    """Xtructure extension (no direct numpy/jax.numpy counterpart): priority-aware dedup mask.

    Unlike ``jnp.unique``, this returns a fixed-shape boolean mask selecting one
    representative per unique item (with optional ``key`` cost tie-breaking and
    ``filled`` masking) so callers can deduplicate batches inside ``jax.jit``.
    """
    return _dc_unique.unique_mask(
        val,
        key=key,
        filled=filled,
        key_fn=key_fn,
        batch_len=batch_len,
        return_index=return_index,
        return_inverse=return_inverse,
    )


@overload
def update_on_condition(
    dataclass_instance: _XtructureT,
    indices: ArrayLike | tuple[ArrayLike, ...],
    condition: ArrayLike,
    values_to_set: _XtructureT | Any,
    *,
    unique_indices: bool = False,
) -> _XtructureT: ...


@overload
def update_on_condition(
    dataclass_instance: ArrayLike,
    indices: ArrayLike | tuple[ArrayLike, ...],
    condition: ArrayLike,
    values_to_set: ArrayLike | Any,
    *,
    unique_indices: bool = False,
) -> jax.Array: ...


def update_on_condition(
    dataclass_instance: _XtructureT | ArrayLike,
    indices: Any,
    condition: Any,
    values_to_set: Any,
    *,
    unique_indices: bool = False,
) -> _XtructureT | jax.Array:
    """Xtructure extension (no direct numpy/jax.numpy counterpart): first-True-wins scatter.

    Unlike raw ``arr.at[indices].set(...)``, this filters writes by ``condition``
    and deterministically elects the first active writer when ``indices`` collide.
    """
    if isinstance(dataclass_instance, Xtructurable):
        if isinstance(values_to_set, Xtructurable):
            if jax.tree_util.tree_structure(values_to_set) != jax.tree_util.tree_structure(
                dataclass_instance
            ):
                raise TypeError(
                    "values_to_set must have the same tree structure as dataclass_instance."
                )
        return _dc_logical.update_on_condition(
            dataclass_instance,
            indices,
            condition,
            values_to_set,
            unique_indices=unique_indices,
        )
    if isinstance(values_to_set, Xtructurable):
        raise TypeError("values_to_set must not be an xtructure dataclass when updating an array.")
    return _update_array_on_condition(
        jnp.asarray(dataclass_instance),
        indices,
        condition,
        values_to_set,
        unique_indices=unique_indices,
    )


@overload
def compact(
    data: _XtructureT,
    mask: ArrayLike,
    *,
    size: int | None = None,
    fill_value: _XtructureT | None = None,
) -> tuple[_XtructureT, jax.Array]: ...


@overload
def compact(
    data: ArrayLike,
    mask: ArrayLike,
    *,
    size: int | None = None,
    fill_value: ArrayLike | None = None,
) -> tuple[jax.Array, jax.Array]: ...


@overload
def compact(
    data: _TreeT,
    mask: ArrayLike,
    *,
    size: int | None = None,
    fill_value: Any = None,
) -> tuple[_TreeT, jax.Array]: ...


def compact(
    data: Any,
    mask: ArrayLike,
    *,
    size: int | None = None,
    fill_value: Any = None,
) -> tuple[Any, jax.Array]:
    """Xtructure extension (no direct numpy/jax.numpy counterpart): static stream compaction.

    Unlike ``np.compress`` or boolean indexing, this returns ``(compacted, count)``
    with a static output length (``N`` or ``size``) padded at the tail so it runs
    inside ``jax.jit`` while preserving active element order across an
    ``Xtructurable``, an array, or a multi-payload PyTree using a single prefix sum.
    """
    return _dc_order.compact(data, mask, size=size, fill_value=fill_value)


@overload
def sort_by_key(
    keys: ArrayLike,
    data: _XtructureT,
    *,
    axis: int = 0,
    descending: bool = False,
    stable: bool = True,
) -> tuple[jax.Array, _XtructureT]: ...


@overload
def sort_by_key(
    keys: ArrayLike,
    data: ArrayLike,
    *,
    axis: int = 0,
    descending: bool = False,
    stable: bool = True,
) -> tuple[jax.Array, jax.Array]: ...


@overload
def sort_by_key(
    keys: ArrayLike,
    data: _TreeT,
    *,
    axis: int = 0,
    descending: bool = False,
    stable: bool = True,
) -> tuple[jax.Array, _TreeT]: ...


def sort_by_key(
    keys: ArrayLike,
    data: Any,
    *,
    axis: int = 0,
    descending: bool = False,
    stable: bool = True,
) -> tuple[jax.Array, Any]:
    """Xtructure extension (no direct numpy/jax.numpy counterpart): multi-leaf key-value sort.

    Extends ``jax.lax.sort_key_val`` across multi-leaf ``Xtructurable`` dataclasses,
    arrays, or arbitrary multi-payload PyTrees via a single ``jax.lax.sort`` pass
    returning sorted keys directly without re-gathering keys from the permutation.
    """
    return _dc_order.sort_by_key(keys, data, axis=axis, descending=descending, stable=stable)


@overload
def topk(
    keys: ArrayLike,
    data: _XtructureT,
    k: int,
    *,
    axis: int = -1,
    largest: bool = True,
) -> tuple[jax.Array, _XtructureT]: ...


@overload
def topk(
    keys: ArrayLike,
    data: ArrayLike,
    k: int,
    *,
    axis: int = -1,
    largest: bool = True,
) -> tuple[jax.Array, jax.Array]: ...


def topk(
    keys: ArrayLike,
    data: Xtructurable | ArrayLike,
    k: int,
    *,
    axis: int = -1,
    largest: bool = True,
) -> tuple[jax.Array, Xtructurable] | tuple[jax.Array, jax.Array]:
    """Xtructure extension (no direct numpy/jax.numpy counterpart): multi-leaf top-k selection.

    Extends ``jax.lax.top_k`` across multi-leaf ``Xtructurable`` payloads (or trailing
    array axes) by extracting top-``k`` indices along the batch ``axis`` once,
    supporting ``largest=False`` without signed/unsigned inversion overflow.
    """
    if isinstance(data, Xtructurable):
        return _dc_order.topk(keys, data, k, axis=axis, largest=largest)
    return _topk_array(keys, data, k, axis=axis, largest=largest)


@overload
def segment_sum(
    data: _XtructureT,
    segment_ids: ArrayLike,
    num_segments: int,
    *,
    indices_are_sorted: bool = False,
    bucket_size: int | None = None,
) -> _XtructureT: ...


@overload
def segment_sum(
    data: ArrayLike,
    segment_ids: ArrayLike,
    num_segments: int,
    *,
    indices_are_sorted: bool = False,
    bucket_size: int | None = None,
) -> jax.Array: ...


def segment_sum(
    data: Xtructurable | ArrayLike,
    segment_ids: ArrayLike,
    num_segments: int,
    *,
    indices_are_sorted: bool = False,
    bucket_size: int | None = None,
) -> Xtructurable | jax.Array:
    """Xtructure extension (no direct numpy/jax.numpy counterpart): leaf-wise segment sum.

    Delegates to ``jax.ops.segment_sum`` across every SoA leaf of an ``Xtructurable``
    dataclass (or directly on an array), dropping out-of-bounds sentinel segment IDs.
    """
    if isinstance(data, Xtructurable):
        return _dc_segment.segment_reduce(
            "sum",
            data,
            segment_ids,
            num_segments,
            indices_are_sorted=indices_are_sorted,
            bucket_size=bucket_size,
        )
    return _segment_reduce_array(
        "sum",
        data,
        segment_ids,
        num_segments,
        indices_are_sorted=indices_are_sorted,
        bucket_size=bucket_size,
    )


@overload
def segment_min(
    data: _XtructureT,
    segment_ids: ArrayLike,
    num_segments: int,
    *,
    indices_are_sorted: bool = False,
    bucket_size: int | None = None,
) -> _XtructureT: ...


@overload
def segment_min(
    data: ArrayLike,
    segment_ids: ArrayLike,
    num_segments: int,
    *,
    indices_are_sorted: bool = False,
    bucket_size: int | None = None,
) -> jax.Array: ...


def segment_min(
    data: Xtructurable | ArrayLike,
    segment_ids: ArrayLike,
    num_segments: int,
    *,
    indices_are_sorted: bool = False,
    bucket_size: int | None = None,
) -> Xtructurable | jax.Array:
    """Xtructure extension (no direct numpy/jax.numpy counterpart): leaf-wise segment min.

    Delegates to ``jax.ops.segment_min`` across every SoA leaf of an ``Xtructurable``
    dataclass (or directly on an array), dropping out-of-bounds sentinel segment IDs.
    """
    if isinstance(data, Xtructurable):
        return _dc_segment.segment_reduce(
            "min",
            data,
            segment_ids,
            num_segments,
            indices_are_sorted=indices_are_sorted,
            bucket_size=bucket_size,
        )
    return _segment_reduce_array(
        "min",
        data,
        segment_ids,
        num_segments,
        indices_are_sorted=indices_are_sorted,
        bucket_size=bucket_size,
    )


@overload
def segment_max(
    data: _XtructureT,
    segment_ids: ArrayLike,
    num_segments: int,
    *,
    indices_are_sorted: bool = False,
    bucket_size: int | None = None,
) -> _XtructureT: ...


@overload
def segment_max(
    data: ArrayLike,
    segment_ids: ArrayLike,
    num_segments: int,
    *,
    indices_are_sorted: bool = False,
    bucket_size: int | None = None,
) -> jax.Array: ...


def segment_max(
    data: Xtructurable | ArrayLike,
    segment_ids: ArrayLike,
    num_segments: int,
    *,
    indices_are_sorted: bool = False,
    bucket_size: int | None = None,
) -> Xtructurable | jax.Array:
    """Xtructure extension (no direct numpy/jax.numpy counterpart): leaf-wise segment max.

    Delegates to ``jax.ops.segment_max`` across every SoA leaf of an ``Xtructurable``
    dataclass (or directly on an array), dropping out-of-bounds sentinel segment IDs.
    """
    if isinstance(data, Xtructurable):
        return _dc_segment.segment_reduce(
            "max",
            data,
            segment_ids,
            num_segments,
            indices_are_sorted=indices_are_sorted,
            bucket_size=bucket_size,
        )
    return _segment_reduce_array(
        "max",
        data,
        segment_ids,
        num_segments,
        indices_are_sorted=indices_are_sorted,
        bucket_size=bucket_size,
    )


@overload
def segmented_scan(
    data: _XtructureT,
    segment_ids: ArrayLike,
    fn: Callable[[_XtructureT, _XtructureT], _XtructureT],
    *,
    reverse: bool = False,
) -> _XtructureT: ...


@overload
def segmented_scan(
    data: ArrayLike,
    segment_ids: ArrayLike,
    fn: Callable[[jax.Array, jax.Array], jax.Array],
    *,
    reverse: bool = False,
) -> jax.Array: ...


def segmented_scan(
    data: Xtructurable | ArrayLike,
    segment_ids: ArrayLike,
    fn: Callable[[Any, Any], Any],
    *,
    reverse: bool = False,
) -> Xtructurable | jax.Array:
    """Xtructure extension (no direct numpy/jax.numpy counterpart): O(log N) segmented scan.

    Wraps ``jax.lax.associative_scan`` with a Blelloch head-flag operator so ``fn``
    resets cleanly at segment boundaries for both ``Xtructurable`` and array payloads.
    """
    if isinstance(data, Xtructurable):
        return _dc_segment.segmented_scan(data, segment_ids, fn, reverse=reverse)
    data_arr = jnp.asarray(data)
    if data_arr.ndim < 1:
        raise ValueError(f"`data` must be at least 1D, got shape {data_arr.shape}.")
    return _segmented_scan_tree(data_arr, data_arr.shape[0], segment_ids, fn, reverse=reverse)


@overload
def segmented_sort(
    keys: ArrayLike,
    data: _XtructureT,
    segment_ids: ArrayLike,
    *,
    descending: bool = False,
    stable: bool = True,
) -> tuple[jax.Array, _XtructureT]: ...


@overload
def segmented_sort(
    keys: ArrayLike,
    data: ArrayLike,
    segment_ids: ArrayLike,
    *,
    descending: bool = False,
    stable: bool = True,
) -> tuple[jax.Array, jax.Array]: ...


def segmented_sort(
    keys: ArrayLike,
    data: Xtructurable | ArrayLike,
    segment_ids: ArrayLike,
    *,
    descending: bool = False,
    stable: bool = True,
) -> tuple[jax.Array, Xtructurable] | tuple[jax.Array, jax.Array]:
    """Xtructure extension (no direct numpy/jax.numpy counterpart): in-segment sort.

    Uses two-key ``jax.lax.sort`` on ``(segment_ids, keys)`` to sort payloads inside
    each segment without mixing elements across segment boundaries.
    """
    if isinstance(data, Xtructurable):
        return _dc_segment.segmented_sort(
            keys, data, segment_ids, descending=descending, stable=stable
        )
    return _segmented_sort_array(keys, data, segment_ids, descending=descending, stable=stable)


__all__ = [
    # NumPy / jax.numpy mirrors
    "concat",
    "concatenate",
    "pad",
    "stack",
    "reshape",
    "ravel",
    "flatten",
    "where",
    "take",
    "take_along_axis",
    "tile",
    "transpose",
    "swapaxes",
    "expand_dims",
    "squeeze",
    "repeat",
    "split",
    "zeros_like",
    "ones_like",
    "full_like",
    # Xtructure extensions (no direct numpy / jax.numpy counterpart)
    "where_no_broadcast",
    "unique_mask",
    "update_on_condition",
    "compact",
    "sort_by_key",
    "topk",
    "segment_sum",
    "segment_min",
    "segment_max",
    "segmented_scan",
    "segmented_sort",
]
