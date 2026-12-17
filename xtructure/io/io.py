"""Module for saving and loading xtructure dataclasses."""

from __future__ import annotations

import importlib
import os
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any, Dict, Optional, Tuple, Type

import jax.numpy as jnp
import numpy as np

from xtructure.core.base import XtructurableBase
from xtructure.core.layout import get_type_layout
from xtructure.core.layout.bitpack import from_uint8, to_uint8
from xtructure.core.layout.conversion import cast_declared_dtype
from xtructure.core.layout.traversal import (
    build_instance_from_leaf_values,
    iter_leaf_values,
)
from xtructure.core.layout.types import AggregateBitpackLayout, LeafLayout

if TYPE_CHECKING:
    from xtructure.core.protocol import Xtructurable

METADATA_MODULE_KEY = "__xtructure_class_module__"
METADATA_CLASS_NAME_KEY = "__xtructure_class_name__"

_BITPACK_PREFIX = "__xtructure_bitpack__"
_AGGREGATE_KEY = "__xtructure_aggregate_v2__"


def _bitpack_keys(full_key: str) -> Tuple[str, str, str]:
    # Three separate arrays so .npz files stay inspectable and backward compatible.
    data_key = f"{full_key}.{_BITPACK_PREFIX}.data"
    shape_key = f"{full_key}.{_BITPACK_PREFIX}.shape"
    bits_key = f"{full_key}.{_BITPACK_PREFIX}.bits"
    return data_key, shape_key, bits_key


def _v1_lengths(layout: AggregateBitpackLayout) -> tuple[int, int]:
    """Old archives split the last word only when it fits in one or two bytes."""
    remainder = layout.total_bits % 32
    if 0 < remainder <= 16:
        return layout.words_all_len - 1, (remainder + 7) // 8
    return layout.words_all_len, 0


def _save_aggregate(
    value: np.ndarray, layout: AggregateBitpackLayout, key: str
) -> dict[str, np.ndarray]:
    prefix = key.removesuffix("words")
    word_count, tail_bytes = _v1_lengths(layout)
    leading = value.shape[: value.ndim - len(layout.storage_intrinsic_shape)]
    words = np.asarray(value, dtype=layout.storage_dtype.newbyteorder("<"))
    raw = np.ascontiguousarray(words).reshape(leading + (layout.words_len,)).view(np.uint8)
    split = 4 * word_count
    end = split + tail_bytes
    # Raw constructors can set unused high bytes. Never truncate them for an old reader.
    if raw[..., end:].any():
        return {prefix + _AGGREGATE_KEY: words}
    return {
        key: raw[..., :split].view("<u4"),
        prefix + "tail": raw[..., split:end],
    }


def _flatten_leaf_for_save(
    value: Any, leaf: LeafLayout, full_key: str, *, packed: bool
) -> Dict[str, np.ndarray]:
    if leaf.aggregate_storage is not None:
        return _save_aggregate(np.asarray(value), leaf.aggregate_storage, full_key)
    if hasattr(value, "shape") and hasattr(value, "dtype"):
        # Layout owns the IO double-pack policy: packed field byte streams expose
        # `io_pack_bits=None`, while ordinary bit-width-constrained leaves expose
        # the bit count that should be applied to the file representation.
        io_pack_bits = leaf.io_pack_bits
        if packed and io_pack_bits is not None:
            data_key, shape_key, bits_key = _bitpack_keys(full_key)
            packed_bytes = to_uint8(jnp.asarray(value), active_bits=int(io_pack_bits))
            return {
                data_key: np.asarray(packed_bytes, dtype=np.uint8),
                shape_key: np.array(value.shape, dtype=np.int32),
                bits_key: np.array([int(io_pack_bits)], dtype=np.uint8),
            }
        return {full_key: np.asarray(value)}

    # For non-array-like fields, save as 0-dim array.
    return {full_key: np.array(value)}


def _flatten_instance_for_save(
    instance: Xtructurable, *, packed: bool = True
) -> Dict[str, np.ndarray]:
    """Flatten an xtructure instance into a dict for saving."""
    flat_data: Dict[str, np.ndarray] = {}
    for leaf, value in iter_leaf_values(instance):
        flat_data.update(_flatten_leaf_for_save(value, leaf, leaf.dotted_path, packed=packed))
    return flat_data


def save(path: str, instance: Xtructurable, *, packed: bool = True):
    """
    Saves an xtructure dataclass instance to a compressed .npz file.

    This function serializes the instance by flattening its structure and
    saving each field as a NumPy array. It also stores metadata to enable
    reconstruction of the original dataclass type upon loading.
    """
    if not isinstance(instance, XtructurableBase):
        raise TypeError("The provided instance is not a valid xtructure dataclass.")
    instance.layout

    data_to_save = _flatten_instance_for_save(instance, packed=packed)

    cls = instance.__class__
    data_to_save[METADATA_MODULE_KEY] = np.array(cls.__module__)
    data_to_save[METADATA_CLASS_NAME_KEY] = np.array(cls.__name__)

    directory = os.path.dirname(path)
    if directory:
        os.makedirs(directory, exist_ok=True)

    np.savez_compressed(path, **data_to_save)


def _load_leaf_value(leaf: LeafLayout, data: Mapping[str, np.ndarray], owner_name: str) -> Any:
    full_key = leaf.dotted_path
    data_key, shape_key, bits_key = _bitpack_keys(full_key)
    if data_key in data and shape_key in data and bits_key in data:
        bits = int(np.asarray(data[bits_key]).reshape(-1)[0])
        shape = tuple(int(x) for x in np.asarray(data[shape_key]).reshape(-1))
        packed_bytes = jnp.array(data[data_key], dtype=jnp.uint8)
        unpacked = from_uint8(packed_bytes, target_shape=shape, active_bits=bits)
        return cast_declared_dtype(
            unpacked,
            leaf.declared_dtype,
            path=leaf.path,
            context=f"loading {owner_name}",
        )

    if full_key in data:
        return jnp.array(data[full_key])

    raise KeyError(f"Missing field '{full_key}' while loading {owner_name}.")


def _archive_array(
    data: Mapping[str, np.ndarray], key: str, dtype: np.dtype, intrinsic: tuple[int, ...]
) -> np.ndarray:
    # Check before jnp.asarray can narrow an invalid uint64 word to uint32.
    if key not in data:
        raise KeyError(f"Missing aggregate field '{key}'.")
    array = data[key]
    if array.dtype != dtype:
        raise TypeError(f"'{key}' expected dtype {dtype}, got {array.dtype}.")
    if intrinsic and array.shape[-len(intrinsic) :] != intrinsic:
        raise ValueError(f"'{key}' expected trailing shape {intrinsic}, got {array.shape}.")
    return array


def _load_aggregate(
    leaf: LeafLayout, layout: AggregateBitpackLayout, data: Mapping[str, np.ndarray]
) -> np.ndarray:
    prefix = leaf.dotted_path.removesuffix("words")
    key = prefix + _AGGREGATE_KEY
    if key in data:
        if leaf.dotted_path in data or prefix + "tail" in data:
            raise ValueError(f"Mixed v1 and v2 aggregate keys for '{leaf.dotted_path}'.")
        return _archive_array(
            data, key, layout.storage_dtype.newbyteorder("<"), leaf.intrinsic_shape
        )

    word_count, tail_bytes = _v1_lengths(layout)
    parent = leaf.parent_intrinsic_shape
    words = _archive_array(data, leaf.dotted_path, np.dtype("<u4"), parent + (word_count,))
    tail = _archive_array(data, prefix + "tail", np.dtype("u1"), parent + (tail_bytes,))
    leading = words.shape[:-1]
    if leading != tail.shape[:-1]:
        raise ValueError(f"'{leaf.dotted_path}' and '{prefix}tail' have different batch shapes.")

    # Preserve the complete last v1 byte, including inactive bits.
    raw = np.zeros(leading + (layout.storage_bytes,), dtype=np.uint8)
    split = 4 * word_count
    raw[..., :split] = np.ascontiguousarray(words).view(np.uint8)
    raw[..., split : split + tail_bytes] = tail
    return raw.view(layout.storage_dtype.newbyteorder("<")).reshape(
        leading + layout.storage_intrinsic_shape
    )


def _unflatten_data_for_load(cls: type, data: Mapping[str, np.ndarray]) -> Xtructurable:
    """Validate generated storage before transferring its arrays to JAX."""
    leaves = get_type_layout(cls).leaves
    storage: dict[tuple[str, ...], np.ndarray] = {}
    batch = None
    for leaf in leaves:
        if leaf.aggregate_storage is None:
            continue
        words = _load_aggregate(leaf, leaf.aggregate_storage, data)
        shape = words.shape[: words.ndim - len(leaf.intrinsic_shape)]
        if batch is not None and shape != batch:
            raise ValueError(f"'{leaf.dotted_path}' expected batch shape {batch}, got {shape}.")
        batch = shape
        storage[leaf.path] = words

    leaf_values = {
        leaf.path: (
            jnp.asarray(storage[leaf.path])
            if leaf.path in storage
            else _load_leaf_value(leaf, data, cls.__name__)
        )
        for leaf in leaves
    }
    return build_instance_from_leaf_values(cls, leaf_values)


def load(path: str, cls: Optional[Type[Xtructurable]] = None) -> Xtructurable:
    """
    Loads an xtructure dataclass instance from a .npz file.

    When ``cls`` is supplied (for example via ``MyType.load(path)``), validates that
    the recorded class metadata matches ``cls`` and reconstructs directly with ``cls``
    so locally-defined or dynamically-created Xtructurable subclasses do not require
    module-level import resolution.
    """
    with np.load(path, allow_pickle=False) as data:
        if METADATA_MODULE_KEY not in data or METADATA_CLASS_NAME_KEY not in data:
            raise ValueError("File is missing necessary xtructure metadata for loading.")

        module_name = str(data[METADATA_MODULE_KEY])
        class_name = str(data[METADATA_CLASS_NAME_KEY])

        if cls is not None:
            if not (isinstance(cls, type) and issubclass(cls, XtructurableBase)):
                raise TypeError(f"Expected an Xtructurable subclass, got {cls!r}.")
            if cls.__module__ != module_name or cls.__name__ != class_name:
                raise TypeError(
                    f"Loaded instance metadata is for '{module_name}.{class_name}', "
                    f"but expected '{cls.__module__}.{cls.__name__}'."
                )
            target_cls: type = cls
        else:
            try:
                module = importlib.import_module(module_name)
                target_cls = getattr(module, class_name)
            except (ImportError, AttributeError) as e:
                raise ImportError(
                    f"Could not find class '{class_name}' in module '{module_name}'. "
                    f"Ensure the class definition is available. Original error: {e}"
                ) from e

        return _unflatten_data_for_load(target_cls, data)
