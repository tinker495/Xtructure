"""Aggregate bitpacking across fields of a dataclass.

The class transformation adds a `.packed` property that returns a packed representation
containing a single array of unsigned words chosen from the type layout, and a
`.unpacked` property on the packed representation that reconstructs a logical view.

Opt in via `class State(Xtructurable, bitpack="aggregate"):`.

Rules:
- Only pack primitive array-like fields whose FieldDescriptor.bits is set.
- `bits` can be 1..32.
- Nested Xtructurable fields are supported for scalar nested fields (intrinsic_shape == ()).
"""

from __future__ import annotations

import math
from typing import Any, TypeVar

import jax.numpy as jnp

from xtructure.core.field_descriptors import FieldDescriptor
from xtructure.core.layout.bitpack import ceil_div, pack_aggregate_words, unpack_aggregate_field
from xtructure.core.layout.conversion import cast_declared_dtype
from xtructure.core.layout.traversal import (
    build_instance_from_leaf_values,
    get_path_value,
    iter_leaf_values,
)
from xtructure.core.layout.type_layout import get_type_layout
from xtructure.core.layout.types import (
    AggregateBitpackReason,
    AggregateLeafLayout,
    AggregateStorage,
)

from .generated import GENERATED_PACKED_ROLE, GENERATED_UNPACKED_VIEW_ROLE, register_generated_class

T = TypeVar("T")


def _build_view_types(root_cls: type, *, base_cls: type) -> dict[type, type]:
    """Build a logical view type for each nested owner in the aggregate."""
    view_cache: dict[type, type] = {}
    root_aggregate = get_type_layout(root_cls).aggregate_bitpack

    def _build_view_type(orig: type) -> type:
        cached = view_cache.get(orig)
        if cached is not None:
            return cached

        view_name = f"{orig.__name__}Unpacked"
        annotations: dict[str, Any] = {}
        for field in root_aggregate.view_fields_for(orig):
            if field.nested_type is not None:
                nested_view = _build_view_type(field.nested_type)
                annotations[field.name] = FieldDescriptor.scalar(dtype=nested_view)
            else:
                annotations[field.name] = FieldDescriptor.tensor(
                    dtype=field.unpack_dtype,
                    shape=tuple(field.unpacked_shape),
                    fill_value=0,
                )
        View = type(
            view_name,
            (base_cls,),
            {"__module__": orig.__module__, "__annotations__": annotations},
            bitpack="off",
        )
        register_generated_class(View, role=GENERATED_UNPACKED_VIEW_ROLE)
        view_cache[orig] = View
        return View

    _build_view_type(root_cls)
    return view_cache


def add_aggregate_bitpack(cls: type[T], *, base_cls: type) -> type[T]:
    aggregate = get_type_layout(cls).aggregate_bitpack
    if not aggregate.eligible:
        reason = aggregate.reason or "aggregate_bitpack is not eligible for this type."
        if aggregate.reason_kind is AggregateBitpackReason.SCALAR_NESTED:
            raise NotImplementedError(reason)
        raise ValueError(reason)
    specs = aggregate.leaves
    by_path: dict[tuple[str, ...], AggregateLeafLayout] = {s.path: s for s in specs}
    dtype = aggregate.storage_dtype
    intrinsic = aggregate.storage_intrinsic_shape
    packed_name = f"{cls.__name__}Packed"
    view_types = _build_view_types(cls, base_cls=base_cls)

    def packed_prop(self):
        batch = self.shape
        n = math.prod(batch)
        arrays = tuple(
            jnp.asarray(get_path_value(self, s.path)).reshape(n, s.nvalues) for s in specs
        )
        words = pack_aggregate_words(arrays, specs, dtype)
        return Packed(words=words.reshape(batch + intrinsic))

    def bitpack_schema(cls_: type) -> dict[str, object]:
        """Return a plain-Python description of the aggregate bitpacking layout."""
        return {
            "mode": "aggregate",
            "class": f"{cls.__module__}.{cls.__name__}",
            "total_bits": aggregate.total_bits,
            "payload_bytes": ceil_div(aggregate.total_bits, 8),
            "storage_bytes": aggregate.storage_bytes,
            "storage_dtype": dtype.name,
            "storage_intrinsic_shape": intrinsic,
            "words_all_len": aggregate.words_all_len,
            "words_len": aggregate.words_len,
            "tail_bytes": 0,
            "fields": [
                {
                    "path": ".".join(s.path),
                    "bits": int(s.bits),
                    "bit_offset": int(s.bit_offset),
                    "bit_len": int(s.bit_len),
                    "nvalues": int(s.nvalues),
                    "unpacked_shape": tuple(s.unpacked_shape),
                    "unpacked_dtype_default": str(jnp.dtype(s.unpack_dtype)),
                    "declared_dtype": str(jnp.dtype(s.declared_dtype)),
                }
                for s in specs
            ],
        }

    def unpacked_prop(self):
        words = self.words.reshape(math.prod(self.shape), aggregate.words_len)
        decoded = {
            s.path: unpack_aggregate_field(words, s).reshape(self.shape + s.unpacked_shape)
            for s in specs
        }
        return build_instance_from_leaf_values(cls, decoded, type_map=view_types)

    def unpack_field(
        self,
        name: str,
        *,
        indices: Any = None,
        dtype_policy: str = "default",
    ):
        """Decode a single field from the aggregated packed buffer.

        This avoids materializing the full `.unpacked` dataclass.

        Args:
            name: Field name to decode.
            indices: Optional indices into the *flattened* field values (0..nvalues-1).
                Can be None (decode all), a Python slice, or an int/array/list of ints.
                Returned shape:
                - None: batch + unpacked_shape
                - indices provided: batch + (len(indices),)
            dtype_policy:
                - "default": decode to default dtype (bool/uint8/uint32 based on bits)
                - "declared": decode then cast to the field's declared dtype
        """
        if dtype_policy not in ("default", "declared"):
            raise ValueError(f"dtype_policy must be 'default' or 'declared', got {dtype_policy!r}")

        # Support dotted paths for nested leaves: "inner.codes"
        path = tuple(name.split(".")) if isinstance(name, str) else tuple(name)
        if path not in by_path:
            raise KeyError(f"Unknown field '{name}' for {packed_name}.")
        spec = by_path[path]
        if isinstance(indices, slice):
            start = 0 if indices.start is None else int(indices.start)
            stop = spec.nvalues if indices.stop is None else int(indices.stop)
            step = 1 if indices.step is None else int(indices.step)
            indices = jnp.arange(start, stop, step, dtype=jnp.int32)
        elif indices is not None:
            indices = jnp.asarray(indices, dtype=jnp.int32).reshape(-1)

        words = self.words.reshape(math.prod(self.shape), aggregate.words_len)
        values = unpack_aggregate_field(words, spec, indices)
        shape = spec.unpacked_shape if indices is None else (values.shape[1],)
        out = values.reshape(self.shape + shape)
        if dtype_policy == "declared":
            out = cast_declared_dtype(
                out,
                spec.declared_dtype,
                path=spec.path,
                context=f"unpacking {packed_name}.{name}",
            )
        return out

    def unpack(self, *, dtype_policy: str = "default"):
        """Unpack the aggregated byte-stream.

        Args:
            dtype_policy:
                - "default": return the logical view type (`<Cls>Unpacked`).
                  Dtypes default to bool for 1-bit, uint8 for <=8, uint32 for >8.
                - "declared": return the original dataclass type, casting fields
                  back to their declared dtypes (validation-friendly).
        """
        if dtype_policy not in ("default", "declared"):
            raise ValueError(f"dtype_policy must be 'default' or 'declared', got {dtype_policy!r}")
        if dtype_policy == "default":
            return self.unpacked

        view_values = {leaf.path: value for leaf, value in iter_leaf_values(self.unpacked)}
        return build_instance_from_leaf_values(cls, view_values, cast_declared=True)

    def as_original(self):
        """Backward-compatible alias for `unpack(dtype_policy="declared")`."""
        return self.unpack(dtype_policy="declared")

    Packed = type(
        packed_name,
        (AggregateStorage, base_cls),
        {
            "__module__": cls.__module__,
            "_aggregate_layout": aggregate,
            "__annotations__": {
                "words": FieldDescriptor.tensor(dtype=dtype.type, shape=intrinsic, fill_value=0),
            },
            "bitpack_schema": classmethod(bitpack_schema),
            "unpacked": property(unpacked_prop),
            "unpack_field": unpack_field,
            "unpack": unpack,
            "as_original": as_original,
        },
        bitpack="off",
    )
    register_generated_class(Packed, role=GENERATED_PACKED_ROLE)
    setattr(cls, "Packed", Packed)
    setattr(cls, "packed", property(packed_prop))
    setattr(cls, "bitpack_schema", classmethod(bitpack_schema))
    return cls
