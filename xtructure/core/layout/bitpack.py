"""Bitpack Layout: single source of truth for packed-field sizing, layout
facts, low-level bit packing, and field-level pack/unpack.

This module owns:
- `default_unpack_dtype`: the **Packed Data Kind** policy (1/≤8/>8-bit).
- `packed_num_bytes`: byte-count math consumed by **Type Layout** facts.
- `to_uint8` / `from_uint8`: bit-level packing/unpacking primitives, shared by
  the field pack/unpack seam below and the IO save/load adapter.
- `pack_field` / `unpack_field`: field-level pack/unpack against a
  **PackedFieldLayout**, consumed by the in-memory bitpack accessor adapter.
  IO packs whole leaves off `LeafLayout.io_pack_bits` and enters through
  `to_uint8` / `from_uint8` instead.
- `build_aggregate_bitpack_layout`: aggregate eligibility builder.
- `pack_aggregate_words` / `unpack_aggregate_field`: batched little-endian word operations.

`__all__` is the Bitpack Layout surface other Modules may cross. Everything
else here is internal; first-party tests may still observe it.
"""

from __future__ import annotations

import functools
import importlib
from typing import Any, Callable

import chex
import jax
import jax.numpy as jnp
import numpy as np
from jaxtyping import Bool, DTypeLike, Num, UInt8

from xtructure.core.dtype_facts import DTypeKind, dtype_kind

from .types import (
    AggregateBitpackLayout,
    AggregateBitpackReason,
    AggregateLeafLayout,
    AggregateViewFieldLayout,
    FieldLayout,
    PackedFieldLayout,
)

__all__ = [
    "active_bits_word_mask",
    "default_unpack_dtype",
    "packed_num_bytes",
    "to_uint8",
    "from_uint8",
    "pack_field",
    "unpack_field",
    "build_aggregate_bitpack_layout",
    "pack_aggregate_words",
    "unpack_aggregate_field",
]


def ceil_div(a: int, b: int) -> int:
    return int((a + b - 1) // b)


def active_bits_word_mask(
    total_bits: int, storage_shape: tuple[int, ...], dtype: Any
) -> np.ndarray | None:
    """Return a word mask preserving bits ``[0, total_bits)`` or ``None`` if all bits are active."""
    word_dtype = np.dtype(dtype)
    word_bits = word_dtype.itemsize * 8
    words_len = int(np.prod(np.array(storage_shape, dtype=np.int64))) if storage_shape else 1
    if total_bits >= words_len * word_bits:
        return None
    full_mask = (1 << word_bits) - 1
    masks = [
        full_mask
        if (rem := total_bits - idx * word_bits) >= word_bits
        else ((1 << rem) - 1 if rem > 0 else 0)
        for idx in range(words_len)
    ]
    return np.asarray(masks, dtype=word_dtype).reshape(storage_shape)


def default_unpack_dtype(bits: int) -> Any:
    """**Packed Data Kind**: the logical dtype `bits`-wide values unpack into."""
    if bits == 1:
        return jnp.bool_
    if bits <= 8:
        return jnp.uint8
    return jnp.uint32


def packed_num_bytes(num_values: int, active_bits: int) -> int:
    """Return the number of uint8 bytes required to pack ``num_values`` values.

    `to_uint8` emits whole blocks of `lcm(active_bits, 8)` bits, so the byte
    count is the block count times the block's byte width — one formula for
    every supported width.
    """
    if not isinstance(num_values, (int, np.integer)):
        raise TypeError(f"num_values must be an int, got {type(num_values).__name__}")
    if num_values < 0:
        raise ValueError(f"num_values must be non-negative, got {num_values}")
    if not isinstance(active_bits, int):
        raise TypeError(f"active_bits must be an int, got {type(active_bits).__name__}")
    if active_bits < 1 or active_bits > 32:
        raise ValueError(f"active_bits must be 1-32, got {active_bits}")

    block_bits = int(np.lcm(active_bits, 8))
    return ceil_div(num_values, block_bits // active_bits) * (block_bits // 8)


def _aggregate_storage(total_bits: int) -> tuple[np.dtype, tuple[int, ...]]:
    """Choose one static word type and intrinsic shape for every batch and device."""
    if 0 < total_bits <= 8:
        return np.dtype("uint8"), ()
    if 8 < total_bits <= 16:
        return np.dtype("uint16"), ()
    if 33 <= total_bits <= 48:
        return np.dtype("uint16"), (3, 1)
    # A square block of nine bytes avoids the padding of a single nine-byte axis.
    if 65 <= total_bits <= 72:
        return np.dtype("uint8"), (3, 3)
    # In these ranges byte words save space without increasing tiled allocation.
    if 33 <= total_bits % 64 <= 48:
        return np.dtype("uint8"), (ceil_div(total_bits, 8), 1)
    return np.dtype("uint32"), (ceil_div(total_bits, 32), 1)


def to_uint8(values: chex.Array, active_bits: int = 1) -> chex.Array:
    """Pack an array into a uint8 stream using `active_bits` per value.

    Args:
        values: Input array. For active_bits==1, can be bool or integer (0/!=0).
            For active_bits>1, must be integer; only the low active_bits bits
            are retained.
        active_bits: Bits per value in [1, 32].

    Returns:
        A 1D uint8 array of packed bytes.
    """
    assert 1 <= active_bits <= 32, f"active_bits must be 1-32, got {active_bits}"
    value_kind = dtype_kind(values.dtype)

    if active_bits == 1:
        flatten_input = values.reshape((-1,))
        if value_kind not in (DTypeKind.BOOL, DTypeKind.UINT, DTypeKind.INT):
            raise TypeError(
                f"values must be bool or integer array for active_bits=1, got DType Kind {value_kind.value!r}"
            )
        if value_kind is not DTypeKind.BOOL:
            flatten_input = flatten_input != 0
        return jnp.packbits(flatten_input, axis=-1, bitorder="little")

    if value_kind not in (DTypeKind.UINT, DTypeKind.INT):
        raise TypeError(
            f"values must be integer array for active_bits={active_bits}, got DType Kind {value_kind.value!r}"
        )

    values_flat = values.reshape((-1,))

    if active_bits == 8:
        return values_flat.astype(jnp.uint8)

    if active_bits in (2, 4):
        values_per_byte = 8 // active_bits
        padding = (values_per_byte - (values_flat.size % values_per_byte)) % values_per_byte
        if padding:
            values_flat = jnp.concatenate(
                [values_flat, jnp.zeros((padding,), dtype=values_flat.dtype)]
            )
        grouped = values_flat.reshape((-1, values_per_byte))

        def pack_group(group):
            out = jnp.uint8(0)
            for i in range(values_per_byte):
                out = out | (
                    (group[i].astype(jnp.uint8) & jnp.uint8((1 << active_bits) - 1))
                    << jnp.uint8(i * active_bits)
                )
            return out

        return jax.vmap(pack_group)(grouped)

    L = int(np.lcm(active_bits, 8))
    num_values_per_block = L // active_bits
    num_bytes_per_block = L // 8

    padding = (
        num_values_per_block - (values_flat.size % num_values_per_block)
    ) % num_values_per_block
    if padding:
        values_flat = jnp.concatenate([values_flat, jnp.zeros((padding,), dtype=values_flat.dtype)])
    grouped = values_flat.reshape((-1, num_values_per_block))

    if L <= 32:

        def pack_block(group):
            acc = jnp.uint32(0)
            for i in range(num_values_per_block):
                acc = acc | (
                    (group[i].astype(jnp.uint32) & jnp.uint32((1 << active_bits) - 1))
                    << jnp.uint32(i * active_bits)
                )
            return jnp.array(
                [(acc >> jnp.uint32(8 * j)) & jnp.uint32(0xFF) for j in range(num_bytes_per_block)],
                dtype=jnp.uint8,
            )

        packed = jax.vmap(pack_block)(grouped)
        return packed.reshape((-1,))

    mask = jnp.uint32(0xFFFFFFFF if active_bits == 32 else (1 << active_bits) - 1)

    def pack_block(group):
        group = group.astype(jnp.uint32) & mask
        packed_bytes = []
        for output_index in range(num_bytes_per_block):
            start_bit = output_index * 8
            value_index = start_bit // active_bits
            bit_offset = start_bit % active_bits
            byte = group[value_index] >> jnp.uint32(bit_offset)
            bits_filled = active_bits - bit_offset
            value_index += 1
            while bits_filled < 8:
                byte = byte | (group[value_index] << jnp.uint32(bits_filled))
                bits_filled += active_bits
                value_index += 1
            packed_bytes.append((byte & jnp.uint32(0xFF)).astype(jnp.uint8))
        return jnp.stack(packed_bytes)

    packed = jax.vmap(pack_block)(grouped)
    return packed.reshape((-1,))


def from_uint8(
    packed_bytes: chex.Array, target_shape: tuple[int, ...], active_bits: int = 1
) -> chex.Array:
    """Unpack a uint8 stream back into an array of shape `target_shape`.

    For active_bits==1, returns bool. For active_bits>1, returns
    `default_unpack_dtype(active_bits)` values; caller may cast.
    """
    packed_bytes = jnp.asarray(packed_bytes, dtype=jnp.uint8).reshape((-1,))
    assert 1 <= active_bits <= 32, f"active_bits must be 1-32, got {active_bits}"

    num_target_elements = int(np.prod(target_shape))
    assert num_target_elements >= 0, "target_shape must have non-negative product"
    if num_target_elements == 0:
        return jnp.zeros(target_shape, dtype=default_unpack_dtype(active_bits))

    if active_bits == 1:
        bits = jnp.unpackbits(packed_bytes, count=num_target_elements, bitorder="little")
        return bits.reshape(target_shape).astype(jnp.bool_)

    if active_bits == 8:
        return packed_bytes[:num_target_elements].reshape(target_shape)

    if active_bits in (2, 4):
        values_per_byte = 8 // active_bits
        mask = jnp.uint8((1 << active_bits) - 1)

        def unpack_byte(b):
            vals = []
            for i in range(values_per_byte):
                vals.append((b >> jnp.uint8(i * active_bits)) & mask)
            return jnp.array(vals, dtype=jnp.uint8)

        groups = jax.vmap(unpack_byte)(packed_bytes)
        all_values = groups.reshape((-1,))
        return all_values[:num_target_elements].reshape(target_shape)

    L = int(np.lcm(active_bits, 8))
    num_values_per_block = L // active_bits
    num_bytes_per_block = L // 8
    mask = jnp.uint32(0xFFFFFFFF) if active_bits == 32 else jnp.uint32((1 << active_bits) - 1)

    total_blocks = (packed_bytes.size + num_bytes_per_block - 1) // num_bytes_per_block
    total_bytes = total_blocks * num_bytes_per_block
    if total_bytes != packed_bytes.size:
        packed_bytes = jnp.pad(packed_bytes, (0, total_bytes - packed_bytes.size), mode="constant")
    grouped = packed_bytes.reshape((-1, num_bytes_per_block))

    if L <= 32:

        def unpack_block(byte_group):
            acc = jnp.uint32(0)
            for j in range(num_bytes_per_block):
                acc = acc | (byte_group[j].astype(jnp.uint32) << jnp.uint32(8 * j))
            vals = [
                (acc >> jnp.uint32(i * active_bits)) & mask for i in range(num_values_per_block)
            ]
            return jnp.array(vals, dtype=default_unpack_dtype(active_bits))

        blocks = jax.vmap(unpack_block)(grouped)
        all_values = blocks.reshape((-1,))
        return all_values[:num_target_elements].reshape(target_shape)

    def unpack_block(byte_group):
        values = []
        for value_index in range(num_values_per_block):
            start_bit = value_index * active_bits
            byte_index = start_bit // 8
            bit_offset = start_bit % 8
            value = byte_group[byte_index].astype(jnp.uint32) >> jnp.uint32(bit_offset)
            bits_collected = 8 - bit_offset
            byte_index += 1
            while bits_collected < active_bits:
                value = value | (
                    byte_group[byte_index].astype(jnp.uint32) << jnp.uint32(bits_collected)
                )
                bits_collected += 8
                byte_index += 1
            values.append((value & mask).astype(default_unpack_dtype(active_bits)))
        return jnp.stack(values)

    blocks = jax.vmap(unpack_block)(grouped)
    all_values = blocks.reshape((-1,))
    return all_values[:num_target_elements].reshape(target_shape)


def pack_field(
    unpacked_value: Any,
    packed_layout: PackedFieldLayout,
    batch_shape: tuple[int, ...],
):
    """Pack one field's unpacked array into its **PackedFieldLayout** byte stream.

    Used by both the in-memory bitpack accessor adapter and the IO save adapter
    so the two paths cannot diverge.
    """
    packed_bits = packed_layout.packed_bits
    unpacked_shape = packed_layout.unpacked_intrinsic_shape

    arr = jnp.asarray(unpacked_value)
    if arr.shape[: len(batch_shape)] != batch_shape:
        raise ValueError(
            f"Unpacked value batch_shape mismatch: expected {batch_shape}, "
            f"got {arr.shape[: len(batch_shape)]}."
        )
    if arr.shape[len(batch_shape) :] != unpacked_shape:
        raise ValueError(
            f"Unpacked value trailing shape mismatch: expected {unpacked_shape}, "
            f"got {arr.shape[len(batch_shape) :]}."
        )

    return _pack_rows_device(arr, packed_bits, batch_shape + (packed_layout.packed_byte_count,))


@functools.partial(jax.jit, static_argnames=("packed_bits", "packed_shape"))
def _pack_rows_device(
    values: chex.Array, packed_bits: int, packed_shape: tuple[int, ...]
) -> chex.Array:
    """Keep both reshapes inside the pack dispatch for eager callers."""
    batch_shape = packed_shape[:-1]
    # An explicit row count also handles empty intrinsic dimensions.
    flat = values.reshape((int(np.prod(batch_shape)),) + values.shape[len(batch_shape) :])
    packed = jax.vmap(lambda row: to_uint8(row, active_bits=packed_bits))(flat)
    return packed.reshape(packed_shape).astype(jnp.uint8)


def _unpack_rows_host(
    flat: UInt8[np.ndarray, "rows packed_bytes"],  # noqa: F722
    num_values: int,
    active_bits: int,
    unpacked_dtype: DTypeLike,
) -> Bool[np.ndarray, "rows values"] | Num[np.ndarray, "rows values"]:  # noqa: F722
    """Unpack `(rows, packed_bytes)` on the host, mirroring `from_uint8`.

    `to_uint8` emits blocks of `lcm(active_bits, 8)` bits, which hold a whole
    number of both values and bytes — so the stored bytes are one contiguous
    LSB-first bit stream and a single regroup covers every width.
    """
    bits = np.unpackbits(flat, axis=-1, bitorder="little")[:, : num_values * active_bits]
    weights = np.uint64(1) << np.arange(active_bits, dtype=np.uint64)
    values = (bits.reshape(flat.shape[0], num_values, active_bits) * weights).sum(axis=-1)
    return values.astype(unpacked_dtype)


def unpack_field(
    packed_value: Any,
    packed_layout: PackedFieldLayout,
    batch_shape: tuple[int, ...],
):
    """Unpack one field's byte stream back into its logical unpacked array.

    A numpy-backed leaf (e.g. after `jax.device_get`) stays on the host, so
    host-side consumers such as string parsers are not silently pushed back
    onto the device.
    """
    packed_bits = packed_layout.packed_bits
    unpacked_shape = packed_layout.unpacked_intrinsic_shape
    unpacked_dtype = packed_layout.unpacked_dtype
    on_host = isinstance(packed_value, np.ndarray)
    packed_arr = (
        np.asarray(packed_value, dtype=np.uint8)
        if on_host
        else jnp.asarray(packed_value, dtype=jnp.uint8)
    )
    expected_packed_len = packed_layout.packed_byte_count

    if packed_arr.shape[-1] != expected_packed_len:
        raise ValueError(
            f"Packed leaf has wrong trailing length: expected {expected_packed_len}, "
            f"got {packed_arr.shape[-1]}."
        )

    unpacked_flat = (
        _unpack_rows_host(
            packed_arr.reshape((int(np.prod(batch_shape)), expected_packed_len)),
            int(np.prod(unpacked_shape)),
            packed_bits,
            unpacked_dtype,
        )
        if isinstance(packed_arr, np.ndarray)
        else _unpack_rows_device(
            packed_arr.reshape((int(np.prod(batch_shape)), expected_packed_len)),
            tuple(unpacked_shape),
            packed_bits,
            jnp.dtype(unpacked_dtype),
        )
    )
    return unpacked_flat.reshape(batch_shape + unpacked_shape)


@functools.partial(jax.jit, static_argnames=("unpacked_shape", "packed_bits", "unpacked_dtype"))
def _unpack_rows_device(
    flat: chex.Array, unpacked_shape: tuple[int, ...], packed_bits: int, unpacked_dtype
) -> chex.Array:
    """Device counterpart of `_unpack_rows_host`, one dispatch when called eagerly."""

    def _unpack_row(row):
        out = from_uint8(row, target_shape=unpacked_shape, active_bits=packed_bits)
        if out.dtype != unpacked_dtype:
            out = out.astype(unpacked_dtype)
        return out

    return jax.vmap(_unpack_row)(flat)


def _shift_parts(values: jax.Array, offsets: np.ndarray) -> jax.Array:
    """Shift a field that fits in one register to or from its storage words."""
    left = np.maximum(-offsets, 0).astype(np.uint32)
    right = np.maximum(offsets, 0).astype(np.uint32)
    return jnp.where(offsets < 0, values << left, values >> right)


def _pack_field(values: jax.Array, field: AggregateLeafLayout, dtype: Any) -> jax.Array:
    width = jnp.iinfo(dtype).bits
    offset = field.bit_offset % width
    count = ceil_div(offset + field.bit_len, width)
    bits = field.bits
    mask = jnp.uint32((1 << bits) - 1)

    if width % bits == 0 and offset % bits == 0:
        per_word = width // bits
        prefix = offset // bits
        suffix = count * per_word - prefix - field.nvalues
        lanes = jnp.pad(values, ((0, 0), (prefix, suffix))).reshape(
            values.shape[0], count, per_word
        )
        shifts = jnp.arange(per_word, dtype=jnp.uint32) * bits
        return jnp.bitwise_or.reduce((lanes.astype(jnp.uint32) & mask) << shifts, axis=-1)

    if field.bit_len <= 32:
        shifts = jnp.arange(field.nvalues, dtype=jnp.uint32) * bits
        register = jnp.bitwise_or.reduce((values.astype(jnp.uint32) & mask) << shifts, axis=-1)
        return _shift_parts(register[:, None], np.arange(count) * width - offset)

    # The block codec pads its last block. Only keep bytes that touch this field.
    raw = jnp.asarray(jax.vmap(lambda row: to_uint8(row, bits))(values.astype(jnp.uint32)))
    nbytes = count * (width // 8)
    if raw.shape[1] < nbytes:
        raw = jnp.pad(raw, ((0, 0), (0, nbytes - raw.shape[1])))
    raw = raw[:, :nbytes]
    if width > 8:
        raw = jax.lax.bitcast_convert_type(raw.reshape(values.shape[0], count, width // 8), dtype)
    words = raw.astype(jnp.uint32)
    if not offset:
        return words
    carry = jnp.pad(words[:, :-1] >> (width - offset), ((0, 0), (1, 0)))
    return (words << offset) | carry


@functools.partial(jax.jit, static_argnames=("fields", "dtype"))
def pack_aggregate_words(
    arrays: tuple[jax.Array, ...], fields: tuple[AggregateLeafLayout, ...], dtype: Any
) -> jax.Array:
    """Combine consecutive fields, merging only their shared boundary word."""
    parts: list[jax.Array] = []
    for values, field in zip(arrays, fields, strict=True):
        if field.nvalues == 0:
            continue
        words = _pack_field(values, field, dtype)
        if field.bit_offset % jnp.iinfo(dtype).bits:
            previous = parts.pop()
            if previous.shape[1] > 1:
                parts.append(previous[:, :-1])
            parts.append(previous[:, -1:] | words[:, :1])
            words = words[:, 1:]
        if words.shape[1]:
            parts.append(words)
    if not parts:
        return jnp.zeros((arrays[0].shape[0], 0), dtype=dtype)
    return jnp.concatenate(parts, axis=1).astype(dtype)


def _selected_values(words: jax.Array, field: AggregateLeafLayout, indices: jax.Array) -> jax.Array:
    """Gather just the words that can overlap each requested value."""
    width = jnp.iinfo(words.dtype).bits
    bits = field.bits
    pos = jnp.uint32(field.bit_offset) + indices.astype(jnp.uint32) * jnp.uint32(bits)
    start = (pos // jnp.uint32(width)).astype(jnp.int32)
    shift = pos % jnp.uint32(width)
    values = words[:, start].astype(jnp.uint32) >> shift
    # A 32-bit value can touch five bytes when it starts partway into a byte.
    for step in range(1, ceil_div(bits + width - 1, width)):
        distance = jnp.uint32(step * width) - shift
        extra = words[:, jnp.minimum(start + step, words.shape[1] - 1)].astype(jnp.uint32)
        values |= jnp.where(distance < bits, extra << (distance & jnp.uint32(31)), jnp.uint32(0))
    return (values & jnp.uint32((1 << bits) - 1)).astype(field.unpack_dtype)


@functools.partial(jax.jit, static_argnames=("field",))
def unpack_aggregate_field(
    words: jax.Array, field: AggregateLeafLayout, indices: jax.Array | None = None
) -> jax.Array:
    """Return a batch of flattened values, preserving the selection order."""
    if indices is not None:
        return _selected_values(words, field, indices)
    if not field.nvalues:
        return jnp.zeros((words.shape[0], 0), dtype=field.unpack_dtype)

    width = jnp.iinfo(words.dtype).bits
    first, offset = divmod(field.bit_offset, width)
    count = ceil_div(offset + field.bit_len, width)
    cells = words[:, first : first + count].astype(jnp.uint32)
    bits = field.bits
    if width % bits == 0 and offset % bits == 0:
        per_word = width // bits
        shifts = jnp.arange(per_word, dtype=jnp.uint32) * bits
        lanes = (cells[:, :, None] >> shifts).reshape(words.shape[0], count * per_word)
        start = offset // bits
        values = lanes[:, start : start + field.nvalues]
    elif field.bit_len <= 32:
        # At most five words contribute. Static shifts fuse into the consumer
        # without materializing a separate reduction for this short field.
        register = cells[:, 0] >> offset
        for index in range(1, count):
            register |= cells[:, index] << (index * width - offset)
        values = register[:, None] >> (jnp.arange(field.nvalues, dtype=jnp.uint32) * bits)
    else:
        if offset:
            carry = jnp.pad(cells[:, 1:] << (width - offset), ((0, 0), (0, 1)))
            cells = (cells >> offset) | carry
        raw = cells.astype(words.dtype)
        if width > 8:
            raw = jax.lax.bitcast_convert_type(raw, jnp.uint8).reshape(
                words.shape[0], count * (width // 8)
            )
        raw = raw[:, : ceil_div(field.bit_len, 8)]
        return jnp.asarray(jax.vmap(lambda row: from_uint8(row, (field.nvalues,), bits))(raw))

    return (values & jnp.uint32((1 << bits) - 1)).astype(field.unpack_dtype)


def build_aggregate_bitpack_layout(
    root_cls: type,
    fields: tuple[FieldLayout, ...],
    get_type_layout_fn: Callable[[type], Any] | None = None,
) -> AggregateBitpackLayout:
    """Compute current aggregate bitpack eligibility without changing constraints."""
    if get_type_layout_fn is None:
        get_type_layout_fn = importlib.import_module(
            "xtructure.core.layout.type_layout"
        ).get_type_layout

    leaves: list[AggregateLeafLayout] = []
    view_fields_by_owner: dict[type, list[AggregateViewFieldLayout]] = {}
    bit_offset = 0

    def fail(reason: str, reason_kind: AggregateBitpackReason) -> AggregateBitpackLayout:
        return AggregateBitpackLayout(
            eligible=False,
            reason=reason,
            reason_kind=reason_kind,
            leaves=(),
            total_bits=0,
            words_all_len=0,
            storage_dtype=np.dtype("uint32"),
            storage_intrinsic_shape=(0, 1),
            view_fields_by_owner=(),
        )

    def walk(
        owner_type: type,
        cls_fields: tuple[FieldLayout, ...],
        prefix: tuple[str, ...] = (),
    ) -> tuple[str, AggregateBitpackReason] | None:
        nonlocal bit_offset
        owner_view_fields = view_fields_by_owner.setdefault(owner_type, [])
        for field in cls_fields:
            path = prefix + (field.name,)
            if field.nested_type is not None:
                if field.intrinsic_shape != ():
                    return (
                        "aggregate_bitpack currently supports only scalar nested fields. "
                        f"Got intrinsic_shape={field.intrinsic_shape} on {'.'.join(path)}.",
                        AggregateBitpackReason.SCALAR_NESTED,
                    )
                owner_view_fields.append(
                    AggregateViewFieldLayout(
                        owner_type=owner_type,
                        name=field.name,
                        path=path,
                        is_nested=True,
                        nested_type=field.nested_type,
                        unpack_dtype=None,
                        unpacked_shape=(),
                    )
                )
                nested_layout = get_type_layout_fn(field.nested_type)
                nested_reason = walk(nested_layout.cls, nested_layout.fields, path)
                if nested_reason is not None:
                    return nested_reason
                continue

            if field.bits is None:
                return (
                    "aggregate_bitpack requires FieldDescriptor.bits on every primitive leaf. "
                    f"Missing on {'.'.join(path)}.",
                    AggregateBitpackReason.MISSING_BITS,
                )

            bits = int(field.bits)
            unpacked_shape = tuple(field.intrinsic_shape)
            nvalues = (
                int(np.prod(np.array(unpacked_shape, dtype=np.int64))) if unpacked_shape else 1
            )
            bit_len = int(nvalues * bits)
            unpack_dtype = default_unpack_dtype(bits)
            leaves.append(
                AggregateLeafLayout(
                    path=path,
                    bits=bits,
                    unpacked_shape=unpacked_shape,
                    nvalues=nvalues,
                    bit_offset=bit_offset,
                    bit_len=bit_len,
                    unpack_dtype=unpack_dtype,
                    declared_dtype=field.dtype,
                )
            )
            owner_view_fields.append(
                AggregateViewFieldLayout(
                    owner_type=owner_type,
                    name=field.name,
                    path=path,
                    is_nested=False,
                    nested_type=None,
                    unpack_dtype=unpack_dtype,
                    unpacked_shape=unpacked_shape,
                )
            )
            bit_offset += bit_len
        return None

    walk_result = walk(root_cls, fields)
    if walk_result is not None:
        return fail(*walk_result)
    if not leaves:
        return fail(
            "aggregate_bitpack requires at least one primitive leaf.",
            AggregateBitpackReason.NO_LEAVES,
        )

    total_bits = int(bit_offset)
    dtype, shape = _aggregate_storage(total_bits)
    return AggregateBitpackLayout(
        eligible=True,
        reason=None,
        reason_kind=None,
        leaves=tuple(leaves),
        total_bits=total_bits,
        words_all_len=ceil_div(total_bits, 32),
        storage_dtype=dtype,
        storage_intrinsic_shape=shape,
        view_fields_by_owner=tuple(
            (owner, tuple(owner_fields)) for owner, owner_fields in view_fields_by_owner.items()
        ),
    )
