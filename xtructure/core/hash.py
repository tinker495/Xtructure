"""Instance Layout-aware hash adapter for xtructure dataclasses.

Owns both ends of the hash pipeline in one Module:

* **Value Uint32 Encoding** policy — ``leaf_to_bytes`` / ``tree_to_bytes`` for
  byte streams, ``leaf_to_uint32`` / ``tree_to_uint32`` for scalar uint32 lanes,
  ``batched_leaf_to_uint32_rows`` / ``batched_tree_to_uint32_rows`` for
  ``(batch, lanes)`` rows. Padding and lane packing stay parity-locked across
  the scalar and batched surfaces via a single **DType Kind** dispatch.

* Hash reducers — ``hash_fast_uint32ed`` for flat uint32 streams and
  ``hash_fast_uint32ed_batched`` for ``(n, k) -> (n,)``.

Xtructurable exposes four Instance Layout-aware members:
``bytes`` / ``uint32ed`` / ``hash`` / ``hash_with_uint32ed``. ``StructuredType``
dispatch happens in the polymorphic helpers below; per-``cls`` closures are
forbidden so hash semantics stay ``cls``-agnostic.
"""

from __future__ import annotations

import math
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from xtructure.core.base import XtructurableBase
from xtructure.core.dtype_facts import DTypeKind, dtype_kind
from xtructure.core.structuredtype import StructuredType

# ---------------------------------------------------------------------------
# Low-level lane packers
# ---------------------------------------------------------------------------


def split_uint64_to_uint32(u64: Any) -> jnp.ndarray:
    """Split a ``uint64`` array into interleaved ``uint32`` words."""
    u64 = jnp.asarray(u64, dtype=jnp.uint64)
    lo = jnp.uint32(u64 & jnp.uint64(0xFFFFFFFF))
    hi = jnp.uint32(u64 >> jnp.uint64(32))
    return jnp.stack((lo, hi), axis=-1).reshape(-1)


def pack_uint16_to_uint32(u16: Any) -> jnp.ndarray:
    """Pack ``uint16`` values into ``uint32`` lanes with zero-padding."""
    u16 = jnp.asarray(u16, dtype=jnp.uint16).reshape(-1)
    pad = (-u16.size) % 2
    if pad:
        u16 = jnp.pad(u16, (0, pad), mode="constant", constant_values=0)
    u16 = jnp.reshape(u16, (-1, 2))
    lo = u16[:, 0].astype(jnp.uint32)
    hi = u16[:, 1].astype(jnp.uint32)
    return (lo | (hi << jnp.uint32(16))).reshape(-1)


@jax.jit
def leaf_to_bytes(leaf: Any) -> jnp.ndarray:
    """Convert an array-like leaf to a flat byte array."""
    leaf = jnp.asarray(leaf)
    cast, _ = _uint_lane_policy(leaf.dtype)
    return jax.lax.bitcast_convert_type(cast(leaf), jnp.uint8).reshape(-1)


def tree_to_bytes(value: Any) -> jnp.ndarray:
    """Validate structured nodes eagerly, then encode the PyTree's leaves."""

    def validate_node(node: Any) -> bool:
        if isinstance(node, XtructurableBase):
            node.layout
        # Keep descending through containers and nested structured nodes.
        return False

    return _leaves_to_bytes(jax.tree_util.tree_leaves(value, is_leaf=validate_node))


@jax.jit
def _leaves_to_bytes(leaves: list[Any]) -> jnp.ndarray:
    if not leaves:
        return jnp.array([], dtype=jnp.uint8)
    return jnp.concatenate([leaf_to_bytes(leaf) for leaf in leaves])


def bytes_to_uint32(byte_array: Any) -> jnp.ndarray:
    """Convert byte values to ``uint32`` lanes with runtime-safe padding."""
    byte_array = jnp.asarray(byte_array, dtype=jnp.uint8).reshape(-1)
    bytes_len = byte_array.shape[0]
    if bytes_len == 0:
        return jnp.zeros((0,), dtype=jnp.uint32)

    pad_len = (-bytes_len) % 4
    if pad_len:
        byte_array = jnp.pad(byte_array, (0, pad_len), mode="constant", constant_values=0)

    chunks = jnp.reshape(byte_array, (-1, 4))
    return jax.lax.bitcast_convert_type(chunks, jnp.uint32).reshape(-1)


def canonical_float_bits(value: jax.Array) -> jax.Array:
    """Clear only IEEE negative zero, even on devices that flush subnormals."""
    width = value.dtype.itemsize * 8
    bits = jax.lax.bitcast_convert_type(value, jnp.dtype(f"uint{width}"))
    # Unsigned-zero float8 formats reserve 0x80 for a nonzero value or NaN.
    if width == 8 and np.asarray(-0.0, dtype=value.dtype).view(np.uint8) != 0x80:
        return bits
    negative_zero = jnp.asarray(1 << (width - 1), dtype=bits.dtype)
    return jnp.where(bits == negative_zero, 0, bits)


def _uint_lane_policy(dtype):
    """Return ``(staging_cast, pack_mode)`` for a primitive JAX dtype.

    ``staging_cast(value)`` casts/bitcasts the value to the canonical staging
    dtype (u8 / u16 / u32 / u64).  ``pack_mode`` is one of:
    ``"passthrough"``, ``"byte_pack"``, ``"u16_pack"``, ``"u64_split"``.

    Raises ``TypeError`` for unknown DType Kind.
    """
    kind = dtype_kind(dtype)

    if kind is DTypeKind.BOOL:
        return (lambda v: jnp.asarray(v).astype(jnp.uint8)), "byte_pack"

    if kind in (DTypeKind.UINT, DTypeKind.INT):
        bits = jnp.iinfo(dtype).bits
        if bits == 8:
            return (lambda v: jnp.asarray(v).astype(jnp.uint8)), "byte_pack"
        if bits == 16:
            return (lambda v: jnp.asarray(v).astype(jnp.uint16)), "u16_pack"
        if bits == 32:
            return (lambda v: jnp.asarray(v).astype(jnp.uint32)), "passthrough"
        if bits == 64:
            return (lambda v: jnp.asarray(v).astype(jnp.uint64)), "u64_split"

    if kind is DTypeKind.FLOAT:
        if jnp.finfo(dtype).bits == 8:
            return canonical_float_bits, "byte_pack"
        if dtype == jnp.float32:
            return canonical_float_bits, "passthrough"
        if dtype == jnp.float64:
            return canonical_float_bits, "u64_split"
        if dtype in (jnp.float16, jnp.bfloat16):
            return canonical_float_bits, "u16_pack"

    raise TypeError(f"Unsupported DType Kind for value uint32 encoding: {dtype!r}.")


def validate_hash_dtype(dtype: jnp.dtype) -> None:
    """Reject unsupported or lossy key specifications before allocating storage."""
    if jax.dtypes.canonicalize_dtype(dtype) != dtype:
        raise TypeError(f"HashTable key dtype {dtype} requires JAX x64 mode.")
    _uint_lane_policy(dtype)


def _scalar_pack(staged: jnp.ndarray, mode: str) -> jnp.ndarray:
    """Pack a staged scalar array into a 1-D ``uint32`` array."""
    if mode == "passthrough":
        return staged.reshape(-1)
    if mode == "byte_pack":
        return bytes_to_uint32(staged)
    if mode == "u16_pack":
        return pack_uint16_to_uint32(staged)
    # u64_split
    return split_uint64_to_uint32(staged)


def _row_pack(staged: jnp.ndarray, mode: str, batch_len: int) -> jnp.ndarray:
    """Pack a staged batched array into a ``(batch_len, lanes)`` ``uint32`` array."""
    cols = math.prod(staged.shape[1:])
    flat = staged.reshape(batch_len, cols)
    if mode == "passthrough":
        return flat
    if mode == "byte_pack":
        return pack_uint8_rows_to_uint32(flat)
    if mode == "u16_pack":
        return pack_uint16_rows_to_uint32(flat)
    # u64_split
    return split_uint64_rows_to_uint32(flat)


def leaf_to_uint32(leaf: Any) -> jnp.ndarray:
    """Convert a single PyTree leaf to the canonical ``uint32`` representation."""
    leaf = jnp.asarray(leaf)
    cast, mode = _uint_lane_policy(leaf.dtype)
    return _scalar_pack(cast(leaf), mode)


@jax.jit
def tree_to_uint32(value: Any) -> jnp.ndarray:
    """Convert a PyTree to a flat canonical ``uint32`` array."""
    flat_leaves = [leaf_to_uint32(leaf) for leaf in jax.tree.leaves(value)]
    if len(flat_leaves) == 0:
        return jnp.zeros((0,), dtype=jnp.uint32)
    return jnp.concatenate(flat_leaves)


def pack_uint8_rows_to_uint32(rows: Any) -> jnp.ndarray:
    """Pack ``(batch, bytes)`` ``uint8`` rows into per-row ``uint32`` lanes."""
    rows = jnp.asarray(rows, dtype=jnp.uint8)
    batch_len, row_len = rows.shape
    pad_len = (-row_len) % 4
    if pad_len:
        rows = jnp.pad(rows, ((0, 0), (0, pad_len)), mode="constant", constant_values=0)
    if rows.shape[1] == 0:
        return jnp.zeros((batch_len, 0), dtype=jnp.uint32)
    lanes = rows.shape[1] // 4
    chunks = rows.reshape(batch_len, lanes, 4)
    return jax.lax.bitcast_convert_type(chunks, jnp.uint32).reshape(batch_len, lanes)


def pack_uint16_rows_to_uint32(rows: Any) -> jnp.ndarray:
    """Pack ``(batch, lanes)`` ``uint16`` rows into per-row ``uint32`` lanes."""
    rows = jnp.asarray(rows, dtype=jnp.uint16)
    batch_len, row_len = rows.shape
    pad_len = (-row_len) % 2
    if pad_len:
        rows = jnp.pad(rows, ((0, 0), (0, pad_len)), mode="constant", constant_values=0)
    if rows.shape[1] == 0:
        return jnp.zeros((batch_len, 0), dtype=jnp.uint32)
    pairs = rows.reshape(batch_len, rows.shape[1] // 2, 2)
    lo = pairs[:, :, 0].astype(jnp.uint32)
    hi = pairs[:, :, 1].astype(jnp.uint32)
    return lo | (hi << jnp.uint32(16))


def split_uint64_rows_to_uint32(rows: Any) -> jnp.ndarray:
    """Split ``(batch, lanes)`` ``uint64`` rows into interleaved ``uint32`` lanes."""
    rows = jnp.asarray(rows, dtype=jnp.uint64)
    lo = (rows & jnp.uint64(0xFFFFFFFF)).astype(jnp.uint32)
    hi = (rows >> jnp.uint64(32)).astype(jnp.uint32)
    return jnp.stack((lo, hi), axis=-1).reshape(rows.shape[0], rows.shape[1] * 2)


def batched_leaf_to_uint32_rows(leaf: Any, batch_len: int) -> jnp.ndarray:
    """Convert a batched PyTree leaf into row-wise canonical ``uint32`` lanes.

    Padding is applied per row and per leaf, matching the scalar ``uint32ed``
    representation produced by :func:`tree_to_uint32`.
    """
    leaf = jnp.asarray(leaf)
    if leaf.ndim == 0 or leaf.shape[0] != batch_len:
        raise ValueError(
            "default uint32 row encoding expects every dynamic leaf to carry "
            f"leading batch dimension {batch_len}; got leaf shape {leaf.shape}."
        )
    cast, mode = _uint_lane_policy(leaf.dtype)
    return _row_pack(cast(leaf), mode, batch_len)


def batched_tree_to_uint32_rows(value: Any, batch_len: int | None = None) -> jnp.ndarray:
    """Return row-wise canonical ``uint32`` keys for a batched PyTree."""
    leaves = jax.tree.leaves(value)
    if batch_len is None:
        if not leaves or not leaves[0].ndim:
            raise ValueError("Expected a PyTree with a leading batch axis.")
        batch_len = leaves[0].shape[0]
    uint32_leaves = [batched_leaf_to_uint32_rows(leaf, batch_len) for leaf in leaves]
    if not uint32_leaves:
        return jnp.zeros((batch_len, 0), dtype=jnp.uint32)
    return jnp.concatenate(uint32_leaves, axis=1)


# ---------------------------------------------------------------------------
# Hash reducers
# ---------------------------------------------------------------------------


def _avalanche32(h):
    """Avalanche mixer for 32-bit words."""
    h = jnp.uint32(h)
    h = h ^ (h >> 16)
    h = h * jnp.uint32(0x85EBCA77)
    h = h ^ (h >> 13)
    h = h * jnp.uint32(0xC2B2AE3D)
    h = h ^ (h >> 16)
    return h


@jax.jit
def hash_fast_uint32ed(uint32ed, seed=jnp.uint32(0)):
    """Vectorized hash reducer for a flat uint32 stream."""
    uint32ed = jnp.asarray(uint32ed, dtype=jnp.uint32).reshape(-1)
    seed = jnp.uint32(seed)
    if uint32ed.size == 0:
        return _avalanche32(seed ^ jnp.uint32(0x9E3779B1))

    idx = jnp.arange(uint32ed.shape[0], dtype=jnp.uint32)
    salt = idx * jnp.uint32(0x9E3779B1)
    lanes = _avalanche32(uint32ed ^ salt ^ seed)
    combined = jnp.bitwise_xor.reduce(lanes)
    combined ^= jnp.uint32(uint32ed.shape[0] << 2)
    combined ^= seed
    return _avalanche32(combined)


@jax.jit
def hash_fast_uint32ed_batched(rows, seed=jnp.uint32(0)):
    """Row-wise hash reducer for (n, k) uint32 keys -> (n,) hashes.

    Algorithmically identical to ``vmap(hash_fast_uint32ed)`` but reduces along
    axis 1 directly to avoid the per-row vmap overhead.
    """
    rows = jnp.asarray(rows, dtype=jnp.uint32)
    if rows.ndim == 1:
        rows = rows[:, None]
    seed = jnp.uint32(seed)
    n, k = rows.shape
    if k == 0:
        scalar = _avalanche32(seed ^ jnp.uint32(0x9E3779B1))
        return jnp.full((n,), scalar, dtype=jnp.uint32)

    idx = jnp.arange(k, dtype=jnp.uint32)
    salt = idx * jnp.uint32(0x9E3779B1)
    lanes = _avalanche32(rows ^ salt[None, :] ^ seed)
    combined = jnp.bitwise_xor.reduce(lanes, axis=1)
    combined ^= jnp.uint32(k << 2)
    combined ^= seed
    return _avalanche32(combined)


@jax.jit
def hash_fast_uint32ed_batched_dual(
    rows, seed1=jnp.uint32(0), seed2=jnp.uint32(0x9E3779B1)
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Compute primary and secondary hashes in a single pass over ``(n, k)`` uint32 rows.

    Bit-identical to calling :func:`hash_fast_uint32ed_batched` twice with ``seed1`` and ``seed2``.
    """
    rows = jnp.asarray(rows, dtype=jnp.uint32)
    if rows.ndim == 1:
        rows = rows[:, None]
    seed1 = jnp.uint32(seed1)
    seed2 = jnp.uint32(seed2)
    n, k = rows.shape
    if k == 0:
        s1 = _avalanche32(seed1 ^ jnp.uint32(0x9E3779B1))
        s2 = _avalanche32(seed2 ^ jnp.uint32(0x9E3779B1))
        return jnp.full((n,), s1, dtype=jnp.uint32), jnp.full((n,), s2, dtype=jnp.uint32)

    idx = jnp.arange(k, dtype=jnp.uint32)
    salt = idx * jnp.uint32(0x9E3779B1)
    salted = rows ^ salt[None, :]
    k_mix = jnp.uint32(k << 2)
    c1 = jnp.bitwise_xor.reduce(_avalanche32(salted ^ seed1), axis=1) ^ k_mix ^ seed1
    c2 = jnp.bitwise_xor.reduce(_avalanche32(salted ^ seed2), axis=1) ^ k_mix ^ seed2
    return _avalanche32(c1), _avalanche32(c2)


# ---------------------------------------------------------------------------
# Polymorphic per-instance dispatch
# ---------------------------------------------------------------------------


def _batched_uint32_rows(self) -> tuple[tuple[int, ...], jnp.ndarray]:
    """Pack arbitrary-rank BATCHED instances into ``(flat_batch, lanes)`` uint32 rows."""
    batch_shape = self.shape
    if len(batch_shape) == 1:
        return batch_shape, batched_tree_to_uint32_rows(self, batch_shape[0])
    batch_ndim = len(batch_shape)
    flat_batch = math.prod(batch_shape)
    flat_leaves = [
        jnp.asarray(leaf).reshape((flat_batch,) + jnp.asarray(leaf).shape[batch_ndim:])
        for leaf in jax.tree.leaves(self)
    ]
    return batch_shape, batched_tree_to_uint32_rows(flat_leaves, flat_batch)


def _uint32ed(self) -> jax.Array:
    """Polymorphic uint32 lanes dispatched by Instance Layout.

    SINGLE  -> 1-D ``(lanes,)`` via :func:`tree_to_uint32`.
    BATCHED -> ``(*batch_shape, lanes)`` via :func:`batched_tree_to_uint32_rows`.
    """
    st = self.structured_type
    if st is StructuredType.SINGLE:
        return tree_to_uint32(self)
    batch_shape, rows = _batched_uint32_rows(self)
    return rows if len(batch_shape) == 1 else rows.reshape(batch_shape + (rows.shape[1],))


def _h(self, seed: int = 0) -> jax.Array:
    """Hash polymorphic by Instance Layout.

    SINGLE  -> scalar hash.
    BATCHED -> ``(*batch_shape,)`` hash array via :func:`hash_fast_uint32ed_batched`.
    """
    st = self.structured_type
    if st is StructuredType.SINGLE:
        return hash_fast_uint32ed(tree_to_uint32(self), seed)
    batch_shape, rows = _batched_uint32_rows(self)
    hashed = hash_fast_uint32ed_batched(rows, seed)
    return hashed if len(batch_shape) == 1 else hashed.reshape(batch_shape)


def _h_with_uint32ed(self, seed: int = 0) -> tuple[jax.Array, jax.Array]:
    """Hash and uint32 lanes polymorphic by Instance Layout.

    Returns ``(hash, uint32ed)`` whose shapes mirror :func:`_h` and
    :func:`_uint32ed`.
    """
    st = self.structured_type
    if st is StructuredType.SINGLE:
        u = tree_to_uint32(self)
        return hash_fast_uint32ed(u, seed), u
    batch_shape, rows = _batched_uint32_rows(self)
    hashed = hash_fast_uint32ed_batched(rows, seed)
    if len(batch_shape) == 1:
        return hashed, rows
    return hashed.reshape(batch_shape), rows.reshape(batch_shape + (rows.shape[1],))
