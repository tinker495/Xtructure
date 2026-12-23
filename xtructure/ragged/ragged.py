"""Variable-length SoA batch container aligned with JAX ragged collectives."""

from __future__ import annotations

import operator
from dataclasses import replace
from functools import partial
from typing import Any, Callable, Literal, overload

import jax
import jax.numpy as jnp
import numpy as np
from jax.typing import ArrayLike

from .. import numpy as xnp
from ..core.dataclass import base_dataclass
from ..core.protocol import Xtructurable
from ..core.structuredtype import StructuredType

RAGGED_INDEX_DTYPE = jnp.int32
_MAX_INDEX = int(np.iinfo(np.int32).max)


def _resolve_max_nnz(max_nnz: int | None, default: int) -> int:
    if max_nnz is not None:
        if isinstance(max_nnz, bool):
            raise TypeError(f"`max_nnz` must be an integer or None, got {max_nnz!r}.")
        resolved = operator.index(max_nnz)
    else:
        resolved = default
    if resolved < 0 or resolved > _MAX_INDEX:
        raise ValueError(f"`max_nnz` must be in [0, {_MAX_INDEX}], got {resolved}.")
    return resolved


def _dense_offsets_and_sizes(
    lengths: jax.Array, max_nnz: int
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Compute dense CSR ``(offsets, sizes, total_size, overflow)`` clipped to ``max_nnz``."""
    if lengths.shape[0] == 0:
        empty = jnp.zeros((0,), dtype=RAGGED_INDEX_DTYPE)
        return empty, empty, RAGGED_INDEX_DTYPE(0), jnp.bool_(False)
    clipped = jnp.maximum(lengths.astype(RAGGED_INDEX_DTYPE), RAGGED_INDEX_DTYPE(0))
    raw_ends = jnp.cumsum(clipped, dtype=RAGGED_INDEX_DTYPE)
    raw_starts = raw_ends - clipped
    cap = RAGGED_INDEX_DTYPE(max_nnz)
    overflow = raw_ends[-1] > cap
    offsets = jnp.minimum(raw_starts, cap)
    ends = jnp.minimum(raw_ends, cap)
    sizes = ends - offsets
    total_size = jnp.sum(sizes, dtype=RAGGED_INDEX_DTYPE)
    return offsets, sizes, total_size, overflow


def _segment_ids_from_offsets_sizes(
    offsets: jax.Array, sizes: jax.Array, max_nnz: int, num_segments: int
) -> jax.Array:
    """Map each slot in ``[0, max_nnz)`` to its owning segment ID or ``num_segments``."""
    if max_nnz == 0:
        return jnp.zeros((0,), dtype=RAGGED_INDEX_DTYPE)
    if num_segments == 0:
        return jnp.zeros((max_nnz,), dtype=RAGGED_INDEX_DTYPE)

    # Empty segments can share an offset with a later active segment. Taking a
    # reverse cumulative minimum over active starts makes searchsorted skip empty
    # segments and land on the owning active segment even when gaps exist.
    active_starts = jnp.where(sizes > RAGGED_INDEX_DTYPE(0), offsets, RAGGED_INDEX_DTYPE(max_nnz))
    monotone_starts = jax.lax.associative_scan(jnp.minimum, active_starts, reverse=True)
    pos = jnp.arange(max_nnz, dtype=RAGGED_INDEX_DTYPE)
    cand = jnp.searchsorted(monotone_starts, pos, side="right").astype(
        RAGGED_INDEX_DTYPE
    ) - RAGGED_INDEX_DTYPE(1)
    safe_cand = jnp.clip(cand, RAGGED_INDEX_DTYPE(0), RAGGED_INDEX_DTYPE(num_segments - 1))
    seg_start = offsets[safe_cand]
    seg_end = seg_start + sizes[safe_cand]
    in_seg = (cand >= RAGGED_INDEX_DTYPE(0)) & (pos >= seg_start) & (pos < seg_end)
    return jnp.where(in_seg, cand, RAGGED_INDEX_DTYPE(num_segments))


def _mask_values_by_slot(
    values: Xtructurable, value_class: type[Xtructurable], keep_mask: jax.Array
) -> Xtructurable:
    default_item = value_class.default()
    return values._map_data(
        lambda v, d: jnp.where(
            keep_mask.reshape(keep_mask.shape + (1,) * (v.ndim - keep_mask.ndim)), v, d
        ),
        default_item,
    )


@partial(jax.jit, static_argnums=(0, 1, 2))
def _ragged_build_jit(
    max_nnz: int, num_segments: int, value_class: type[Xtructurable]
) -> "RaggedArray":
    values = value_class.default((max_nnz,))
    offsets = jnp.zeros((num_segments,), dtype=RAGGED_INDEX_DTYPE)
    sizes = jnp.zeros((num_segments,), dtype=RAGGED_INDEX_DTYPE)
    total_size = RAGGED_INDEX_DTYPE(0)
    return RaggedArray(
        max_nnz=max_nnz,
        num_segments=num_segments,
        value_class=value_class,
        values=values,
        offsets=offsets,
        sizes=sizes,
        total_size=total_size,
    )


@partial(jax.jit, static_argnums=(2,))
def _ragged_from_padded_jit(
    padded_values: Xtructurable, lengths: jax.Array, max_nnz: int
) -> tuple["RaggedArray", jax.Array]:
    num_segments, max_len = padded_values.shape
    clipped_lengths = jnp.clip(
        lengths.astype(RAGGED_INDEX_DTYPE),
        RAGGED_INDEX_DTYPE(0),
        RAGGED_INDEX_DTYPE(max_len),
    )
    mask = (
        jnp.arange(max_len, dtype=RAGGED_INDEX_DTYPE)[None, :] < clipped_lengths[:, None]
    ).reshape((num_segments * max_len,))
    flat_vals = padded_values.reshape((num_segments * max_len,))
    compacted, _ = xnp.compact(flat_vals, mask, size=max_nnz)
    offsets, sizes, total_size, overflow = _dense_offsets_and_sizes(clipped_lengths, max_nnz)
    return (
        RaggedArray(
            max_nnz=max_nnz,
            num_segments=num_segments,
            value_class=type(padded_values),
            values=compacted,
            offsets=offsets,
            sizes=sizes,
            total_size=total_size,
        ),
        overflow,
    )


@partial(jax.jit, static_argnums=(2,))
def _ragged_from_2d_mask_jit(
    values_2d: Xtructurable, mask_2d: jax.Array, max_nnz: int
) -> tuple["RaggedArray", jax.Array]:
    """Pack row-ordered 2D masked values into dense CSR in O(B*A) without sorting."""
    num_segments, max_len = values_2d.shape
    mask_bool = jnp.asarray(mask_2d, dtype=jnp.bool_)
    lengths = jnp.sum(mask_bool, axis=1, dtype=RAGGED_INDEX_DTYPE)
    offsets, sizes, total_size, overflow = _dense_offsets_and_sizes(lengths, max_nnz)
    flat_mask = mask_bool.reshape((num_segments * max_len,))
    flat_vals = values_2d.reshape((num_segments * max_len,))
    compacted, _ = xnp.compact(flat_vals, flat_mask, size=max_nnz)
    return (
        RaggedArray(
            max_nnz=max_nnz,
            num_segments=num_segments,
            value_class=type(values_2d),
            values=compacted,
            offsets=offsets,
            sizes=sizes,
            total_size=total_size,
        ),
        overflow,
    )


def _compact_2d_mask_coords(
    mask_2d: jax.Array, max_nnz: int
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """Compact active ``(row, col)`` pairs from a 2D bool mask in O(B*A) without sorting."""
    num_segments, max_len = mask_2d.shape
    mask_bool = jnp.asarray(mask_2d, dtype=jnp.bool_)
    lengths = jnp.sum(mask_bool, axis=1, dtype=RAGGED_INDEX_DTYPE)
    offsets, sizes, total_size, overflow = _dense_offsets_and_sizes(lengths, max_nnz)
    if max_nnz == 0 or num_segments == 0 or max_len == 0:
        zeros = jnp.zeros((max_nnz,), dtype=RAGGED_INDEX_DTYPE)
        active = jnp.zeros((max_nnz,), dtype=jnp.bool_)
        return zeros, zeros, active, offsets, sizes, total_size, overflow

    flat_mask = mask_bool.reshape((num_segments * max_len,))
    flat_idx = jnp.arange(num_segments * max_len, dtype=RAGGED_INDEX_DTYPE)
    packed_flat, _ = xnp.compact(
        flat_idx, flat_mask, size=max_nnz, fill_value=RAGGED_INDEX_DTYPE(0)
    )
    active = jnp.arange(max_nnz, dtype=RAGGED_INDEX_DTYPE) < total_size
    safe_flat = jnp.where(active, packed_flat, RAGGED_INDEX_DTYPE(0))
    width = RAGGED_INDEX_DTYPE(max_len)
    row_idx = safe_flat // width
    col_idx = safe_flat % width
    return row_idx, col_idx, active, offsets, sizes, total_size, overflow


@partial(jax.jit, static_argnums=(2, 3))
def _ragged_from_segment_ids_jit(
    values: Xtructurable,
    segment_ids: jax.Array,
    num_segments: int,
    max_nnz: int,
    valid: jax.Array | None = None,
) -> tuple["RaggedArray", jax.Array]:
    n = values.shape[0]
    seg = segment_ids.astype(RAGGED_INDEX_DTYPE)
    active = (seg >= RAGGED_INDEX_DTYPE(0)) & (seg < RAGGED_INDEX_DTYPE(num_segments))
    if valid is not None:
        active = active & jnp.asarray(valid, dtype=jnp.bool_)
    masked_seg = jnp.where(active, seg, RAGGED_INDEX_DTYPE(num_segments))

    _, sorted_vals = xnp.sort_by_key(masked_seg, values, axis=0, descending=False, stable=True)
    value_class = type(values)
    if max_nnz < n:
        resized = sorted_vals[:max_nnz]
    elif max_nnz > n:
        resized = xnp.concat([sorted_vals, value_class.default((max_nnz - n,))], axis=0)
    else:
        resized = sorted_vals

    if num_segments == 0:
        counts = jnp.zeros((0,), dtype=RAGGED_INDEX_DTYPE)
    else:
        counts = jnp.bincount(masked_seg, length=num_segments + 1)[:num_segments].astype(
            RAGGED_INDEX_DTYPE
        )
    offsets, sizes, total_size, overflow = _dense_offsets_and_sizes(counts, max_nnz)
    if max_nnz > 0:
        keep = jnp.arange(max_nnz, dtype=RAGGED_INDEX_DTYPE) < total_size
        resized = _mask_values_by_slot(resized, value_class, keep)
    return (
        RaggedArray(
            max_nnz=max_nnz,
            num_segments=num_segments,
            value_class=value_class,
            values=resized,
            offsets=offsets,
            sizes=sizes,
            total_size=total_size,
        ),
        overflow,
    )


@partial(jax.jit, static_argnums=(1,))
def _ragged_to_padded_jit(ragged: "RaggedArray", max_len: int) -> tuple[Xtructurable, jax.Array]:
    if ragged.num_segments == 0 or max_len == 0 or ragged.max_nnz == 0:
        padded = ragged.value_class.default((ragged.num_segments, max_len))
        valid = jnp.zeros((ragged.num_segments, max_len), dtype=jnp.bool_)
        return padded, valid
    col = jnp.arange(max_len, dtype=RAGGED_INDEX_DTYPE)[None, :]
    pos = ragged.offsets[:, None] + col
    valid = (
        (col < ragged.sizes[:, None])
        & (pos >= RAGGED_INDEX_DTYPE(0))
        & (pos < RAGGED_INDEX_DTYPE(ragged.max_nnz))
    )
    safe_pos = jnp.where(valid, pos, RAGGED_INDEX_DTYPE(0))
    gathered = ragged.values._map_data(lambda v: v[safe_pos])
    masked = _mask_values_by_slot(gathered, ragged.value_class, valid)
    return masked, valid


@partial(jax.jit, static_argnums=(2,))
def _ragged_slice_segment_jit(
    ragged: "RaggedArray", seg_idx: jax.Array, max_len: int
) -> tuple[Xtructurable, jax.Array]:
    if max_len == 0 or ragged.max_nnz == 0 or ragged.num_segments == 0:
        return ragged.value_class.default((max_len,)), jnp.zeros((max_len,), dtype=jnp.bool_)
    in_bounds = (seg_idx >= RAGGED_INDEX_DTYPE(0)) & (
        seg_idx < RAGGED_INDEX_DTYPE(ragged.num_segments)
    )
    safe_idx = jnp.where(in_bounds, seg_idx, RAGGED_INDEX_DTYPE(0))
    seg_off = jnp.where(in_bounds, ragged.offsets[safe_idx], RAGGED_INDEX_DTYPE(0))
    seg_len = jnp.where(in_bounds, ragged.sizes[safe_idx], RAGGED_INDEX_DTYPE(0))
    col = jnp.arange(max_len, dtype=RAGGED_INDEX_DTYPE)
    pos = seg_off + col
    valid = (
        in_bounds
        & (col < seg_len)
        & (pos >= RAGGED_INDEX_DTYPE(0))
        & (pos < RAGGED_INDEX_DTYPE(ragged.max_nnz))
    )
    safe_pos = jnp.where(valid, pos, RAGGED_INDEX_DTYPE(0))
    gathered = ragged.values._map_data(lambda v: v[safe_pos])
    masked = _mask_values_by_slot(gathered, ragged.value_class, valid)
    return masked, valid


@partial(jax.jit, static_argnums=(2,))
def _ragged_gather_segments_jit(
    ragged: "RaggedArray", seg_indices: jax.Array, out_max_nnz: int
) -> tuple["RaggedArray", jax.Array]:
    m = seg_indices.shape[0]
    if m == 0 or ragged.num_segments == 0:
        sel_offsets = jnp.zeros((m,), dtype=RAGGED_INDEX_DTYPE)
        sel_sizes = jnp.zeros((m,), dtype=RAGGED_INDEX_DTYPE)
    else:
        in_bounds = (seg_indices >= RAGGED_INDEX_DTYPE(0)) & (
            seg_indices < RAGGED_INDEX_DTYPE(ragged.num_segments)
        )
        safe_idx = jnp.where(in_bounds, seg_indices, RAGGED_INDEX_DTYPE(0))
        sel_offsets = jnp.where(in_bounds, ragged.offsets[safe_idx], RAGGED_INDEX_DTYPE(0))
        sel_sizes = jnp.where(in_bounds, ragged.sizes[safe_idx], RAGGED_INDEX_DTYPE(0))

    out_offsets, out_sizes, out_total, overflow = _dense_offsets_and_sizes(sel_sizes, out_max_nnz)
    if out_max_nnz == 0 or m == 0 or ragged.max_nnz == 0:
        out_vals = ragged.value_class.default((out_max_nnz,))
    else:
        out_seg = _segment_ids_from_offsets_sizes(out_offsets, out_sizes, out_max_nnz, m)
        active = out_seg < RAGGED_INDEX_DTYPE(m)
        safe_out_seg = jnp.where(active, out_seg, RAGGED_INDEX_DTYPE(0))
        local = jnp.arange(out_max_nnz, dtype=RAGGED_INDEX_DTYPE) - out_offsets[safe_out_seg]
        src = sel_offsets[safe_out_seg] + local
        active = (
            active & (src >= RAGGED_INDEX_DTYPE(0)) & (src < RAGGED_INDEX_DTYPE(ragged.max_nnz))
        )
        safe_src = jnp.where(active, src, RAGGED_INDEX_DTYPE(0))
        gathered = ragged.values._map_data(lambda v: v[safe_src])
        out_vals = _mask_values_by_slot(gathered, ragged.value_class, active)
    return (
        RaggedArray(
            max_nnz=out_max_nnz,
            num_segments=m,
            value_class=ragged.value_class,
            values=out_vals,
            offsets=out_offsets,
            sizes=out_sizes,
            total_size=out_total,
        ),
        overflow,
    )


@base_dataclass(static_fields=("max_nnz", "num_segments", "value_class"))
class RaggedArray:
    """Variable-length SoA batch container aligned with ``jax.lax.ragged_all_to_all``.

    Stores a flat 1D ``values`` batch of shape ``(max_nnz,)`` paired with ``int32``
    ``offsets``, ``sizes``, and ``total_size``. Builders produce dense CSR layouts,
    while ``from_parts`` supports ordered, non-overlapping internal gaps.
    """

    max_nnz: int
    num_segments: int
    value_class: type[Xtructurable]
    values: Xtructurable
    offsets: jax.Array
    sizes: jax.Array
    total_size: jax.Array

    @staticmethod
    def build(max_nnz: int, num_segments: int, value_class: type[Xtructurable]) -> "RaggedArray":
        """Build an empty ``RaggedArray`` with static capacities ``max_nnz`` and ``num_segments``."""
        if isinstance(max_nnz, bool):
            raise TypeError(f"`max_nnz` must be an integer, got {max_nnz!r}.")
        if isinstance(num_segments, bool):
            raise TypeError(f"`num_segments` must be an integer, got {num_segments!r}.")
        cap = operator.index(max_nnz)
        nseg = operator.index(num_segments)
        if cap < 0 or cap > _MAX_INDEX:
            raise ValueError(f"`max_nnz` must be in [0, {_MAX_INDEX}], got {cap}.")
        if nseg < 0 or nseg > _MAX_INDEX:
            raise ValueError(f"`num_segments` must be in [0, {_MAX_INDEX}], got {nseg}.")
        if not (isinstance(value_class, type) and issubclass(value_class, Xtructurable)):
            raise TypeError("`value_class` must be an Xtructurable subclass.")
        return _ragged_build_jit(cap, nseg, value_class)

    @staticmethod
    def from_parts(values: Xtructurable, offsets: ArrayLike, sizes: ArrayLike) -> "RaggedArray":
        """Wrap explicit ``(values, offsets, sizes)`` (ordered, non-overlapping segments/gaps)."""
        if not isinstance(values, Xtructurable):
            raise TypeError("`values` must be an Xtructurable instance.")
        if values.structured_type != StructuredType.BATCHED or len(values.shape) != 1:
            raise ValueError(f"`values` must have a 1D batch shape, got {values.shape}.")
        off_arr = jnp.asarray(offsets, dtype=RAGGED_INDEX_DTYPE)
        size_arr = jnp.asarray(sizes, dtype=RAGGED_INDEX_DTYPE)
        if off_arr.ndim != 1 or size_arr.ndim != 1 or off_arr.shape != size_arr.shape:
            raise ValueError(
                f"`offsets` {off_arr.shape} and `sizes` {size_arr.shape} must be matching 1D arrays."
            )
        return RaggedArray(
            max_nnz=values.shape[0],
            num_segments=off_arr.shape[0],
            value_class=type(values),
            values=values,
            offsets=off_arr,
            sizes=size_arr,
            total_size=jnp.sum(size_arr, dtype=RAGGED_INDEX_DTYPE),
        )

    @overload
    @staticmethod
    def from_padded(
        padded_values: Xtructurable,
        lengths: ArrayLike,
        *,
        max_nnz: int | None = None,
        return_overflow: Literal[False] = False,
    ) -> "RaggedArray": ...

    @overload
    @staticmethod
    def from_padded(
        padded_values: Xtructurable,
        lengths: ArrayLike,
        *,
        max_nnz: int | None = None,
        return_overflow: Literal[True],
    ) -> tuple["RaggedArray", jax.Array]: ...

    @staticmethod
    def from_padded(
        padded_values: Xtructurable,
        lengths: ArrayLike,
        *,
        max_nnz: int | None = None,
        return_overflow: bool = False,
    ) -> "RaggedArray | tuple[RaggedArray, jax.Array]":
        """Compress a 2D-batched ``(num_segments, max_len)`` table and ``lengths`` into CSR.

        Pass ``return_overflow=True`` to also receive a boolean scalar indicating
        whether total clipped lengths exceeded ``max_nnz``.
        """
        if not isinstance(padded_values, Xtructurable):
            raise TypeError("`padded_values` must be an Xtructurable instance.")
        if padded_values.structured_type != StructuredType.BATCHED or len(padded_values.shape) != 2:
            raise ValueError(
                f"`padded_values` must have a 2D batch shape, got {padded_values.shape}."
            )
        num_segments, max_len = padded_values.shape
        len_arr = jnp.asarray(lengths)
        if len_arr.ndim != 1 or len_arr.shape[0] != num_segments:
            raise ValueError(f"`lengths` shape {len_arr.shape} must match ({num_segments},).")
        resolved_cap = _resolve_max_nnz(max_nnz, num_segments * max_len)
        ragged, overflow = _ragged_from_padded_jit(padded_values, len_arr, resolved_cap)
        return (ragged, overflow) if return_overflow else ragged

    @staticmethod
    def from_2d_mask(
        values_2d: Xtructurable,
        mask_2d: ArrayLike,
        *,
        max_nnz: int | None = None,
    ) -> tuple["RaggedArray", jax.Array]:
        """Pack row-ordered 2D masked ``Xtructurable`` values into dense CSR in O(B*A).

        Uses a single prefix-sum compaction (``xnp.compact``) with zero sorting and
        always returns ``(ragged, overflow)`` so callers handle capacity exceedance
        explicitly (e.g., chunked or dense fallback) rather than silently truncating.
        """
        if not isinstance(values_2d, Xtructurable):
            raise TypeError("`values_2d` must be an Xtructurable instance.")
        if values_2d.structured_type != StructuredType.BATCHED or len(values_2d.shape) != 2:
            raise ValueError(f"`values_2d` must have a 2D batch shape, got {values_2d.shape}.")
        mask_arr = jnp.asarray(mask_2d, dtype=jnp.bool_)
        if mask_arr.shape != values_2d.shape:
            raise ValueError(
                f"`mask_2d` shape {mask_arr.shape} must match `values_2d` shape {values_2d.shape}."
            )
        num_segments, max_len = values_2d.shape
        resolved_cap = _resolve_max_nnz(max_nnz, num_segments * max_len)
        return _ragged_from_2d_mask_jit(values_2d, mask_arr, resolved_cap)

    @staticmethod
    def from_2d_mask_with(
        mask_2d: ArrayLike,
        value_fn: Callable[[jax.Array, jax.Array, jax.Array], Xtructurable],
        *,
        max_nnz: int | None = None,
    ) -> tuple["RaggedArray", jax.Array]:
        """Compact active ``(row_idx, col_idx)`` coordinates from ``mask_2d`` and materialize values.

        Avoids allocating a dense ``(num_segments, max_len)`` value tensor: compacts only
        active ``int32`` coordinates in O(B*A) with zero sorting, invokes
        ``value_fn(row_idx, col_idx, active)`` on the ``(max_nnz,)`` packed coordinates,
        masks inactive tail slots to ``default()``, and returns ``(ragged, overflow)``.
        """
        mask_arr = jnp.asarray(mask_2d, dtype=jnp.bool_)
        if mask_arr.ndim != 2:
            raise ValueError(f"`mask_2d` must be 2D, got shape {mask_arr.shape}.")
        num_segments, max_len = mask_arr.shape
        resolved_cap = _resolve_max_nnz(max_nnz, num_segments * max_len)
        row_idx, col_idx, active, offsets, sizes, total_size, overflow = _compact_2d_mask_coords(
            mask_arr, resolved_cap
        )
        values = value_fn(row_idx, col_idx, active)
        if not isinstance(values, Xtructurable):
            raise TypeError("`value_fn` must return an Xtructurable instance.")
        if values.structured_type != StructuredType.BATCHED or values.shape != (resolved_cap,):
            raise ValueError(f"`value_fn` must return shape ({resolved_cap},), got {values.shape}.")
        value_class = type(values)
        if resolved_cap > 0:
            values = _mask_values_by_slot(values, value_class, active)
        return (
            RaggedArray(
                max_nnz=resolved_cap,
                num_segments=num_segments,
                value_class=value_class,
                values=values,
                offsets=offsets,
                sizes=sizes,
                total_size=total_size,
            ),
            overflow,
        )

    @overload
    @staticmethod
    def from_segment_ids(
        values: Xtructurable,
        segment_ids: ArrayLike,
        num_segments: int,
        *,
        valid: ArrayLike | None = None,
        max_nnz: int | None = None,
        return_overflow: Literal[False] = False,
    ) -> "RaggedArray": ...

    @overload
    @staticmethod
    def from_segment_ids(
        values: Xtructurable,
        segment_ids: ArrayLike,
        num_segments: int,
        *,
        valid: ArrayLike | None = None,
        max_nnz: int | None = None,
        return_overflow: Literal[True],
    ) -> tuple["RaggedArray", jax.Array]: ...

    @staticmethod
    def from_segment_ids(
        values: Xtructurable,
        segment_ids: ArrayLike,
        num_segments: int,
        *,
        valid: ArrayLike | None = None,
        max_nnz: int | None = None,
        return_overflow: bool = False,
    ) -> "RaggedArray | tuple[RaggedArray, jax.Array]":
        """Pack unordered 1D ``values`` into dense CSR using ``segment_ids``.

        Pass ``return_overflow=True`` to also receive a boolean scalar indicating
        whether total valid in-range items exceeded ``max_nnz``.
        """
        if not isinstance(values, Xtructurable):
            raise TypeError("`values` must be an Xtructurable instance.")
        if values.structured_type != StructuredType.BATCHED or len(values.shape) != 1:
            raise ValueError(f"`values` must have a 1D batch shape, got {values.shape}.")
        n = values.shape[0]
        seg_arr = jnp.asarray(segment_ids)
        if seg_arr.ndim != 1 or seg_arr.shape[0] != n:
            raise ValueError(f"`segment_ids` shape {seg_arr.shape} must match ({n},).")
        if not jnp.issubdtype(seg_arr.dtype, jnp.integer):
            raise TypeError(f"`segment_ids` must have an integer dtype, got {seg_arr.dtype}.")
        if isinstance(num_segments, bool):
            raise TypeError(f"`num_segments` must be an integer, got {num_segments!r}.")
        nseg = operator.index(num_segments)
        if nseg < 0 or nseg > _MAX_INDEX:
            raise ValueError(f"`num_segments` must be in [0, {_MAX_INDEX}], got {nseg}.")
        if valid is not None:
            valid_arr = jnp.asarray(valid, dtype=jnp.bool_)
            if valid_arr.ndim != 1 or valid_arr.shape[0] != n:
                raise ValueError(f"`valid` shape {valid_arr.shape} must match ({n},).")
        else:
            valid_arr = None
        resolved_cap = _resolve_max_nnz(max_nnz, n)
        ragged, overflow = _ragged_from_segment_ids_jit(
            values, seg_arr, nseg, resolved_cap, valid_arr
        )
        return (ragged, overflow) if return_overflow else ragged

    def segment_ids(self) -> jax.Array:
        """Return ``int32[max_nnz]`` segment IDs, marking gaps and inactive slots as ``num_segments``."""
        return _segment_ids_from_offsets_sizes(
            self.offsets, self.sizes, self.max_nnz, self.num_segments
        )

    def to_padded(self, max_len: int) -> tuple[Xtructurable, jax.Array]:
        """Materialize ``(padded[num_segments, max_len], valid[num_segments, max_len])``."""
        if isinstance(max_len, bool):
            raise TypeError(f"`max_len` must be an integer, got {max_len!r}.")
        ml = operator.index(max_len)
        if ml < 0:
            raise ValueError(f"`max_len` must be non-negative, got {ml}.")
        return _ragged_to_padded_jit(self, ml)

    def slice_segment(
        self, seg_idx: int | jax.Array, max_len: int
    ) -> tuple[Xtructurable, jax.Array]:
        """Slice one segment into ``(values[max_len], valid[max_len])``, masking OOB indices."""
        if isinstance(max_len, bool):
            raise TypeError(f"`max_len` must be an integer, got {max_len!r}.")
        ml = operator.index(max_len)
        if ml < 0:
            raise ValueError(f"`max_len` must be non-negative, got {ml}.")
        idx_arr = jnp.asarray(seg_idx, dtype=RAGGED_INDEX_DTYPE)
        if idx_arr.ndim != 0:
            raise ValueError(f"`seg_idx` must be a scalar, got shape {idx_arr.shape}.")
        return _ragged_slice_segment_jit(self, idx_arr, ml)

    @overload
    def gather_segments(
        self,
        seg_indices: ArrayLike,
        *,
        max_nnz: int | None = None,
        return_overflow: Literal[False] = False,
    ) -> "RaggedArray": ...

    @overload
    def gather_segments(
        self,
        seg_indices: ArrayLike,
        *,
        max_nnz: int | None = None,
        return_overflow: Literal[True],
    ) -> tuple["RaggedArray", jax.Array]: ...

    def gather_segments(
        self,
        seg_indices: ArrayLike,
        *,
        max_nnz: int | None = None,
        return_overflow: bool = False,
    ) -> "RaggedArray | tuple[RaggedArray, jax.Array]":
        """Gather selected segments in order into a dense ``RaggedArray``.

        Pass ``return_overflow=True`` to also receive a boolean scalar indicating
        whether total gathered segment sizes exceeded ``max_nnz``.
        """
        idx_arr = jnp.asarray(seg_indices)
        if idx_arr.ndim != 1:
            raise ValueError(f"`seg_indices` must be 1D, got shape {idx_arr.shape}.")
        if not jnp.issubdtype(idx_arr.dtype, jnp.integer):
            raise TypeError(f"`seg_indices` must have an integer dtype, got {idx_arr.dtype}.")
        out_cap = _resolve_max_nnz(max_nnz, self.max_nnz)
        ragged, overflow = _ragged_gather_segments_jit(
            self, idx_arr.astype(RAGGED_INDEX_DTYPE), out_cap
        )
        return (ragged, overflow) if return_overflow else ragged

    def compact(self) -> "RaggedArray":
        """Remove internal gaps and return a densely packed CSR ``RaggedArray``."""
        return self.gather_segments(
            jnp.arange(self.num_segments, dtype=RAGGED_INDEX_DTYPE),
            max_nnz=self.max_nnz,
        )

    def sort(
        self,
        keys: ArrayLike,
        *,
        descending: bool = False,
        stable: bool = True,
    ) -> tuple[jax.Array, "RaggedArray"]:
        """Sort each segment by ``keys`` and pack active segments densely from index 0."""
        keys_arr = jnp.asarray(keys)
        if keys_arr.shape != (self.max_nnz,):
            raise ValueError(
                f"`keys` shape {keys_arr.shape} must match (max_nnz,)={(self.max_nnz,)}."
            )
        seg_ids = self.segment_ids()
        sorted_keys, sorted_vals = xnp.segmented_sort(
            keys_arr, self.values, seg_ids, descending=descending, stable=stable
        )
        new_offsets, new_sizes, new_total, _ = _dense_offsets_and_sizes(self.sizes, self.max_nnz)
        if self.max_nnz > 0:
            keep = jnp.arange(self.max_nnz, dtype=RAGGED_INDEX_DTYPE) < new_total
            sorted_vals = _mask_values_by_slot(sorted_vals, self.value_class, keep)
        return sorted_keys, replace(
            self,
            values=sorted_vals,
            offsets=new_offsets,
            sizes=new_sizes,
            total_size=new_total,
        )

    def scan(self, fn: Callable[[Any, Any], Any], *, reverse: bool = False) -> "RaggedArray":
        """Run an associative prefix scan within each segment, masking gaps to defaults."""
        seg_ids = self.segment_ids()
        scanned = xnp.segmented_scan(self.values, seg_ids, fn, reverse=reverse)
        if self.max_nnz > 0:
            active = seg_ids < RAGGED_INDEX_DTYPE(self.num_segments)
            scanned = _mask_values_by_slot(scanned, self.value_class, active)
        return replace(self, values=scanned)

    def reduce(self, op: Literal["sum", "min", "max"]) -> Xtructurable:
        """Reduce active elements per segment via ``sum``, ``min``, or ``max``."""
        reducers = {
            "sum": xnp.segment_sum,
            "min": xnp.segment_min,
            "max": xnp.segment_max,
        }
        reducer = reducers.get(op)
        if reducer is None:
            raise ValueError(f"Unsupported reduce op {op!r}; expected 'sum', 'min', or 'max'.")
        seg_ids = self.segment_ids()
        return reducer(self.values, seg_ids, self.num_segments)
