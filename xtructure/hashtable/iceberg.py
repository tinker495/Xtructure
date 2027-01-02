"""Next-generation IcebergHashTable: ASH Dense Key Arena + 2-Tier Bounded Iceberg Index.

Architecture (HT-2 + HT-3 + HT-4 + HT-5):
- **Dense Append-Only Key Arena (`ASH`, TPAMI '22):** Keys live in ``table`` of shape
  ``(capacity + 1,)`` (last index = padding sentinel), eliminating power-of-2 cliff waste
  for both keys and downstream JAxtar side arrays while guaranteeing immutable ``HashIdx``.
- **Compact 2-Tier Bounded Index (`Compact GPU Iceberg` Euro-Par '24 + `WarpSpeed` ALENEX '26):**
  - L1 Front Yard (~85% slots): 16-slot buckets, ``uint16`` tags (32 B = 1 GPU L2 sector),
    ``uint32`` arena IDs, and 4-way monotonic ``uint8`` Morton Bloom-OTA (``PVLDB '18``).
  - L2 Backyard (~15% slots): 8-slot Power-of-Two-Choices buckets + rare >88% LF linear spill.
  - Exact non-power-of-2 sizing via bit-exact ``mulhi_u32`` (immune to ``x64=False``).
- **Dual Execution Backends (``jax.lax.platform_dependent``):**
  - Portable Pure-XLA (GPU / TPU v5e-v6e / CPU): zero ``while_loop`` on normal lookup,
    zero ``jax.lax.sort`` on insert via deterministic in-place ``slot_ids`` ``scatter-min``
    claim placement (``HashFight`` + ``Priority Updates``). All arrays 1D flattened.
  - CUDA SM80+ Mosaic GPU: half-warp ``cg_size=16`` 32B-sector probe + zero-copy
    ``jax.new_ref``/``jax.freeze`` lock-free atomic insert.
"""

from __future__ import annotations

import math
import os
from collections.abc import Sequence
from dataclasses import replace
from functools import partial
from typing import Any, NamedTuple

import chex
import jax
import jax.numpy as jnp
import numpy as np

from ..core.dataclass import base_dataclass
from ..core.dtype_facts import SIZE_DTYPE
from ..core.hash import (
    batched_tree_to_uint32_rows,
    hash_fast_uint32ed,
    hash_fast_uint32ed_batched_dual,
    tree_to_uint32,
    validate_hash_dtype,
)
from ..core.layout import get_type_layout
from ..core.pytree_ops import ArraySpec, ItemSpec, parse_item_spec, tree_index
from .constants import DOUBLE_HASH_SECONDARY_DELTA
from .hash_utils import (
    _compute_unique_mask_from_uint32eds,
    _mix_fingerprint,
    _normalize_batch_mask,
)
from .types import HashIdx, HashTableProbe

_EMPTY_SLOT = 0xFFFFFFFF
_CLAIM_BIT = 0x80000000
_L1_BUCKET_SIZE = 16
_L2_BUCKET_SIZE = 8


def mulhi_u32_xla(a: jax.Array, b: int | jax.Array) -> jax.Array:
    """Exact upper 32 bits of unsigned 32x32->64 product using pure uint32 ops (x64-safe)."""
    a_u = jnp.asarray(a, dtype=jnp.uint32)
    b_u = jnp.asarray(b, dtype=jnp.uint32)
    mask16 = jnp.uint32(0xFFFF)
    shift16 = jnp.uint32(16)
    a_lo = a_u & mask16
    a_hi = a_u >> shift16
    b_lo = b_u & mask16
    b_hi = b_u >> shift16
    p0 = a_lo * b_lo
    p1 = a_lo * b_hi
    p2 = a_hi * b_lo
    p3 = a_hi * b_hi
    mid = (p0 >> shift16) + (p1 & mask16) + (p2 & mask16)
    return p3 + (p1 >> shift16) + (p2 >> shift16) + (mid >> shift16)


class IcebergResolvedSlots(NamedTuple):
    """Row-aligned lookup results for one immutable IcebergHashTable snapshot."""

    b1: jax.Array
    b2a: jax.Array
    b2b: jax.Array
    tag16: jax.Array
    arena_idx: jax.Array
    found: jax.Array

    @classmethod
    def default(cls, shape: tuple[int, ...] = ()) -> "IcebergResolvedSlots":
        z32 = jnp.zeros(shape, dtype=SIZE_DTYPE)
        return cls(
            b1=z32,
            b2a=z32,
            b2b=z32,
            tag16=jnp.zeros(shape, dtype=jnp.uint16),
            arena_idx=z32,
            found=jnp.zeros(shape, dtype=jnp.bool_),
        )


def _iceberg_hash_from_u32(
    uint32ed: jax.Array,
    seed: int,
    num_l1_buckets: int,
    num_l2_buckets: int,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    seed_u32 = jnp.asarray(seed, dtype=jnp.uint32)
    sec_seed = jnp.bitwise_xor(seed_u32, DOUBLE_HASH_SECONDARY_DELTA)
    h1, h2 = hash_fast_uint32ed_batched_dual(uint32ed, seed_u32, sec_seed)
    h3 = _mix_fingerprint(h1, h2, jnp.uint32(uint32ed.shape[1]))
    b1 = mulhi_u32_xla(h1, num_l1_buckets)
    b2a = mulhi_u32_xla(h2, num_l2_buckets)
    b2b = mulhi_u32_xla(h3, num_l2_buckets)
    raw_tag = (h3 >> jnp.uint32(16)).astype(jnp.uint16)
    tag16 = jnp.where(raw_tag == jnp.uint16(0), jnp.uint16(1), raw_tag)
    return b1, b2a, b2b, tag16, h3


def _iceberg_hash_single(
    key: Any,
    seed: int,
    num_l1_buckets: int,
    num_l2_buckets: int,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    u32 = tree_to_uint32(key)
    seed_u32 = jnp.asarray(seed, dtype=jnp.uint32)
    sec_seed = jnp.bitwise_xor(seed_u32, DOUBLE_HASH_SECONDARY_DELTA)
    h1 = hash_fast_uint32ed(u32, seed_u32)
    h2 = hash_fast_uint32ed(u32, sec_seed)
    h3 = _mix_fingerprint(h1, h2, jnp.uint32(u32.size))
    b1 = mulhi_u32_xla(h1, num_l1_buckets)
    b2a = mulhi_u32_xla(h2, num_l2_buckets)
    b2b = mulhi_u32_xla(h3, num_l2_buckets)
    raw_tag = (h3 >> jnp.uint32(16)).astype(jnp.uint16)
    tag16 = jnp.where(raw_tag == jnp.uint16(0), jnp.uint16(1), raw_tag)
    return b1, b2a, b2b, tag16


def _slot_matches_single(storage: Any, slot: jax.Array, key: Any) -> jax.Array:
    matches = jax.tree.map(lambda buf, q: jnp.all(buf[slot] == q), storage, key)
    return jax.tree.reduce(jnp.logical_and, matches)


def _match_bucket_candidates_xla(
    table_tree: Any,
    inputs: Any,
    tag_matches: jax.Array,
    slot_ids_mat: jax.Array,
    active: jax.Array,
    arena_cap: int,
) -> tuple[jax.Array, jax.Array]:
    """Verify arena keys for rows with >=1 tag match in a (B, K) candidate matrix."""
    width = tag_matches.shape[1]
    k_offs = jnp.arange(width, dtype=SIZE_DTYPE)
    has_any = jnp.any(tag_matches, axis=1) & active
    first_k = jnp.argmax(tag_matches, axis=1).astype(SIZE_DTYPE)
    row_idx = jnp.arange(active.shape[0], dtype=SIZE_DTYPE)
    cand_aid = slot_ids_mat[row_idx, first_k]
    safe_aid = jnp.where(has_any, cand_aid, SIZE_DTYPE(arena_cap))

    found = has_any & jax.vmap(lambda a, inp: _slot_matches_single(table_tree, a, inp))(
        safe_aid, inputs
    )
    out_aid = jnp.where(found, safe_aid, SIZE_DTYPE(arena_cap))

    # Rare 16-bit tag collision in the same bucket (p ~ 0.024%): step remaining matching lanes.
    # Include an explicit step bound in the condition so batch_size==1 never emits a zero-thunk
    # WhileCmd condition (which XLA:GPU +WHILE command buffers miscompile).
    rem_matches = tag_matches & (k_offs[None, :] > first_k[:, None])
    retry = has_any & ~found & jnp.any(rem_matches, axis=1)

    def _cond(carry):
        return jnp.logical_and(carry[4] < SIZE_DTYPE(width), jnp.any(carry[2]))

    def _body(carry):
        fnd, aid, rty, rmat, step = carry
        fk = jnp.argmax(rmat, axis=1).astype(SIZE_DTYPE)
        ca = slot_ids_mat[row_idx, fk]
        sa = jnp.where(rty, ca, SIZE_DTYPE(arena_cap))
        hit = rty & jax.vmap(lambda a, inp: _slot_matches_single(table_tree, a, inp))(sa, inputs)
        new_fnd = fnd | hit
        new_aid = jnp.where(hit, sa, aid)
        next_rmat = rmat & (k_offs[None, :] > fk[:, None])
        next_rty = rty & ~hit & jnp.any(next_rmat, axis=1)
        return new_fnd, new_aid, next_rty, next_rmat, step + SIZE_DTYPE(1)

    found, out_aid, _, _, _ = jax.lax.while_loop(
        _cond, _body, (found, out_aid, retry, rem_matches, SIZE_DTYPE(0))
    )
    return out_aid, found


def _iceberg_probe_xla(
    table: "IcebergHashTable",
    inputs: Any,
    b1: jax.Array,
    b2a: jax.Array,
    b2b: jax.Array,
    tag16: jax.Array,
    active: jax.Array,
) -> tuple[jax.Array, jax.Array]:
    """Portable pure-XLA 2-tier Iceberg lookup (zero while_loop on normal non-spill path)."""
    arena_cap = int(table.capacity)
    offs16 = jnp.arange(_L1_BUCKET_SIZE, dtype=SIZE_DTYPE)
    offs8 = jnp.arange(_L2_BUCKET_SIZE, dtype=SIZE_DTYPE)

    # Stage 1: Static L1 16-slot check
    l1_flat = b1[:, None] * SIZE_DTYPE(_L1_BUCKET_SIZE) + offs16[None, :]
    l1_t = table.l1_tags[l1_flat]
    l1_s = table.l1_slots[l1_flat]
    l1_hit_mat = (l1_t == tag16[:, None]) & active[:, None]
    out_aid, found = _match_bucket_candidates_xla(
        table.table, inputs, l1_hit_mat, l1_s, active, arena_cap
    )

    # Stage 2: Morton 4-way Bloom-OTA gated L2 Power-of-Two-Choices check
    ota_pos = (b1 << SIZE_DTYPE(2)) | (tag16.astype(SIZE_DTYPE) & SIZE_DTYPE(3))
    need_l2 = active & ~found & (table.l1_ota[ota_pos] != jnp.uint8(0))

    l2a_flat = b2a[:, None] * SIZE_DTYPE(_L2_BUCKET_SIZE) + offs8[None, :]
    l2b_flat = b2b[:, None] * SIZE_DTYPE(_L2_BUCKET_SIZE) + offs8[None, :]
    l2_flat = jnp.concatenate([l2a_flat, l2b_flat], axis=1)
    l2_t = table.l2_tags[l2_flat]
    l2_s = table.l2_slots[l2_flat]
    l2_hit_mat = (l2_t == tag16[:, None]) & need_l2[:, None]
    l2_aid, l2_found = _match_bucket_candidates_xla(
        table.table, inputs, l2_hit_mat, l2_s, need_l2, arena_cap
    )
    found = found | l2_found
    out_aid = jnp.where(l2_found, l2_aid, out_aid)

    # Stage 3: Rare >88% LF linear L2 spill (flat single while_loop — zero nested while_loops for CUDA Graph +WHILE safety!)
    max_spill = int(table.max_l2_spill)
    if max_spill > 0:
        need_spill = need_l2 & ~found & (table.l2_ota[b2a] != jnp.uint8(0))
        num_l2 = SIZE_DTYPE(table.num_l2_buckets)

        def _maybe_eq(flag: jax.Array, aid: jax.Array, inp: Any) -> jax.Array:
            return jax.lax.cond(
                flag,
                lambda: _slot_matches_single(table.table, aid, inp),
                lambda: jnp.bool_(False),
            )

        def _sp_cond(carry):
            k_v, _, _, sp_act = carry
            return jnp.logical_and(k_v <= SIZE_DTYPE(max_spill), jnp.any(sp_act))

        def _sp_body(carry):
            k_v, fnd, aid, sp_act = carry
            raw_b = b2a + k_v
            sp_b = jnp.where(raw_b >= num_l2, raw_b - num_l2, raw_b)
            sp_flat = sp_b[:, None] * SIZE_DTYPE(_L2_BUCKET_SIZE) + offs8[None, :]
            sp_t = table.l2_tags[sp_flat]
            sp_s = table.l2_slots[sp_flat]
            # Check all 8 slots directly without a nested while_loop
            s_fnd = jnp.zeros_like(fnd)
            s_aid = jnp.full_like(aid, SIZE_DTYPE(arena_cap))
            for s_i in range(_L2_BUCKET_SIZE):
                cand_flag = sp_act & ~s_fnd & (sp_t[:, s_i] == tag16)
                cand_a = jnp.where(cand_flag, sp_s[:, s_i], SIZE_DTYPE(arena_cap))
                hit = jax.vmap(_maybe_eq)(cand_flag, cand_a, inputs)
                s_fnd = s_fnd | hit
                s_aid = jnp.where(hit, cand_a, s_aid)
            new_fnd = fnd | s_fnd
            new_aid = jnp.where(s_fnd, s_aid, aid)
            return k_v + SIZE_DTYPE(1), new_fnd, new_aid, sp_act & ~s_fnd

        _, found, out_aid, _ = jax.lax.while_loop(
            _sp_cond, _sp_body, (SIZE_DTYPE(1), found, out_aid, need_spill)
        )

    out_aid = jnp.where(active, out_aid, SIZE_DTYPE(0))
    return out_aid, found & active


def _iceberg_probe(
    table: "IcebergHashTable",
    inputs: Any,
    b1: jax.Array,
    b2a: jax.Array,
    b2b: jax.Array,
    tag16: jax.Array,
    active: jax.Array,
) -> tuple[jax.Array, jax.Array]:
    mode = os.environ.get("XTRUCTURE_ICEBERG_BACKEND", "mosaic")
    if mode == "mosaic":
        from ._mosaic_iceberg import can_use_mosaic_iceberg, iceberg_probe_mosaic_cg

        if can_use_mosaic_iceberg(table, inputs):
            acap = int(table.capacity)
            nl2 = int(table.num_l2_buckets)
            msp = int(table.max_l2_spill)

            def _cuda_p(l1t, l1s, l1o, l2t, l2s, l2o, t_tree, q_tree, qb1, qb2a, qb2b, qt, qa):
                return iceberg_probe_mosaic_cg(
                    l1t,
                    l1s,
                    l1o,
                    l2t,
                    l2s,
                    l2o,
                    t_tree,
                    q_tree,
                    qb1,
                    qb2a,
                    qb2b,
                    qt,
                    qa,
                    arena_cap=acap,
                    num_l2_buckets=nl2,
                    max_l2_spill=msp,
                )

            def _xla_p(l1t, l1s, l1o, l2t, l2s, l2o, t_tree, q_tree, qb1, qb2a, qb2b, qt, qa):
                t_local = replace(
                    table,
                    l1_tags=l1t,
                    l1_slots=l1s,
                    l1_ota=l1o,
                    l2_tags=l2t,
                    l2_slots=l2s,
                    l2_ota=l2o,
                    table=t_tree,
                )
                return _iceberg_probe_xla(t_local, q_tree, qb1, qb2a, qb2b, qt, qa)

            return jax.lax.platform_dependent(
                table.l1_tags,
                table.l1_slots,
                table.l1_ota,
                table.l2_tags,
                table.l2_slots,
                table.l2_ota,
                table.table,
                inputs,
                b1,
                b2a,
                b2b,
                tag16,
                active,
                cuda=_cuda_p,
                default=_xla_p,
            )

    return _iceberg_probe_xla(table, inputs, b1, b2a, b2b, tag16, active)


def _iceberg_insert_xla(
    table: "IcebergHashTable",
    inputs: Any,
    b1: jax.Array,
    b2a: jax.Array,
    b2b: jax.Array,
    tag16: jax.Array,
    updatable: jax.Array,
) -> tuple["IcebergHashTable", jax.Array, jax.Array]:
    """Portable pure-XLA zero-sort deterministic in-place scatter-min claim placement (HT-2)."""
    batch_size = b1.shape[0]
    arena_cap = int(table.capacity)
    l1_total = int(table.num_l1_buckets) * _L1_BUCKET_SIZE
    l2_total = int(table.num_l2_buckets) * _L2_BUCKET_SIZE
    empty_u32 = SIZE_DTYPE(_EMPTY_SLOT)
    tokens = SIZE_DTYPE(_CLAIM_BIT) | jnp.arange(batch_size, dtype=SIZE_DTYPE)
    offs16 = jnp.arange(_L1_BUCKET_SIZE, dtype=SIZE_DTYPE)
    offs8 = jnp.arange(_L2_BUCKET_SIZE, dtype=SIZE_DTYPE)

    l1_slots = table.l1_slots
    l2_slots = table.l2_slots
    pending = updatable
    claimed_l1 = jnp.zeros((batch_size,), dtype=jnp.bool_)
    claimed_l2 = jnp.zeros((batch_size,), dtype=jnp.bool_)
    claimed_spill = jnp.zeros((batch_size,), dtype=jnp.bool_)
    claimed_pos = jnp.zeros((batch_size,), dtype=SIZE_DTYPE)

    # --- Phase 1A: L1 in-place scatter-min claim rounds (3 static unrolled + rare tail loop) ---
    def _l1_round(carry):
        s_buf, pend, c_l1, c_pos = carry
        l1_flat = b1[:, None] * SIZE_DTYPE(_L1_BUCKET_SIZE) + offs16[None, :]
        cur = s_buf[l1_flat]
        is_emp = cur == empty_u32
        has_emp = jnp.any(is_emp, axis=1) & pend
        first_emp = jnp.argmax(is_emp, axis=1).astype(SIZE_DTYPE)
        target = b1 * SIZE_DTYPE(_L1_BUCKET_SIZE) + first_emp
        safe_tgt = jnp.where(has_emp, target, SIZE_DTYPE(l1_total))
        s_buf = s_buf.at[safe_tgt].min(tokens, mode="drop")
        read_back = s_buf[jnp.where(has_emp, target, SIZE_DTYPE(0))]
        won = has_emp & (read_back == tokens)
        c_l1 = c_l1 | won
        c_pos = jnp.where(won, target, c_pos)
        pend = pend & ~won
        return s_buf, pend, c_l1, c_pos

    carry_l1 = (l1_slots, pending, claimed_l1, claimed_pos)
    for _ in range(3):
        carry_l1 = _l1_round(carry_l1)

    def _l1_more(carry):
        s_buf, pend, _, _ = carry
        l1_flat = b1[:, None] * SIZE_DTYPE(_L1_BUCKET_SIZE) + offs16[None, :]
        return jnp.any(pend & jnp.any(s_buf[l1_flat] == empty_u32, axis=1))

    l1_slots, pending, claimed_l1, claimed_pos = jax.lax.while_loop(_l1_more, _l1_round, carry_l1)

    # --- Phase 1B: L2 Power-of-Two-Choices scatter-min claim (only L1-overflowed rows) ---
    def _l2_p2c_step(carry):
        s_buf, pend, c_l2, c_pos = carry
        f_a = b2a[:, None] * SIZE_DTYPE(_L2_BUCKET_SIZE) + offs8[None, :]
        f_b = b2b[:, None] * SIZE_DTYPE(_L2_BUCKET_SIZE) + offs8[None, :]
        emp_a = s_buf[f_a] == empty_u32
        emp_b = s_buf[f_b] == empty_u32
        cnt_a = jnp.sum(emp_a, axis=1, dtype=SIZE_DTYPE)
        cnt_b = jnp.sum(emp_b, axis=1, dtype=SIZE_DTYPE)
        use_b = cnt_b > cnt_a
        chosen_b = jnp.where(use_b, b2b, b2a)
        chosen_emp = jnp.where(use_b[:, None], emp_b, emp_a)
        has_emp = ((cnt_a + cnt_b) > SIZE_DTYPE(0)) & pend
        first_emp = jnp.argmax(chosen_emp, axis=1).astype(SIZE_DTYPE)
        target = chosen_b * SIZE_DTYPE(_L2_BUCKET_SIZE) + first_emp
        safe_tgt = jnp.where(has_emp, target, SIZE_DTYPE(l2_total))
        s_buf = s_buf.at[safe_tgt].min(tokens, mode="drop")
        read_back = s_buf[jnp.where(has_emp, target, SIZE_DTYPE(0))]
        won = has_emp & (read_back == tokens)
        c_l2 = c_l2 | won
        c_pos = jnp.where(won, target, c_pos)
        pend = pend & ~won
        return s_buf, pend, c_l2, c_pos

    def _l2_p2c_more(carry):
        s_buf, pend, _, _ = carry
        f_a = b2a[:, None] * SIZE_DTYPE(_L2_BUCKET_SIZE) + offs8[None, :]
        f_b = b2b[:, None] * SIZE_DTYPE(_L2_BUCKET_SIZE) + offs8[None, :]
        any_emp = jnp.any(s_buf[f_a] == empty_u32, axis=1) | jnp.any(
            s_buf[f_b] == empty_u32, axis=1
        )
        return jnp.any(pend & any_emp)

    l2_slots, pending, claimed_l2, claimed_pos = jax.lax.while_loop(
        _l2_p2c_more, _l2_p2c_step, (l2_slots, pending, claimed_l2, claimed_pos)
    )

    # --- Phase 1C: Rare >88% LF linear L2 spill (flat single while_loop for CUDA Graph +WHILE safety) ---
    max_spill = int(table.max_l2_spill)
    if max_spill > 0:
        num_l2 = SIZE_DTYPE(table.num_l2_buckets)

        def _sp_cond(carry):
            k_v, _, pend, _, _, _ = carry
            return jnp.logical_and(k_v <= SIZE_DTYPE(max_spill), jnp.any(pend))

        def _sp_body(carry):
            k_v, s_buf, pend, c_l2, c_sp, c_pos = carry
            raw_b = b2a + k_v
            sp_b = jnp.where(raw_b >= num_l2, raw_b - num_l2, raw_b)
            f_sp = sp_b[:, None] * SIZE_DTYPE(_L2_BUCKET_SIZE) + offs8[None, :]
            emp = s_buf[f_sp] == empty_u32
            has_e = jnp.any(emp, axis=1) & pend
            fe = jnp.argmax(emp, axis=1).astype(SIZE_DTYPE)
            tgt = sp_b * SIZE_DTYPE(_L2_BUCKET_SIZE) + fe
            s_buf = s_buf.at[jnp.where(has_e, tgt, SIZE_DTYPE(l2_total))].min(tokens, mode="drop")
            won = has_e & (s_buf[jnp.where(has_e, tgt, SIZE_DTYPE(0))] == tokens)
            next_pend = pend & ~won
            # Stay on k_v if any still-pending row still sees empty slots in sp_b, else advance k_v
            still_has_e = jnp.any(next_pend & jnp.any(s_buf[f_sp] == empty_u32, axis=1))
            next_k = jnp.where(still_has_e, k_v, k_v + SIZE_DTYPE(1))
            return next_k, s_buf, next_pend, c_l2 | won, c_sp | won, jnp.where(won, tgt, c_pos)

        _, l2_slots, pending, claimed_l2, claimed_spill, claimed_pos = jax.lax.while_loop(
            _sp_cond,
            _sp_body,
            (SIZE_DTYPE(1), l2_slots, pending, claimed_l2, claimed_spill, claimed_pos),
        )

    # --- Phase 2: Assign contiguous Dense Arena IDs and commit cleanly ---
    claimed_any = claimed_l1 | claimed_l2
    new_id = table.size + jnp.cumsum(claimed_any, dtype=SIZE_DTYPE) - SIZE_DTYPE(1)
    inserted = claimed_any & (new_id < SIZE_DTYPE(arena_cap))

    # Overwrite temporary claim tokens with final arena_id (or restore EMPTY if arena full!)
    final_slot_val = jnp.where(inserted, new_id, empty_u32)
    l1_slots = l1_slots.at[jnp.where(claimed_l1, claimed_pos, SIZE_DTYPE(l1_total))].set(
        final_slot_val, mode="drop", unique_indices=True
    )
    l2_slots = l2_slots.at[jnp.where(claimed_l2, claimed_pos, SIZE_DTYPE(l2_total))].set(
        final_slot_val, mode="drop", unique_indices=True
    )

    ins_l1 = claimed_l1 & inserted
    ins_l2 = claimed_l2 & inserted
    l1_tags = table.l1_tags.at[jnp.where(ins_l1, claimed_pos, SIZE_DTYPE(l1_total))].set(
        tag16, mode="drop", unique_indices=True
    )
    l2_tags = table.l2_tags.at[jnp.where(ins_l2, claimed_pos, SIZE_DTYPE(l2_total))].set(
        tag16, mode="drop", unique_indices=True
    )

    # Update monotonic 4-way Bloom-OTA & L2 spill OTA
    ota_oob = SIZE_DTYPE(table.l1_ota.shape[0])
    ota_pos = (b1 << SIZE_DTYPE(2)) | (tag16.astype(SIZE_DTYPE) & SIZE_DTYPE(3))
    l1_ota = table.l1_ota.at[jnp.where(ins_l2, ota_pos, ota_oob)].max(jnp.uint8(1), mode="drop")
    l2_ota = table.l2_ota.at[
        jnp.where(claimed_spill & inserted, b2a, SIZE_DTYPE(table.num_l2_buckets))
    ].max(jnp.uint8(1), mode="drop")

    # Sequential coalesced Arena key write (unique_indices=True!)
    arena_dst = jnp.where(inserted, new_id, SIZE_DTYPE(arena_cap + 1))
    new_table_tree = jax.tree.map(
        lambda buf, vals: buf.at[arena_dst].set(vals, mode="drop", unique_indices=True),
        table.table,
        inputs,
    )
    new_size = table.size + jnp.sum(inserted, dtype=SIZE_DTYPE)
    updated = replace(
        table,
        size=new_size,
        table=new_table_tree,
        l1_tags=l1_tags,
        l1_slots=l1_slots,
        l1_ota=l1_ota,
        l2_tags=l2_tags,
        l2_slots=l2_slots,
        l2_ota=l2_ota,
    )
    out_idx = jnp.where(inserted, new_id, SIZE_DTYPE(arena_cap))
    return updated, out_idx, inserted


def _iceberg_insert_commit(
    table: "IcebergHashTable",
    inputs: Any,
    b1: jax.Array,
    b2a: jax.Array,
    b2b: jax.Array,
    tag16: jax.Array,
    updatable: jax.Array,
) -> tuple["IcebergHashTable", jax.Array, jax.Array]:
    mode = os.environ.get(
        "XTRUCTURE_ICEBERG_INSERT_BACKEND",
        os.environ.get("XTRUCTURE_ICEBERG_BACKEND", "mosaic"),
    )
    if mode == "mosaic":
        from ._mosaic_iceberg import can_use_mosaic_iceberg, iceberg_insert_mosaic

        if can_use_mosaic_iceberg(table, inputs):
            acap = int(table.capacity)
            nl2 = int(table.num_l2_buckets)
            msp = int(table.max_l2_spill)

            def _cuda_i(l1t, l1s, l1o, l2t, l2s, l2o, sz, t_tree, q_tree, qb1, qb2a, qb2b, qt, qu):
                return iceberg_insert_mosaic(
                    l1t,
                    l1s,
                    l1o,
                    l2t,
                    l2s,
                    l2o,
                    sz,
                    t_tree,
                    q_tree,
                    qb1,
                    qb2a,
                    qb2b,
                    qt,
                    qu,
                    arena_cap=acap,
                    num_l2_buckets=nl2,
                    max_l2_spill=msp,
                )

            def _xla_i(l1t, l1s, l1o, l2t, l2s, l2o, sz, t_tree, q_tree, qb1, qb2a, qb2b, qt, qu):
                t_loc = replace(
                    table,
                    l1_tags=l1t,
                    l1_slots=l1s,
                    l1_ota=l1o,
                    l2_tags=l2t,
                    l2_slots=l2s,
                    l2_ota=l2o,
                    size=sz,
                    table=t_tree,
                )
                upd_t, oidx, oins = _iceberg_insert_xla(t_loc, q_tree, qb1, qb2a, qb2b, qt, qu)
                return (
                    upd_t.l1_tags,
                    upd_t.l1_slots,
                    upd_t.l1_ota,
                    upd_t.l2_tags,
                    upd_t.l2_slots,
                    upd_t.l2_ota,
                    upd_t.size,
                    upd_t.table,
                    oidx,
                    oins,
                )

            (
                n_l1t,
                n_l1s,
                n_l1o,
                n_l2t,
                n_l2s,
                n_l2o,
                n_sz,
                n_tree,
                out_idx,
                inserted,
            ) = jax.lax.platform_dependent(
                table.l1_tags,
                table.l1_slots,
                table.l1_ota,
                table.l2_tags,
                table.l2_slots,
                table.l2_ota,
                table.size,
                table.table,
                inputs,
                b1,
                b2a,
                b2b,
                tag16,
                updatable,
                cuda=_cuda_i,
                default=_xla_i,
            )
            return (
                replace(
                    table,
                    l1_tags=n_l1t,
                    l1_slots=n_l1s,
                    l1_ota=n_l1o,
                    l2_tags=n_l2t,
                    l2_slots=n_l2s,
                    l2_ota=n_l2o,
                    size=n_sz,
                    table=n_tree,
                ),
                out_idx,
                inserted,
            )

    return _iceberg_insert_xla(table, inputs, b1, b2a, b2b, tag16, updatable)


@partial(jax.jit, static_argnums=(0, 1, 2, 3))
def _iceberg_build_jit(
    key_spec: ItemSpec,
    seed: int,
    capacity: int,
    index_factor: float,
) -> "IcebergHashTable":
    dtypes = []
    for spec in key_spec.leaves:
        if isinstance(spec, ArraySpec):
            dtypes.append(spec.dtype)
        else:
            dtypes.extend(jnp.dtype(leaf.declared_dtype) for leaf in get_type_layout(spec).leaves)
    if not dtypes:
        raise ValueError("IcebergHashTable.build requires at least one array leaf.")
    for dtype in dtypes:
        validate_hash_dtype(dtype)

    total_idx = max(32, int(math.ceil(capacity * index_factor)))
    num_l1 = max(1, int(math.ceil(total_idx * 0.85 / _L1_BUCKET_SIZE)))
    num_l2 = max(2, int(math.ceil(total_idx * 0.15 / _L2_BUCKET_SIZE)))
    max_spill = min(num_l2 - 1, 16)

    arena_shape = (capacity + 1,)
    return IcebergHashTable(
        seed=seed,
        capacity=capacity,
        num_l1_buckets=num_l1,
        num_l2_buckets=num_l2,
        max_l2_spill=max_spill,
        size=SIZE_DTYPE(0),
        table=key_spec.allocate(arena_shape),
        l1_tags=jnp.zeros((num_l1 * _L1_BUCKET_SIZE,), dtype=jnp.uint16),
        l1_slots=jnp.full((num_l1 * _L1_BUCKET_SIZE,), SIZE_DTYPE(_EMPTY_SLOT), dtype=SIZE_DTYPE),
        l1_ota=jnp.zeros((num_l1 * 4,), dtype=jnp.uint8),
        l2_tags=jnp.zeros((num_l2 * _L2_BUCKET_SIZE,), dtype=jnp.uint16),
        l2_slots=jnp.full((num_l2 * _L2_BUCKET_SIZE,), SIZE_DTYPE(_EMPTY_SLOT), dtype=SIZE_DTYPE),
        l2_ota=jnp.zeros((num_l2,), dtype=jnp.uint8),
        key_spec=key_spec,
        _requires_x64=any(dtype.itemsize == 8 for dtype in dtypes),
    )


@base_dataclass(
    frozen=True,
    static_fields=(
        "seed",
        "capacity",
        "num_l1_buckets",
        "num_l2_buckets",
        "max_l2_spill",
        "key_spec",
        "_requires_x64",
    ),
)
class IcebergHashTable:
    """Dense Key Arena + 2-Tier Bounded Iceberg Index hash table (drop-in API)."""

    seed: int
    capacity: int
    num_l1_buckets: int
    num_l2_buckets: int
    max_l2_spill: int
    size: jax.Array
    table: Any
    l1_tags: jax.Array
    l1_slots: jax.Array
    l1_ota: jax.Array
    l2_tags: jax.Array
    l2_slots: jax.Array
    l2_ota: jax.Array
    key_spec: ItemSpec
    _requires_x64: bool

    @property
    def shape(self) -> tuple[int, ...]:
        """Dense arena slot geometry ``(capacity + 1,)``, last slot is padding sentinel."""
        return (self.capacity + 1,)

    @property
    def bucket_size(self) -> int:
        """Primary L1 bucket width."""
        return _L1_BUCKET_SIZE

    @staticmethod
    def build(
        dataclass: Any,
        seed: int,
        capacity: int,
        bucket_size: int = 16,
        hash_size_multiplier: int = 1,
        max_probes: int | None = None,
        *,
        index_factor: float = 1.25,
    ) -> "IcebergHashTable":
        del bucket_size, max_probes
        eff_factor = (
            float(index_factor) if hash_size_multiplier <= 1 else float(hash_size_multiplier)
        )
        key_spec = parse_item_spec(dataclass, op_name="IcebergHashTable.build")
        return _iceberg_build_jit(key_spec, seed, capacity, eff_factor)

    def _check_keys(self, keys: Any, *, batched: bool) -> tuple[int, ...]:
        if self._requires_x64 and not jax.config.x64_enabled:
            raise TypeError("IcebergHashTable with 64-bit keys requires JAX x64 mode during use.")
        shape = self.key_spec.batch_shape_for(keys, op_name="IcebergHashTable")
        if len(shape) != int(batched):
            expected = "a 1D batch" if batched else "a single item"
            raise ValueError(f"IcebergHashTable expects {expected}, got batch shape {shape}")
        return shape

    def lookup(self, input: Any) -> tuple[HashIdx, jax.Array]:
        self._check_keys(input, batched=False)
        return _iceberg_lookup_single_jit(self, input)

    def insert(self, input: Any) -> tuple["IcebergHashTable", jax.Array, HashIdx]:
        self._check_keys(input, batched=False)
        return _iceberg_insert_single_jit(self, input)

    def lookup_parallel(
        self,
        inputs: Any,
        filled: chex.Array | bool | None = True,
        probe: HashTableProbe | None = None,
        *,
        assume_unique: bool = False,
    ) -> tuple[HashIdx, jax.Array]:
        del probe
        shape = self._check_keys(inputs, batched=True)
        disabled, mask = _normalize_batch_mask(filled, shape)
        if shape[0] == 0 or disabled:
            return (
                HashIdx(index=jnp.zeros(shape, dtype=SIZE_DTYPE)),
                jnp.zeros(shape, dtype=jnp.bool_),
            )
        return _iceberg_lookup_parallel_jit(self, inputs, mask, assume_unique)

    def resolve_parallel(
        self, inputs: Any, filled: jax.Array
    ) -> tuple[HashIdx, jax.Array, IcebergResolvedSlots]:
        shape = self._check_keys(inputs, batched=True)
        if shape[0] == 0:
            return (
                HashIdx(index=jnp.zeros(shape, dtype=SIZE_DTYPE)),
                jnp.zeros(shape, dtype=jnp.bool_),
                IcebergResolvedSlots.default(shape),
            )
        return _iceberg_resolve_parallel_jit(self, inputs, filled)

    def parallel_insert_resolved(
        self, inputs: Any, slots: IcebergResolvedSlots, filled: jax.Array
    ) -> tuple["IcebergHashTable", jax.Array, jax.Array, HashIdx]:
        shape = self._check_keys(inputs, batched=True)
        if shape[0] == 0:
            empty = jnp.zeros(shape, dtype=jnp.bool_)
            return self, empty, empty, HashIdx(index=jnp.zeros(shape, dtype=SIZE_DTYPE))
        return _iceberg_parallel_insert_resolved_jit(self, inputs, slots, filled)

    def parallel_insert(
        self,
        inputs: Any,
        filled: chex.Array | bool | None = None,
        probe: HashTableProbe | None = None,
        *,
        assume_unique: bool = False,
    ) -> tuple["IcebergHashTable", jax.Array, jax.Array, HashIdx]:
        del probe
        shape = self._check_keys(inputs, batched=True)
        disabled, mask = _normalize_batch_mask(filled, shape)
        if shape[0] == 0 or disabled:
            empty = jnp.zeros(shape, dtype=jnp.bool_)
            return self, empty, empty, HashIdx(index=jnp.zeros(shape, dtype=SIZE_DTYPE))
        return _iceberg_parallel_insert_jit(self, inputs, shape, mask, assume_unique)

    def __getitem__(self, idx: HashIdx) -> Any:
        return _iceberg_getitem_jit(self, idx)

    def read_slots(self, slots: Sequence[int] | np.ndarray) -> tuple[Any, ...]:
        ids = np.asarray(slots)
        if ids.ndim != 1 or (ids.size and not np.issubdtype(ids.dtype, np.integer)):
            raise ValueError("Expected a one-dimensional sequence of integer slots")
        if not ids.size:
            return ()
        if ids.min() < 0 or ids.max() >= self.shape[0]:
            raise IndexError(f"Slots must be in [0, {self.shape[0]}), got {ids.tolist()}")
        if ids.size == 1:
            return (self[HashIdx(index=SIZE_DTYPE(ids[0]))],)
        width = 8
        result = []
        for start in range(0, ids.size, width):
            block = ids[start : start + width]
            padded = np.zeros(width, dtype=np.uint32)
            padded[: block.size] = block
            result.extend(_iceberg_read_slot_block(self, padded)[: block.size])
        return tuple(result)


@jax.jit
def _iceberg_lookup_single_jit(table: IcebergHashTable, input: Any) -> tuple[HashIdx, jax.Array]:
    """Loop-free scalar single-item lookup (avoids batch=1 zero-thunk kWhile under +WHILE CB)."""
    arena_cap = int(table.capacity)
    empty_u32 = SIZE_DTYPE(_EMPTY_SLOT)
    b1, b2a, b2b, tag16 = _iceberg_hash_single(
        input, table.seed, table.num_l1_buckets, table.num_l2_buckets
    )
    offs16 = jnp.arange(_L1_BUCKET_SIZE, dtype=SIZE_DTYPE)
    offs8 = jnp.arange(_L2_BUCKET_SIZE, dtype=SIZE_DTYPE)

    def _check_slots(tags_vec: jax.Array, slots_vec: jax.Array) -> tuple[jax.Array, jax.Array]:
        cand = (tags_vec == tag16) & (slots_vec != empty_u32)
        safe_s = jnp.where(cand, slots_vec, SIZE_DTYPE(arena_cap))
        eqs = cand & jax.vmap(lambda s: _slot_matches_single(table.table, s, input))(safe_s)
        hit = jnp.any(eqs)
        pos = jnp.argmax(eqs).astype(SIZE_DTYPE)
        return jnp.where(hit, slots_vec[pos], SIZE_DTYPE(arena_cap)), hit

    # Stage 1: L1 16-slot check
    l1_flat = b1 * SIZE_DTYPE(_L1_BUCKET_SIZE) + offs16
    aid, found = _check_slots(table.l1_tags[l1_flat], table.l1_slots[l1_flat])

    # Stage 2: L2 16-slot P2C check gated by Morton Bloom-OTA
    ota_pos = (b1 << SIZE_DTYPE(2)) | (tag16.astype(SIZE_DTYPE) & SIZE_DTYPE(3))
    need_l2 = (~found) & (table.l1_ota[ota_pos] != jnp.uint8(0))

    def _probe_l2(_: Any) -> tuple[jax.Array, jax.Array]:
        f2 = jnp.concatenate(
            [b2a * SIZE_DTYPE(_L2_BUCKET_SIZE) + offs8, b2b * SIZE_DTYPE(_L2_BUCKET_SIZE) + offs8]
        )
        a2, fnd2 = _check_slots(table.l2_tags[f2], table.l2_slots[f2])
        max_spill = int(table.max_l2_spill)
        if max_spill <= 0:
            return a2, fnd2
        need_sp = (~fnd2) & (table.l2_ota[b2a] != jnp.uint8(0))
        num_l2 = SIZE_DTYPE(table.num_l2_buckets)

        def _spill_search(_: Any) -> tuple[jax.Array, jax.Array]:
            def _step(k: jax.Array, carry: tuple[jax.Array, jax.Array]):
                cur_a, cur_f = carry
                raw_b = b2a + k
                sp_b = jnp.where(raw_b >= num_l2, raw_b - num_l2, raw_b)
                fsp = sp_b * SIZE_DTYPE(_L2_BUCKET_SIZE) + offs8
                sa, sf = _check_slots(table.l2_tags[fsp], table.l2_slots[fsp])
                take = (~cur_f) & sf
                return jnp.where(take, sa, cur_a), cur_f | sf

            return jax.lax.fori_loop(SIZE_DTYPE(1), SIZE_DTYPE(max_spill + 1), _step, (a2, fnd2))

        return jax.lax.cond(need_sp, _spill_search, lambda _: (a2, fnd2), None)

    aid, found = jax.lax.cond(need_l2, _probe_l2, lambda _: (aid, found), None)
    return HashIdx(index=aid), found


@jax.jit
def _iceberg_insert_single_jit(
    table: IcebergHashTable, input: Any
) -> tuple[IcebergHashTable, jax.Array, HashIdx]:
    """Loop-free scalar single-item insert (e.g. start state): zero Mosaic/kWhile overhead."""
    arena_cap = int(table.capacity)
    empty_u32 = SIZE_DTYPE(_EMPTY_SLOT)
    ex_idx, found = _iceberg_lookup_single_jit(table, input)
    can_insert = (~found) & (table.size < SIZE_DTYPE(arena_cap))

    def _do_insert(tbl: IcebergHashTable) -> tuple[IcebergHashTable, jax.Array, HashIdx]:
        b1, b2a, b2b, tag16 = _iceberg_hash_single(
            input, tbl.seed, tbl.num_l1_buckets, tbl.num_l2_buckets
        )
        offs16 = jnp.arange(_L1_BUCKET_SIZE, dtype=SIZE_DTYPE)
        offs8 = jnp.arange(_L2_BUCKET_SIZE, dtype=SIZE_DTYPE)
        l1_total = int(tbl.num_l1_buckets) * _L1_BUCKET_SIZE
        l2_total = int(tbl.num_l2_buckets) * _L2_BUCKET_SIZE

        l1_flat = b1 * SIZE_DTYPE(_L1_BUCKET_SIZE) + offs16
        l1_emp = tbl.l1_slots[l1_flat] == empty_u32
        in_l1 = jnp.any(l1_emp)
        l1_pos = b1 * SIZE_DTYPE(_L1_BUCKET_SIZE) + jnp.argmax(l1_emp).astype(SIZE_DTYPE)

        fa = b2a * SIZE_DTYPE(_L2_BUCKET_SIZE) + offs8
        fb = b2b * SIZE_DTYPE(_L2_BUCKET_SIZE) + offs8
        ea = tbl.l2_slots[fa] == empty_u32
        eb = tbl.l2_slots[fb] == empty_u32
        ca = jnp.sum(ea, dtype=SIZE_DTYPE)
        cb = jnp.sum(eb, dtype=SIZE_DTYPE)
        use_b = cb > ca
        chosen_b = jnp.where(use_b, b2b, b2a)
        chosen_e = jnp.where(use_b, eb, ea)
        in_l2_p2c = (~in_l1) & ((ca + cb) > SIZE_DTYPE(0))
        l2_pos = chosen_b * SIZE_DTYPE(_L2_BUCKET_SIZE) + jnp.argmax(chosen_e).astype(SIZE_DTYPE)
        used_spill = jnp.bool_(False)

        max_spill = int(tbl.max_l2_spill)
        if max_spill > 0:
            need_sp = (~in_l1) & (~in_l2_p2c)
            num_l2 = SIZE_DTYPE(tbl.num_l2_buckets)

            def _find_spill(_: Any) -> tuple[jax.Array, jax.Array]:
                def _step(k: jax.Array, carry: tuple[jax.Array, jax.Array]):
                    got, pos = carry
                    raw_b = b2a + k
                    sp_b = jnp.where(raw_b >= num_l2, raw_b - num_l2, raw_b)
                    fsp = sp_b * SIZE_DTYPE(_L2_BUCKET_SIZE) + offs8
                    esp = tbl.l2_slots[fsp] == empty_u32
                    has_e = (~got) & jnp.any(esp)
                    p_cand = sp_b * SIZE_DTYPE(_L2_BUCKET_SIZE) + jnp.argmax(esp).astype(SIZE_DTYPE)
                    return got | has_e, jnp.where(has_e, p_cand, pos)

                return jax.lax.fori_loop(
                    SIZE_DTYPE(1), SIZE_DTYPE(max_spill + 1), _step, (jnp.bool_(False), l2_pos)
                )

            used_spill, l2_pos = jax.lax.cond(
                need_sp, _find_spill, lambda _: (jnp.bool_(False), l2_pos), None
            )

        in_l2 = in_l2_p2c | used_spill
        placed_ok = in_l1 | in_l2
        new_id = tbl.size

        l1_s = tbl.l1_slots.at[jnp.where(in_l1, l1_pos, SIZE_DTYPE(l1_total))].set(
            new_id, mode="drop"
        )
        l1_t = tbl.l1_tags.at[jnp.where(in_l1, l1_pos, SIZE_DTYPE(l1_total))].set(
            tag16, mode="drop"
        )
        l2_s = tbl.l2_slots.at[jnp.where(in_l2, l2_pos, SIZE_DTYPE(l2_total))].set(
            new_id, mode="drop"
        )
        l2_t = tbl.l2_tags.at[jnp.where(in_l2, l2_pos, SIZE_DTYPE(l2_total))].set(
            tag16, mode="drop"
        )
        ota_pos = (b1 << SIZE_DTYPE(2)) | (tag16.astype(SIZE_DTYPE) & SIZE_DTYPE(3))
        l1_o = tbl.l1_ota.at[jnp.where(in_l2, ota_pos, SIZE_DTYPE(tbl.l1_ota.shape[0]))].set(
            jnp.uint8(1), mode="drop"
        )
        l2_o = tbl.l2_ota.at[jnp.where(used_spill, b2a, SIZE_DTYPE(tbl.num_l2_buckets))].set(
            jnp.uint8(1), mode="drop"
        )
        arena_dst = jnp.where(placed_ok, new_id, SIZE_DTYPE(arena_cap + 1))
        new_tree = jax.tree.map(
            lambda buf, val: buf.at[arena_dst].set(val, mode="drop"), tbl.table, input
        )
        new_tbl = replace(
            tbl,
            size=tbl.size + placed_ok.astype(SIZE_DTYPE),
            table=new_tree,
            l1_tags=l1_t,
            l1_slots=l1_s,
            l1_ota=l1_o,
            l2_tags=l2_t,
            l2_slots=l2_s,
            l2_ota=l2_o,
        )
        out_id = jnp.where(placed_ok, new_id, SIZE_DTYPE(arena_cap))
        return new_tbl, placed_ok, HashIdx(index=out_id)

    return jax.lax.cond(
        can_insert,
        _do_insert,
        lambda tbl: (tbl, jnp.bool_(False), ex_idx),
        table,
    )


@jax.jit
def _iceberg_getitem_jit(table: IcebergHashTable, idx: HashIdx) -> Any:
    return tree_index(table.table, idx.index)


@jax.jit
def _iceberg_read_slot_block(table: IcebergHashTable, slots: jax.Array) -> tuple[Any, ...]:
    return tuple(tree_index(table.table, slot) for slot in slots)


@partial(jax.jit, static_argnames=("assume_unique",))
def _iceberg_lookup_parallel_jit(
    table: IcebergHashTable,
    inputs: Any,
    filled: jax.Array | None,
    assume_unique: bool,
) -> tuple[HashIdx, jax.Array]:
    batch_shape = (jax.tree.leaves(inputs)[0].shape[0],)

    # Ultra-fast 1-kernel fused in-register hash + 32B-sector Iceberg probe for assume_unique=True!
    def _try_fused_lookup(f_mask: jax.Array | None) -> tuple[HashIdx, jax.Array] | None:
        if (
            assume_unique
            and os.environ.get("XTRUCTURE_ICEBERG_BACKEND", "mosaic") == "mosaic"
            and os.environ.get("XTRUCTURE_ICEBERG_FUSED_PROBE", "1") != "0"
        ):
            from ._mosaic_iceberg import (
                can_use_fused_u32_hash,
                can_use_mosaic_iceberg,
                iceberg_fused_probe_mosaic_cg,
            )

            if can_use_mosaic_iceberg(table, inputs) and can_use_fused_u32_hash(inputs):
                act = jnp.ones(batch_shape, dtype=jnp.bool_) if f_mask is None else f_mask
                sd = int(table.seed)
                acap = int(table.capacity)
                nl1 = int(table.num_l1_buckets)
                nl2 = int(table.num_l2_buckets)
                msp = int(table.max_l2_spill)

                def _cuda_fp(l1t, l1s, l1o, l2t, l2s, l2o, t_tree, q_tree, a_m):
                    return iceberg_fused_probe_mosaic_cg(
                        l1t,
                        l1s,
                        l1o,
                        l2t,
                        l2s,
                        l2o,
                        t_tree,
                        q_tree,
                        a_m,
                        seed=sd,
                        arena_cap=acap,
                        num_l1_buckets=nl1,
                        num_l2_buckets=nl2,
                        max_l2_spill=msp,
                        emit_hash_fields=False,
                    )

                def _xla_fp(l1t, l1s, l1o, l2t, l2s, l2o, t_tree, q_tree, a_m):
                    u32 = batched_tree_to_uint32_rows(q_tree)
                    b1, b2a, b2b, tag16, _ = _iceberg_hash_from_u32(u32, sd, nl1, nl2)
                    t_loc = replace(
                        table,
                        l1_tags=l1t,
                        l1_slots=l1s,
                        l1_ota=l1o,
                        l2_tags=l2t,
                        l2_slots=l2s,
                        l2_ota=l2o,
                        table=t_tree,
                    )
                    return _iceberg_probe_xla(t_loc, q_tree, b1, b2a, b2b, tag16, a_m)

                aid, found = jax.lax.platform_dependent(
                    table.l1_tags,
                    table.l1_slots,
                    table.l1_ota,
                    table.l2_tags,
                    table.l2_slots,
                    table.l2_ota,
                    table.table,
                    inputs,
                    act,
                    cuda=_cuda_fp,
                    default=_xla_fp,
                )
                return HashIdx(index=aid), found
        return None

    def _run(f_mask: jax.Array | None):
        fused = _try_fused_lookup(f_mask)
        if fused is not None:
            return fused
        uint32ed = batched_tree_to_uint32_rows(inputs)
        b1, b2a, b2b, tag16, h3 = _iceberg_hash_from_u32(
            uint32ed, table.seed, table.num_l1_buckets, table.num_l2_buckets
        )
        act = jnp.ones(batch_shape, dtype=jnp.bool_) if f_mask is None else f_mask
        rep_idx = None
        if not assume_unique:
            act, rep_idx = _compute_unique_mask_from_uint32eds(uint32ed, act, row_hash=h3)
        aid, found = _iceberg_probe(table, inputs, b1, b2a, b2b, tag16, act)
        if rep_idx is not None:
            aid = aid[rep_idx]
            found = found[rep_idx]
        if f_mask is not None:
            aid = jnp.where(f_mask, aid, SIZE_DTYPE(0))
            found = found & f_mask
        return HashIdx(index=aid), found

    if filled is None:
        return _run(None)
    if filled.ndim == 0:
        return jax.lax.cond(
            filled,
            lambda: _run(None),
            lambda: (
                HashIdx(index=jnp.zeros(batch_shape, dtype=SIZE_DTYPE)),
                jnp.zeros(batch_shape, dtype=jnp.bool_),
            ),
        )
    return _run(filled)


@jax.jit
def _iceberg_resolve_parallel_jit(
    table: IcebergHashTable, inputs: Any, filled: jax.Array
) -> tuple[HashIdx, jax.Array, IcebergResolvedSlots]:
    if (
        os.environ.get("XTRUCTURE_ICEBERG_BACKEND", "mosaic") == "mosaic"
        and os.environ.get("XTRUCTURE_ICEBERG_FUSED_PROBE", "1") != "0"
    ):
        from ._mosaic_iceberg import (
            can_use_fused_u32_hash,
            can_use_mosaic_iceberg,
            iceberg_fused_probe_mosaic_cg,
        )

        if can_use_mosaic_iceberg(table, inputs) and can_use_fused_u32_hash(inputs):
            sd = int(table.seed)
            acap = int(table.capacity)
            nl1 = int(table.num_l1_buckets)
            nl2 = int(table.num_l2_buckets)
            msp = int(table.max_l2_spill)

            def _cuda_res(l1t, l1s, l1o, l2t, l2s, l2o, t_tree, q_tree, a_m):
                return iceberg_fused_probe_mosaic_cg(
                    l1t,
                    l1s,
                    l1o,
                    l2t,
                    l2s,
                    l2o,
                    t_tree,
                    q_tree,
                    a_m,
                    seed=sd,
                    arena_cap=acap,
                    num_l1_buckets=nl1,
                    num_l2_buckets=nl2,
                    max_l2_spill=msp,
                    emit_hash_fields=True,
                )

            def _xla_res(l1t, l1s, l1o, l2t, l2s, l2o, t_tree, q_tree, a_m):
                u32 = batched_tree_to_uint32_rows(q_tree)
                b1, b2a, b2b, tag16, _ = _iceberg_hash_from_u32(u32, sd, nl1, nl2)
                t_loc = replace(
                    table,
                    l1_tags=l1t,
                    l1_slots=l1s,
                    l1_ota=l1o,
                    l2_tags=l2t,
                    l2_slots=l2s,
                    l2_ota=l2o,
                    table=t_tree,
                )
                aid, fnd = _iceberg_probe_xla(t_loc, q_tree, b1, b2a, b2b, tag16, a_m)
                return aid, fnd, b1, b2a, b2b, tag16

            aid, found, b1, b2a, b2b, tag16 = jax.lax.platform_dependent(
                table.l1_tags,
                table.l1_slots,
                table.l1_ota,
                table.l2_tags,
                table.l2_slots,
                table.l2_ota,
                table.table,
                inputs,
                filled,
                cuda=_cuda_res,
                default=_xla_res,
            )
            slots = IcebergResolvedSlots(
                b1=b1, b2a=b2a, b2b=b2b, tag16=tag16, arena_idx=aid, found=found
            )
            return HashIdx(index=aid), found, slots

    uint32ed = batched_tree_to_uint32_rows(inputs)
    b1, b2a, b2b, tag16, _ = _iceberg_hash_from_u32(
        uint32ed, table.seed, table.num_l1_buckets, table.num_l2_buckets
    )
    aid, found = _iceberg_probe(table, inputs, b1, b2a, b2b, tag16, filled)
    slots = IcebergResolvedSlots(b1=b1, b2a=b2a, b2b=b2b, tag16=tag16, arena_idx=aid, found=found)
    return HashIdx(index=jnp.where(filled, aid, SIZE_DTYPE(0))), found, slots


@jax.jit
def _iceberg_parallel_insert_resolved_jit(
    table: IcebergHashTable,
    inputs: Any,
    slots: IcebergResolvedSlots,
    filled: jax.Array,
) -> tuple[IcebergHashTable, jax.Array, jax.Array, HashIdx]:
    updatable = filled & ~slots.found
    updated, new_aid, inserted = _iceberg_insert_commit(
        table, inputs, slots.b1, slots.b2a, slots.b2b, slots.tag16, updatable
    )
    present = filled & (slots.found | inserted)
    placed = jnp.where(slots.found, slots.arena_idx, new_aid)
    out = jnp.where(filled, placed, placed[:1])
    return updated, inserted, present, HashIdx(index=out)


@partial(jax.jit, static_argnames=("batch_shape", "assume_unique"))
def _iceberg_parallel_insert_jit(
    table: IcebergHashTable,
    inputs: Any,
    batch_shape: tuple[int, ...],
    filled: jax.Array | None,
    assume_unique: bool,
) -> tuple[IcebergHashTable, jax.Array, jax.Array, HashIdx]:
    def _run(f_mask: jax.Array):
        if (
            assume_unique
            and os.environ.get("XTRUCTURE_ICEBERG_BACKEND", "mosaic") == "mosaic"
            and os.environ.get("XTRUCTURE_ICEBERG_FUSED_PROBE", "1") != "0"
        ):
            from ._mosaic_iceberg import (
                can_use_fused_u32_hash,
                can_use_mosaic_iceberg,
                iceberg_fused_probe_mosaic_cg,
            )

            if can_use_mosaic_iceberg(table, inputs) and can_use_fused_u32_hash(inputs):
                sd = int(table.seed)
                acap = int(table.capacity)
                nl1 = int(table.num_l1_buckets)
                nl2 = int(table.num_l2_buckets)
                msp = int(table.max_l2_spill)

                def _cuda_fp(l1t, l1s, l1o, l2t, l2s, l2o, t_tree, q_tree, a_m):
                    return iceberg_fused_probe_mosaic_cg(
                        l1t,
                        l1s,
                        l1o,
                        l2t,
                        l2s,
                        l2o,
                        t_tree,
                        q_tree,
                        a_m,
                        seed=sd,
                        arena_cap=acap,
                        num_l1_buckets=nl1,
                        num_l2_buckets=nl2,
                        max_l2_spill=msp,
                        emit_hash_fields=True,
                    )

                def _xla_fp(l1t, l1s, l1o, l2t, l2s, l2o, t_tree, q_tree, a_m):
                    u32 = batched_tree_to_uint32_rows(q_tree)
                    b1_, b2a_, b2b_, tag16_, _ = _iceberg_hash_from_u32(u32, sd, nl1, nl2)
                    t_loc = replace(
                        table,
                        l1_tags=l1t,
                        l1_slots=l1s,
                        l1_ota=l1o,
                        l2_tags=l2t,
                        l2_slots=l2s,
                        l2_ota=l2o,
                        table=t_tree,
                    )
                    aid_, fnd_ = _iceberg_probe_xla(t_loc, q_tree, b1_, b2a_, b2b_, tag16_, a_m)
                    return aid_, fnd_, b1_, b2a_, b2b_, tag16_

                existing_aid, found, b1, b2a, b2b, tag16 = jax.lax.platform_dependent(
                    table.l1_tags,
                    table.l1_slots,
                    table.l1_ota,
                    table.l2_tags,
                    table.l2_slots,
                    table.l2_ota,
                    table.table,
                    inputs,
                    f_mask,
                    cuda=_cuda_fp,
                    default=_xla_fp,
                )
                updatable = f_mask & ~found
                updated, new_aid, inserted = _iceberg_insert_commit(
                    table, inputs, b1, b2a, b2b, tag16, updatable
                )
                present = f_mask & (found | inserted)
                placed = jnp.where(found, existing_aid, new_aid)
                out = jnp.where(f_mask, placed, placed[:1])
                return updated, inserted, present, HashIdx(index=out)

        uint32ed = batched_tree_to_uint32_rows(inputs)
        b1, b2a, b2b, tag16, h3 = _iceberg_hash_from_u32(
            uint32ed, table.seed, table.num_l1_buckets, table.num_l2_buckets
        )
        if assume_unique:
            unique_filled = f_mask
            rep_idx = jnp.where(f_mask, jnp.arange(f_mask.shape[0], dtype=jnp.int32), 0)
        else:
            unique_filled, rep_idx = _compute_unique_mask_from_uint32eds(
                uint32ed, f_mask, row_hash=h3
            )

        existing_aid, found = _iceberg_probe(table, inputs, b1, b2a, b2b, tag16, unique_filled)
        updatable = unique_filled & ~found
        updated, new_aid, inserted = _iceberg_insert_commit(
            table, inputs, b1, b2a, b2b, tag16, updatable
        )
        present = unique_filled & (found | inserted)
        placed = jnp.where(found, existing_aid, new_aid)
        return updated, inserted, present, HashIdx(index=placed[rep_idx])

    if filled is None:
        return _run(jnp.ones(batch_shape, dtype=jnp.bool_))
    if filled.ndim == 0:
        empty = jnp.zeros(batch_shape, dtype=jnp.bool_)
        return jax.lax.cond(
            filled,
            lambda: _run(jnp.ones(batch_shape, dtype=jnp.bool_)),
            lambda: (table, empty, empty, HashIdx(index=jnp.zeros(batch_shape, dtype=SIZE_DTYPE))),
        )
    return _run(filled)
