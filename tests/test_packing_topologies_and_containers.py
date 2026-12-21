"""Contract and differential tests for packing topologies, containers, display, and BGPQ."""

import heapq
from collections import Counter, deque

import chex
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tests.conftest import shrink_failing_prefix
from tests.testdata import HashValueAB, HeapValueABC, PointU32x2
from xtructure import (
    BGPQ,
    FieldDescriptor,
    HashTable,
    Queue,
    ResolvedHashSlots,
    Stack,
    Xtructurable,
)
from xtructure.core import packing
from xtructure.core.display import BatchDisplayOptions


class _UnalignedRow5(Xtructurable):
    # 5-byte row -> forces flat 1D packed store topology.
    tag: FieldDescriptor.scalar(dtype=jnp.uint8, default=7)
    val: FieldDescriptor.scalar(dtype=jnp.uint32, default=11)


class _AlignedRow8(Xtructurable):
    # 8-byte aligned row at max_size=128 -> forces 2D aligned (capacity, width) topology.
    a: FieldDescriptor.scalar(dtype=jnp.uint32, default=3)
    b: FieldDescriptor.scalar(dtype=jnp.uint32, default=5)


class _WideRow128(Xtructurable):
    # 128-byte wide row -> forces 2D wide (capacity, width) topology.
    payload: FieldDescriptor.tensor(dtype=jnp.uint8, shape=(128,), fill_value=9)


class _GroupedRow10(Xtructurable):
    # 10-byte unaligned row -> enters grouped-2D topology when capacity * width > _MAX_INDEX.
    payload: FieldDescriptor.tensor(dtype=jnp.uint8, shape=(10,), fill_value=4)


class _ZeroLeafStruct(Xtructurable):
    pass


class _LowPrecisionRow(Xtructurable):
    f16: FieldDescriptor.scalar(dtype=jnp.float16, default=jnp.float16(0.0))
    bf16: FieldDescriptor.scalar(dtype=jnp.bfloat16, default=jnp.bfloat16(0.0))


def _make_topology_batch(cls: type[Xtructurable], values: list[int]) -> Xtructurable:
    n = len(values)
    vals_u32 = jnp.asarray(values, dtype=jnp.uint32)
    vals_u8 = (vals_u32 % 251).astype(jnp.uint8)
    if cls is _UnalignedRow5:
        return _UnalignedRow5(tag=vals_u8, val=vals_u32)
    if cls is _AlignedRow8:
        return _AlignedRow8(a=vals_u32, b=vals_u32 + jnp.uint32(1000))
    if cls is _WideRow128:
        base = jnp.broadcast_to(vals_u8[:, None], (n, 128))
        offsets = jnp.arange(128, dtype=jnp.uint8)[None, :]
        return _WideRow128(payload=(base + offsets).astype(jnp.uint8))
    if cls is _GroupedRow10:
        base = jnp.broadcast_to(vals_u8[:, None], (n, 10))
        offsets = jnp.arange(10, dtype=jnp.uint8)[None, :]
        return _GroupedRow10(payload=(base + offsets).astype(jnp.uint8))
    raise AssertionError(f"Unsupported test row class: {cls}")


@pytest.mark.parametrize(
    ("cls", "max_size", "expected_ndim", "expected_is_2d_exact"),
    [
        (_UnalignedRow5, 16, 1, False),
        (_AlignedRow8, 128, 2, True),
        (_WideRow128, 16, 2, True),
    ],
    ids=["flat_1d", "aligned_2d", "wide_2d"],
)
def test_queue_and_stack_across_flat_and_2d_packing_topologies(
    cls, max_size, expected_ndim, expected_is_2d_exact
):
    # Author: tinker495. Exercise Queue and Stack across flat 1D, aligned 2D, and
    # wide 2D backing store topologies in `xtructure.core.packing`.
    width = packing.row_spec(cls).row_bytes
    q = Queue.build(max_size=max_size, value_class=cls)
    s = Stack.build(max_size=max_size, value_class=cls)

    assert q.val_store.ndim == expected_ndim
    assert s.val_store.ndim == expected_ndim
    assert (q.val_store.shape == (max_size, width)) is expected_is_2d_exact

    batch = _make_topology_batch(cls, list(range(1, 13)))
    q = q.enqueue(batch)
    s = s.push(batch)
    assert int(q.size) == 12 and int(s.size) == 12

    q, deq = q.dequeue(5)
    s, popped = s.pop(5)
    chex.assert_trees_all_equal(deq, batch[:5])
    chex.assert_trees_all_equal(popped, batch[7:12])
    chex.assert_trees_all_equal(q[0], batch[5])
    chex.assert_trees_all_equal(q[-1], batch[11])
    chex.assert_trees_all_equal(s[0], batch[0])
    chex.assert_trees_all_equal(s[-1], batch[6])


def test_queue_and_stack_grouped_2d_packing_topology(monkeypatch):
    # Author: tinker495. Reach the grouped-2D packing topology (`store.ndim == 2`
    # with `_GROUP_ROWS * width + _GROUP_PADDING` stride) cheaply on CPU by lowering
    # `_MAX_INDEX` below `max_size * width`, then verify cross-group writes and reads.
    monkeypatch.setattr(packing, "_MAX_INDEX", 2000)
    max_size = 260
    width = packing.row_spec(_GroupedRow10).row_bytes
    assert width == 10

    q = Queue.build(max_size=max_size, value_class=_GroupedRow10)
    s = Stack.build(max_size=max_size, value_class=_GroupedRow10)
    assert q.val_store.ndim == 2
    assert q.val_store.shape == (3, packing._GROUP_ROWS * width + packing._GROUP_PADDING)
    assert s.val_store.shape == q.val_store.shape

    # Write 200 rows spanning the 128-row group boundary, then read across the seam.
    batch = _make_topology_batch(_GroupedRow10, list(range(200)))
    q = q.enqueue(batch)
    s = s.push(batch)
    assert int(q.size) == 200 and int(s.size) == 200

    q, first_120 = q.dequeue(120)
    chex.assert_trees_all_equal(first_120, batch[:120])
    # Cross-group window: rows 120..140 straddle the 128-row boundary.
    q, seam = q.dequeue(20)
    chex.assert_trees_all_equal(seam, batch[120:140])
    chex.assert_trees_all_equal(q[0], batch[140])
    chex.assert_trees_all_equal(q[-1], batch[199])

    s, top_80 = s.pop(80)
    chex.assert_trees_all_equal(top_80, batch[120:200])
    chex.assert_trees_all_equal(s[-1], batch[119])


def test_queue_and_stack_zero_leaf_and_low_precision_floats():
    # Author: tinker495. Verify 0-leaf metadata-only structs and float16/bfloat16
    # payloads (including -0.0 and subnormal bit patterns) roundtrip bit-identically.
    assert packing.row_spec(_ZeroLeafStruct).row_bytes == 0
    q0 = Queue.build(max_size=8, value_class=_ZeroLeafStruct)
    s0 = Stack.build(max_size=8, value_class=_ZeroLeafStruct)
    q0 = q0.enqueue(_ZeroLeafStruct())
    s0 = s0.push(_ZeroLeafStruct())
    assert int(q0.size) == 1 and int(s0.size) == 1
    q0, out_q = q0.dequeue()
    s0, out_s = s0.pop()
    assert int(q0.size) == 0 and int(s0.size) == 0
    assert isinstance(out_q, _ZeroLeafStruct) and isinstance(out_s, _ZeroLeafStruct)

    f16_bits = jnp.array([0x0000, 0x8000, 0x0001, 0x3C00, 0x7C00], dtype=jnp.uint16)
    bf16_bits = jnp.array([0x0000, 0x8000, 0x0001, 0x3F80, 0x7F80], dtype=jnp.uint16)
    rows = _LowPrecisionRow(
        f16=jax.lax.bitcast_convert_type(f16_bits, jnp.float16),
        bf16=jax.lax.bitcast_convert_type(bf16_bits, jnp.bfloat16),
    )

    qf = Queue.build(max_size=8, value_class=_LowPrecisionRow).enqueue(rows)
    sf = Stack.build(max_size=8, value_class=_LowPrecisionRow).push(rows)
    _, q_out = qf.dequeue(5)
    _, s_out = sf.pop(5)
    for out in (q_out, s_out):
        assert jnp.array_equal(jax.lax.bitcast_convert_type(out.f16, jnp.uint16), f16_bits)
        assert jnp.array_equal(jax.lax.bitcast_convert_type(out.bf16, jnp.uint16), bf16_bits)


def test_prefix_bisection_shrinker_finds_minimal_failing_prefix():
    # Author: tinker495. Self-test the shared prefix-bisection shrinker in conftest
    # so stateful differential regressions always report the shortest counterexample.
    ops = list(range(50))
    minimal = shrink_failing_prefix(ops, lambda prefix: len(prefix) >= 17)
    assert minimal == list(range(17))
    assert shrink_failing_prefix(ops, lambda _prefix: False) == []


def test_queue_and_stack_seeded_differential_traces(differential_trace_runner):
    # Author: tinker495. Drive Queue and Stack through seeded mixed operation traces
    # against independent Python deque/list oracles covering masks, counts, overflow,
    # partial reads, indexing, and clear().
    rng = np.random.default_rng(20261221)
    max_size = 12
    # Default fill value for unsigned integer fields in Xtructure is uint32 max.
    default_pair = (0xFFFFFFFF, 0xFFFFFFFF)

    def _build_ops() -> list[tuple]:
        ops: list[tuple] = []
        next_id = 1
        for _ in range(60):
            choice = int(rng.integers(0, 7))
            if choice == 0:
                k = int(rng.integers(1, 6))
                vals = [(next_id + i, (next_id + i) * 3) for i in range(k)]
                next_id += k
                ops.append(("push_all", vals))
            elif choice == 1:
                k = int(rng.integers(1, 6))
                vals = [(next_id + i, (next_id + i) * 5) for i in range(k)]
                mask = [bool(x) for x in rng.integers(0, 2, size=k)]
                next_id += k
                ops.append(("push_mask", vals, mask))
            elif choice == 2:
                k = int(rng.integers(1, 6))
                vals = [(next_id + i, (next_id + i) * 7) for i in range(k)]
                count = int(rng.integers(-2, k + 3))
                next_id += k
                ops.append(("push_count", vals, count))
            elif choice == 3:
                ops.append(("pop", int(rng.integers(1, 6))))
            elif choice == 4:
                ops.append(("peek", int(rng.integers(1, 6))))
            elif choice == 5:
                ops.append(("getitem", int(rng.integers(-6, 15))))
            else:
                ops.append(("clear",))
        return ops

    def _to_batch(vals: list[tuple[int, int]]) -> PointU32x2:
        return PointU32x2(
            x=jnp.asarray([v[0] for v in vals], dtype=jnp.uint32),
            y=jnp.asarray([v[1] for v in vals], dtype=jnp.uint32),
        )

    def _from_items(items: PointU32x2, expected_len: int) -> list[tuple[int, int]]:
        if expected_len == 1:
            return [(int(items.x), int(items.y))]
        return list(zip(np.asarray(items.x).tolist(), np.asarray(items.y).tolist(), strict=True))

    ops = _build_ops()

    def _run_queue_prefix(prefix):
        q = Queue.build(max_size=max_size, value_class=PointU32x2)
        ref: deque[tuple[int, int]] = deque()
        tail = 0
        for op in prefix:
            kind = op[0]
            if kind == "push_all":
                vals = op[1]
                q = q.enqueue(_to_batch(vals))
                take = min(len(vals), max_size - tail)
                ref.extend(vals[:take])
                tail += take
            elif kind == "push_mask":
                vals, mask = op[1], op[2]
                q = q.enqueue(_to_batch(vals), jnp.asarray(mask, dtype=jnp.bool_))
                selected = [v for v, m in zip(vals, mask, strict=True) if m]
                take = min(len(selected), max_size - tail)
                ref.extend(selected[:take])
                tail += take
            elif kind == "push_count":
                vals, count = op[1], op[2]
                q = q.enqueue(_to_batch(vals), jnp.int32(count))
                clamped = min(max(count, 0), len(vals))
                take = min(clamped, max_size - tail)
                ref.extend(vals[:take])
                tail += take
            elif kind == "pop":
                n = op[1]
                q, out = q.dequeue(n)
                expected = [ref.popleft() if ref else default_pair for _ in range(n)]
                assert _from_items(out, n) == expected
            elif kind == "peek":
                n = op[1]
                out = q.peek(n)
                live = list(ref)
                expected = [live[i] if i < len(live) else default_pair for i in range(n)]
                assert _from_items(out, n) == expected
            elif kind == "getitem":
                idx = op[1]
                out = q[idx]
                live = list(ref)
                resolved = idx + len(live) if idx < 0 else idx
                expected = live[resolved] if 0 <= resolved < len(live) else default_pair
                assert (int(out.x), int(out.y)) == expected
            elif kind == "clear":
                q = q.clear()
                ref.clear()
                tail = 0
            assert int(q.size) == len(ref)

    def _run_stack_prefix(prefix):
        s = Stack.build(max_size=max_size, value_class=PointU32x2)
        ref: list[tuple[int, int]] = []
        for op in prefix:
            kind = op[0]
            if kind == "push_all":
                vals = op[1]
                s = s.push(_to_batch(vals))
                take = min(len(vals), max_size - len(ref))
                ref.extend(vals[:take])
            elif kind == "push_mask":
                vals, mask = op[1], op[2]
                s = s.push(_to_batch(vals), jnp.asarray(mask, dtype=jnp.bool_))
                selected = [v for v, m in zip(vals, mask, strict=True) if m]
                take = min(len(selected), max_size - len(ref))
                ref.extend(selected[:take])
            elif kind == "push_count":
                vals, count = op[1], op[2]
                s = s.push(_to_batch(vals), jnp.int32(count))
                clamped = min(max(count, 0), len(vals))
                take = min(clamped, max_size - len(ref))
                ref.extend(vals[:take])
            elif kind == "pop":
                n = op[1]
                s, out = s.pop(n)
                valid = min(n, len(ref))
                popped = ref[len(ref) - valid :]
                del ref[len(ref) - valid :]
                expected = popped + [default_pair] * (n - valid)
                assert _from_items(out, n) == expected
            elif kind == "peek":
                n = op[1]
                out = s.peek(n)
                valid = min(n, len(ref))
                expected = ref[len(ref) - valid :] + [default_pair] * (n - valid)
                assert _from_items(out, n) == expected
            elif kind == "getitem":
                idx = op[1]
                out = s[idx]
                resolved = idx + len(ref) if idx < 0 else idx
                expected = ref[resolved] if 0 <= resolved < len(ref) else default_pair
                assert (int(out.x), int(out.y)) == expected
            elif kind == "clear":
                s = s.clear()
                ref.clear()
            assert int(s.size) == len(ref)

    differential_trace_runner(ops, _run_queue_prefix)
    differential_trace_runner(ops, _run_stack_prefix)


def test_containers_compile_once_under_jit():
    # Author: tinker495. Guard against accidental JAX retracing across repeated
    # fixed-shape calls on Queue, Stack, HashTable, and BGPQ.
    @jax.jit
    @chex.assert_max_traces(1)
    def queue_step(q: Queue, batch: PointU32x2):
        q = q.enqueue(batch)
        return q.dequeue(2)

    @jax.jit
    @chex.assert_max_traces(1)
    def stack_step(s: Stack, batch: PointU32x2):
        s = s.push(batch)
        return s.pop(2)

    @jax.jit
    @chex.assert_max_traces(1)
    def ht_step(tbl: HashTable, batch: HashValueAB):
        tbl, _, _, _ = tbl.parallel_insert(batch)
        _, found = tbl.lookup_parallel(batch)
        return tbl, found

    @jax.jit
    @chex.assert_max_traces(1)
    def bgpq_step(h: BGPQ, k: jax.Array, v: HeapValueABC):
        h = h.insert(k, v)
        return h.delete_mins()

    q = Queue.build(max_size=16, value_class=PointU32x2)
    s = Stack.build(max_size=16, value_class=PointU32x2)
    tbl = HashTable.build(HashValueAB, seed=1, capacity=64)
    h = BGPQ.build(total_size=32, batch_size=4, value_class=HeapValueABC)

    for step in range(3):
        pts = PointU32x2(
            x=jnp.arange(step * 2, step * 2 + 2, dtype=jnp.uint32),
            y=jnp.arange(step * 2 + 10, step * 2 + 12, dtype=jnp.uint32),
        )
        q, _ = queue_step(q, pts)
        s, _ = stack_step(s, pts)

        hv = HashValueAB.random((4,), key=jax.random.PRNGKey(step))
        tbl, found = ht_step(tbl, hv)
        assert bool(jnp.all(found))

        keys = jnp.array([4.0, 2.0, 3.0, 1.0], dtype=jnp.float32) + float(step)
        vals = HeapValueABC.random((4,), key=jax.random.PRNGKey(100 + step))
        h, _, _ = bgpq_step(h, keys, vals)


def test_batch_display_options_validation_and_rendering():
    # Author: tinker495. Verify BatchDisplayOptions validates integer and
    # non-negative invariants and integrates with Xtructurable.__str__.
    opts = BatchDisplayOptions(max_size=2, show_size=1, cell_spacing=3)
    pts = PointU32x2(
        x=jnp.arange(5, dtype=jnp.uint32),
        y=jnp.arange(5, 10, dtype=jnp.uint32),
    )
    rendered = pts.str(batch_display=opts)
    assert "..." in rendered
    assert "shape: (5,)" in rendered

    for bad_kwargs in (
        {"max_size": -1},
        {"show_size": -1},
        {"cell_spacing": -2},
    ):
        with pytest.raises(ValueError, match="nonnegative"):
            BatchDisplayOptions(**bad_kwargs)

    for bad_kwargs in (
        {"max_size": 1.5},
        {"show_size": "2"},
        {"cell_spacing": None},
    ):
        with pytest.raises(TypeError, match="integers"):
            BatchDisplayOptions(**bad_kwargs)

    with pytest.raises(TypeError, match="BatchDisplayOptions"):
        pts.str(batch_display={"max_size": 2})  # type: ignore[arg-type]


def test_resolved_hash_slots_default_matches_resolve_parallel_structure():
    # Author: tinker495. Callers pre-allocate ResolvedHashSlots.default() for scan/cond
    # carries; its PyTree structure, leaf shapes, and dtypes must match resolve_parallel().
    tbl = HashTable.build(HashValueAB, seed=5, capacity=32)
    batch = HashValueAB.random((6,), key=jax.random.PRNGKey(9))
    filled = jnp.ones((6,), dtype=jnp.bool_)

    _, _, resolved = tbl.resolve_parallel(batch, filled)
    placeholder = ResolvedHashSlots.default((6,))

    assert jax.tree_util.tree_structure(placeholder) == jax.tree_util.tree_structure(resolved)
    for ph_leaf, res_leaf in zip(
        jax.tree_util.tree_leaves(placeholder),
        jax.tree_util.tree_leaves(resolved),
        strict=True,
    ):
        assert ph_leaf.shape == res_leaf.shape
        assert ph_leaf.dtype == res_leaf.dtype
    assert not bool(jnp.any(placeholder.found))


@pytest.mark.parametrize("branch_size", [16, 32], ids=["unrolled_sift_16", "fori_sift_32"])
def test_bgpq_multilevel_sift_down_and_wavefront_vs_heapq_oracle(branch_size):
    # Author: tinker495. Exercise multi-level BGPQ `_sift_down` (both unrolled
    # levels<=3 and dynamic fori_loop levels>3) and `_insert_rows_wavefront`
    # (`insert_rows` / `insert_sorted_rows` in both wavefront-fitting and fallback
    # overflow paths) against an independent Python heapq + multiset oracle.
    batch_size = 4
    total_size = branch_size * batch_size
    rng = np.random.default_rng(1000 + branch_size)

    heap = BGPQ.build(total_size, batch_size, jax.ShapeDtypeStruct((), jnp.int32), jnp.float32)
    ref_heap: list[tuple[float, int]] = []
    inserted_multiset: Counter[tuple[float, int]] = Counter()
    next_id = 1

    # Phase 1: insert_rows via batched wavefront (fitting without overflow).
    n_wave_rows = branch_size - 4
    wave_keys = np.full((n_wave_rows, batch_size), np.inf, dtype=np.float32)
    wave_vals = np.zeros((n_wave_rows, batch_size), dtype=np.int32)
    for r in range(n_wave_rows):
        active_n = int(rng.integers(2, batch_size + 1))
        row_k = rng.integers(0, 60, size=active_n).astype(np.float32)
        row_v = np.arange(next_id, next_id + active_n, dtype=np.int32)
        next_id += active_n
        wave_keys[r, :active_n] = row_k
        wave_vals[r, :active_n] = row_v
        for k, v in zip(row_k.tolist(), row_v.tolist(), strict=True):
            heapq.heappush(ref_heap, (k, v))
            inserted_multiset[(k, v)] += 1

    # Compare wavefront insert_rows against sequential insert on an identical heap.
    seq_heap = BGPQ.build(total_size, batch_size, jax.ShapeDtypeStruct((), jnp.int32), jnp.float32)
    for r in range(n_wave_rows):
        seq_heap = seq_heap.insert(jnp.asarray(wave_keys[r]), jnp.asarray(wave_vals[r]))

    heap = heap.insert_rows(jnp.asarray(wave_keys), jnp.asarray(wave_vals), jnp.int32(n_wave_rows))
    assert int(heap.size) == len(ref_heap)
    assert int(seq_heap.size) == len(ref_heap)

    # Phase 2: interleaved delete_mins (triggering multi-level _sift_down) and insert_sorted_rows.
    popped_multiset: Counter[tuple[float, int]] = Counter()
    for _ in range(4):
        heap, out_k, out_v = heap.delete_mins()
        out_k_np = np.asarray(out_k).tolist()
        out_v_np = np.asarray(out_v).tolist()
        finite_pairs = [(k, v) for k, v in zip(out_k_np, out_v_np, strict=True) if np.isfinite(k)]
        expected_keys = [heapq.heappop(ref_heap)[0] for _ in range(len(finite_pairs))]
        assert [k for k, _ in finite_pairs] == expected_keys
        for pair in finite_pairs:
            popped_multiset[pair] += 1

        # Re-insert 2 sorted rows via insert_sorted_rows (covering wavefront again).
        add_keys = np.full((2, batch_size), np.inf, dtype=np.float32)
        add_vals = np.zeros((2, batch_size), dtype=np.int32)
        for r in range(2):
            row_k = np.sort(rng.integers(0, 60, size=batch_size).astype(np.float32))
            row_v = np.arange(next_id, next_id + batch_size, dtype=np.int32)
            next_id += batch_size
            add_keys[r] = row_k
            add_vals[r] = row_v
            for k, v in zip(row_k.tolist(), row_v.tolist(), strict=True):
                heapq.heappush(ref_heap, (k, v))
                inserted_multiset[(k, v)] += 1
        heap = heap.insert_sorted_rows(jnp.asarray(add_keys), jnp.asarray(add_vals), jnp.int32(2))
        assert int(heap.size) == len(ref_heap)

    # Phase 3: drain completely and verify sorted key parity and exact multiset conservation.
    prev_max = -np.inf
    while int(heap.size) > 0:
        heap, out_k, out_v = heap.delete_mins()
        out_k_np = np.asarray(out_k).tolist()
        out_v_np = np.asarray(out_v).tolist()
        finite_pairs = [(k, v) for k, v in zip(out_k_np, out_v_np, strict=True) if np.isfinite(k)]
        assert len(finite_pairs) > 0
        got_keys = [k for k, _ in finite_pairs]
        assert got_keys == sorted(got_keys)
        assert got_keys[0] >= prev_max
        prev_max = got_keys[-1]
        expected_keys = [heapq.heappop(ref_heap)[0] for _ in range(len(finite_pairs))]
        assert got_keys == expected_keys
        for pair in finite_pairs:
            popped_multiset[pair] += 1

    assert len(ref_heap) == 0
    assert popped_multiset == inserted_multiset

    # Phase 4: verify insert_rows fallback path when heap_size + n_rows >= branch_size.
    small_heap = BGPQ.build(16, batch_size, jax.ShapeDtypeStruct((), jnp.int32), jnp.float32)
    overflow_keys = jnp.array(
        [
            [10.0, 20.0, 30.0, 40.0],
            [5.0, 15.0, 25.0, 35.0],
            [1.0, 2.0, 3.0, 4.0],
            [6.0, 7.0, 8.0, 9.0],
            [11.0, 12.0, 13.0, 14.0],
        ],
        dtype=jnp.float32,
    )
    overflow_vals = jnp.arange(20, dtype=jnp.int32).reshape(5, batch_size)
    fb_heap = small_heap.insert_rows(overflow_keys, overflow_vals, jnp.int32(5))
    seq_fb = small_heap
    for r in range(5):
        seq_fb = seq_fb.insert(overflow_keys[r], overflow_vals[r])
    chex.assert_trees_all_equal(fb_heap, seq_fb)
