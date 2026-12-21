import chex
import jax
import jax.numpy as jnp
import pytest

from tests.testdata import PointU32x2
from xtructure import FieldDescriptor, Queue, Xtructurable


class _TaggedItem(Xtructurable):
    val: FieldDescriptor.scalar(dtype=jnp.uint32, default=99)
    flag: FieldDescriptor.scalar(dtype=jnp.bool_, default=True)


def _tagged_batch(values: list[int]) -> _TaggedItem:
    return _TaggedItem(
        val=jnp.asarray(values, dtype=jnp.uint32),
        flag=jnp.asarray([v % 2 == 0 for v in values], dtype=jnp.bool_),
    )


LARGE_MAX_SIZE = 100_000


@pytest.fixture
def queue():
    """Provides a fresh queue for each test."""
    return Queue.build(max_size=LARGE_MAX_SIZE, value_class=PointU32x2)


def test_build(queue):
    """Tests the initial state of a newly built queue."""
    assert queue.size == 0
    assert queue.max_size == LARGE_MAX_SIZE
    assert queue.head == 0
    assert queue.tail == 0


def test_enqueue_single_item(queue):
    """Tests enqueuing a single item."""
    p1 = PointU32x2(x=jnp.array(1, dtype=jnp.uint32), y=jnp.array(2, dtype=jnp.uint32))
    queue = queue.enqueue(p1)
    assert queue.size == 1
    assert queue.tail == 1
    peeked = queue.peek()
    chex.assert_trees_all_equal(peeked, p1)


def test_enqueue_batch(queue):
    """Tests enqueuing a batch of items."""
    batch_size = 5000
    points = PointU32x2(
        x=jnp.arange(batch_size, dtype=jnp.uint32),
        y=jnp.arange(batch_size, batch_size * 2, dtype=jnp.uint32),
    )
    queue = queue.enqueue(points)
    assert queue.size == batch_size
    assert queue.tail == batch_size
    peeked = queue.peek(batch_size)
    chex.assert_trees_all_equal(peeked, points)


def test_dequeue_single(queue):
    """Tests dequeuing items one by one."""
    p1 = PointU32x2(x=jnp.array(1, dtype=jnp.uint32), y=jnp.array(2, dtype=jnp.uint32))
    p2 = PointU32x2(x=jnp.array(3, dtype=jnp.uint32), y=jnp.array(4, dtype=jnp.uint32))

    queue = queue.enqueue(p1)
    queue = queue.enqueue(p2)
    assert queue.size == 2

    queue, dequeued = queue.dequeue()
    assert queue.size == 1
    assert queue.head == 1
    chex.assert_trees_all_equal(dequeued, p1)

    queue, dequeued = queue.dequeue()
    assert queue.size == 0
    assert queue.head == 2
    chex.assert_trees_all_equal(dequeued, p2)


def test_dequeue_batch(queue):
    """Tests dequeuing a batch of items."""
    batch_size = 5000
    points = PointU32x2(
        x=jnp.arange(batch_size, dtype=jnp.uint32),
        y=jnp.arange(batch_size, batch_size * 2, dtype=jnp.uint32),
    )
    queue = queue.enqueue(points)

    dequeue_count = 3000
    queue, dequeued = queue.dequeue(dequeue_count)

    assert queue.size == batch_size - dequeue_count
    assert queue.head == dequeue_count
    expected_dequeued = PointU32x2(x=points.x[:dequeue_count], y=points.y[:dequeue_count])
    chex.assert_trees_all_equal(dequeued, expected_dequeued)


def test_peek(queue):
    """Tests peeking without modifying the queue."""
    batch_size = 5000
    points = PointU32x2(
        x=jnp.arange(batch_size, dtype=jnp.uint32),
        y=jnp.arange(batch_size, batch_size * 2, dtype=jnp.uint32),
    )
    queue = queue.enqueue(points)

    original_size = queue.size
    original_head = queue.head
    peek_count = 3000
    peeked = queue.peek(peek_count)

    assert queue.size == original_size
    assert queue.head == original_head

    expected_peeked = PointU32x2(x=points.x[:peek_count], y=points.y[:peek_count])
    chex.assert_trees_all_equal(peeked, expected_peeked)


def test_clear(queue):
    """Tests clearing the queue."""
    points = PointU32x2(x=jnp.arange(5, dtype=jnp.uint32), y=jnp.arange(5, 10, dtype=jnp.uint32))
    queue = queue.enqueue(points)
    assert queue.size == 5

    queue = queue.clear()
    assert queue.size == 0
    assert queue.head == 0
    assert queue.tail == 0


def test_jit_compatibility(queue):
    @jax.jit
    def sequence(q):
        p1 = PointU32x2(x=jnp.array(1, dtype=jnp.uint32), y=jnp.array(2, dtype=jnp.uint32))
        batch_points = PointU32x2(
            x=jnp.arange(2, dtype=jnp.uint32), y=jnp.arange(2, 4, dtype=jnp.uint32)
        )

        q = q.enqueue(p1)
        q = q.enqueue(batch_points)
        q, _ = q.dequeue(2)
        return q

    final_queue = sequence(queue)
    assert final_queue.size == 1
    assert final_queue.head == 2
    assert final_queue.tail == 3


def test_enqueue_bounded_overflow_and_selectors():
    # Author: tinker495. Fixed-capacity Queue.enqueue must enforce capacity bounds across
    # None, boolean masks, integer prefixes, oversized batches, and zero-capacity stores
    # without overwriting live rows.
    zero_q = Queue.build(max_size=0, value_class=_TaggedItem)
    zero_q = zero_q.enqueue(_tagged_batch([1, 2]))
    assert zero_q.size == 0
    assert zero_q.tail == 0

    q = Queue.build(max_size=5, value_class=_TaggedItem)
    q = q.enqueue(
        _tagged_batch([11, 12, 13, 14, 15, 16]),
        jnp.array([True, True, False, False, True, False]),
    )
    assert q.size == 3
    assert q.tail == 3
    chex.assert_trees_all_equal(q.peek(3), _tagged_batch([11, 12, 15]))

    # Scalar prefix clips negative and oversized counts, leaving 1 slot free.
    q = q.enqueue(_tagged_batch([20, 21]), jnp.int32(-3))
    assert q.size == 3
    q = q.enqueue(_tagged_batch([20, 21]), jnp.int32(1))
    assert q.size == 4

    # With 1 free slot, a boolean mask writes only the first active row and preserves earlier rows.
    q = q.enqueue(_tagged_batch([30, 31, 32]), jnp.array([False, True, True]))
    assert q.size == 5
    assert q.tail == 5
    chex.assert_trees_all_equal(q.peek(5), _tagged_batch([11, 12, 15, 20, 31]))

    # Overflow on a full queue is a no-op and never overwrites live rows.
    q = q.enqueue(_tagged_batch([90, 91, 92]))
    assert q.size == 5
    assert q.tail == 5
    chex.assert_trees_all_equal(q.peek(5), _tagged_batch([11, 12, 15, 20, 31]))

    # Oversized batch (len > max_size) truncates to max_size; mask selects True entries past max_size.
    q = q.clear().enqueue(_tagged_batch([1, 2, 3, 4, 5, 6, 7]))
    assert q.size == 5
    chex.assert_trees_all_equal(q.peek(5), _tagged_batch([1, 2, 3, 4, 5]))

    q = q.clear().enqueue(
        _tagged_batch([1, 2, 3, 4, 5, 6, 7]),
        jnp.array([False, False, False, False, False, True, True]),
    )
    assert q.size == 2
    chex.assert_trees_all_equal(q.peek(2), _tagged_batch([6, 7]))

    # Single-item scalar boolean selector.
    single = _tagged_batch([42])[0]
    q = q.clear().enqueue(single, False)
    assert q.size == 0
    q = q.enqueue(single, True)
    assert q.size == 1
    chex.assert_trees_all_equal(q.peek(), single)


def test_dequeue_and_peek_bounded_prefix_defaults_and_stale_isolation():
    # Author: tinker495. Queue.dequeue and Queue.peek must never advance head past tail or
    # expose stale/backwards-clamped rows on partial reads, end-of-store windows, or after clear().
    default_item = _TaggedItem.default()
    q = Queue.build(max_size=5, value_class=_TaggedItem)

    # Empty reads return defaults without moving cursors.
    chex.assert_trees_all_equal(q.peek(), default_item)
    q, empty_single = q.dequeue()
    assert q.size == 0 and q.head == 0 and q.tail == 0
    chex.assert_trees_all_equal(empty_single, default_item)

    # Fill to capacity, clear, and write 1 item: stale bytes from before clear must stay masked.
    q = q.enqueue(_tagged_batch([10, 20, 30, 40, 50])).clear().enqueue(_tagged_batch([7]))
    peeked = q.peek(3)
    assert jnp.array_equal(peeked.val, jnp.array([7, 99, 99], dtype=jnp.uint32))
    assert jnp.array_equal(peeked.flag, jnp.array([False, True, True], dtype=jnp.bool_))

    # End-of-store partial dequeue (head=3, tail=5, request=4 > remaining): must shift to prefix
    # [40, 50, default, default] instead of clamping backwards to stale slots [20, 30].
    q = q.clear().enqueue(_tagged_batch([10, 20, 30, 40, 50]))
    q, _ = q.dequeue(3)
    assert q.head == 3 and q.tail == 5 and q.size == 2

    end_peek = q.peek(4)
    assert jnp.array_equal(end_peek.val, jnp.array([40, 50, 99, 99], dtype=jnp.uint32))
    assert jnp.array_equal(end_peek.flag, jnp.array([True, True, True, True], dtype=jnp.bool_))

    q, end_deq = q.dequeue(4)
    assert q.head == 5 and q.tail == 5 and q.size == 0
    chex.assert_trees_all_equal(end_deq, end_peek)

    # Request larger than max_size pads the tail with defaults; 0 returns empty; negative raises.
    q = q.clear().enqueue(_tagged_batch([1, 2]))
    q, oversized = q.dequeue(7)
    assert q.size == 0 and q.head == 2
    assert jnp.array_equal(oversized.val, jnp.array([1, 2, 99, 99, 99, 99, 99], dtype=jnp.uint32))
    q, empty_batch = q.dequeue(0)
    assert empty_batch.val.shape == (0,)
    with pytest.raises(ValueError):
        q.dequeue(-1)


def test_getitem_logical_bounds_and_negative_indexing():
    # Author: tinker495. Queue.__getitem__ must address logical indices relative to head
    # (wrapping negative indices by live size) and return value_class.default() out of bounds.
    default_item = _TaggedItem.default()
    q = Queue.build(max_size=5, value_class=_TaggedItem)
    q = q.enqueue(_tagged_batch([10, 20, 30, 40]))
    q, _ = q.dequeue(1)  # live logical items: [20, 30, 40] at slots [1, 2, 3]

    chex.assert_trees_all_equal(q[0], _tagged_batch([20])[0])
    chex.assert_trees_all_equal(q[2], _tagged_batch([40])[0])
    chex.assert_trees_all_equal(q[-1], _tagged_batch([40])[0])
    chex.assert_trees_all_equal(q[-3], _tagged_batch([20])[0])
    chex.assert_trees_all_equal(q[jnp.uint32(1)], _tagged_batch([30])[0])

    # Out-of-range positive, negative, unsigned, and post-clear indices return default().
    for bad_idx in (3, 4, 10**18, -4, -(10**18), jnp.uint32(3), jnp.uint32(2**32 - 1)):
        chex.assert_trees_all_equal(q[bad_idx], default_item)
    chex.assert_trees_all_equal(q.clear()[0], default_item)

    with pytest.raises(TypeError):
        _ = q[1.5]
    with pytest.raises(ValueError):
        _ = q[jnp.array([0, 1])]


def test_getitem_narrow_unsigned_index_above_255_live_size():
    # Author: tinker495. Regression test for EC13: comparing uint8 index against
    # live_size must widen rather than narrowing live_size to uint8 (300 -> 44, 256 -> 0).
    for live_n in (256, 300):
        q = Queue.build(max_size=300, value_class=PointU32x2)
        items = PointU32x2(
            x=jnp.arange(live_n, dtype=jnp.uint32),
            y=jnp.arange(1000, 1000 + live_n, dtype=jnp.uint32),
        )
        q = q.enqueue(items)
        for idx in (0, 50, 255):
            got = q[jnp.uint8(idx)]
            assert int(got.x) == idx
            assert int(got.y) == 1000 + idx
