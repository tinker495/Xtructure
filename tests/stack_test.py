import chex
import jax
import jax.numpy as jnp
import pytest

from tests.testdata import PointU32x2
from xtructure import FieldDescriptor, Stack, Xtructurable


class _TaggedItem(Xtructurable):
    val: FieldDescriptor.scalar(dtype=jnp.uint32, default=99)
    flag: FieldDescriptor.scalar(dtype=jnp.bool_, default=True)


def _tagged_batch(values: list[int]) -> _TaggedItem:
    return _TaggedItem(
        val=jnp.asarray(values, dtype=jnp.uint32),
        flag=jnp.asarray([v % 2 == 0 for v in values], dtype=jnp.bool_),
    )


# Use a much larger max_size for more robust testing
LARGE_MAX_SIZE = 100_000


@pytest.fixture
def stack():
    """Provides a fresh stack for each test."""
    return Stack.build(max_size=LARGE_MAX_SIZE, value_class=PointU32x2)


def test_build(stack):
    """Tests the initial state of a newly built stack."""
    assert stack.size == 0
    assert stack.max_size == LARGE_MAX_SIZE


def test_push_single_item(stack):
    """Tests pushing a single item onto the stack."""
    p1 = PointU32x2(x=jnp.array(1, dtype=jnp.uint32), y=jnp.array(2, dtype=jnp.uint32))

    stack = stack.push(p1)

    assert stack.size == 1
    peeked = stack.peek()
    # peek returns a batch of 1
    chex.assert_trees_all_equal(peeked, p1)


def test_push_batch(stack):
    """Tests pushing a batch of items onto the stack."""
    batch_size = 5000
    points = PointU32x2(
        x=jnp.arange(batch_size, dtype=jnp.uint32),
        y=jnp.arange(batch_size, batch_size * 2, dtype=jnp.uint32),
    )

    stack = stack.push(points)

    assert stack.size == batch_size
    peeked = stack.peek(batch_size)
    chex.assert_trees_all_equal(peeked, points)


def test_pop_single(stack):
    """Tests popping items one by one."""
    p1 = PointU32x2(x=jnp.array(1, dtype=jnp.uint32), y=jnp.array(2, dtype=jnp.uint32))
    p2 = PointU32x2(x=jnp.array(3, dtype=jnp.uint32), y=jnp.array(4, dtype=jnp.uint32))

    stack = stack.push(p1)
    stack = stack.push(p2)

    assert stack.size == 2

    stack, popped = stack.pop()
    assert stack.size == 1
    # pop returns a batch of 1
    chex.assert_trees_all_equal(popped, p2)

    stack, popped = stack.pop()
    assert stack.size == 0
    chex.assert_trees_all_equal(popped, p1)


def test_pop_batch(stack):
    """Tests popping a batch of items."""
    batch_size = 5000
    points = PointU32x2(
        x=jnp.arange(batch_size, dtype=jnp.uint32),
        y=jnp.arange(batch_size, batch_size * 2, dtype=jnp.uint32),
    )
    stack = stack.push(points)

    pop_count = 3000
    stack, popped = stack.pop(pop_count)

    assert stack.size == batch_size - pop_count
    chex.assert_trees_all_equal(
        popped,
        PointU32x2(
            x=jnp.arange(batch_size - pop_count, batch_size, dtype=jnp.uint32),
            y=jnp.arange(batch_size * 2 - pop_count, batch_size * 2, dtype=jnp.uint32),
        ),
    )


def test_peek(stack):
    """Tests peeking without modifying the stack."""
    batch_size = 5000
    points = PointU32x2(
        x=jnp.arange(batch_size, dtype=jnp.uint32),
        y=jnp.arange(batch_size, batch_size * 2, dtype=jnp.uint32),
    )
    stack = stack.push(points)

    original_size = stack.size
    peek_count = 3000
    peeked = stack.peek(peek_count)

    assert stack.size == original_size
    chex.assert_trees_all_equal(
        peeked,
        PointU32x2(
            x=jnp.arange(batch_size - peek_count, batch_size, dtype=jnp.uint32),
            y=jnp.arange(batch_size * 2 - peek_count, batch_size * 2, dtype=jnp.uint32),
        ),
    )


def test_jit_compatibility(stack):
    @jax.jit
    def sequence(stack):
        p1 = PointU32x2(x=jnp.array(1, dtype=jnp.uint32), y=jnp.array(2, dtype=jnp.uint32))
        p2 = PointU32x2(x=jnp.arange(2, dtype=jnp.uint32), y=jnp.arange(2, 4, dtype=jnp.uint32))

        stack = stack.push(p1)
        stack = stack.push(p2)
        stack, _ = stack.pop(2)
        return stack

    final_stack = sequence(stack)
    assert final_stack.size == 1


def test_clear(stack):
    # Author: tinker495. Stack.clear() must reset size to 0 in O(1) so callers do not
    # mutate the internal size cursor directly.
    points = PointU32x2(x=jnp.arange(5, dtype=jnp.uint32), y=jnp.arange(5, 10, dtype=jnp.uint32))
    stack = stack.push(points)
    assert stack.size == 5
    stack = stack.clear()
    assert stack.size == 0


def test_push_bounded_overflow_and_selectors():
    # Author: tinker495. Fixed-capacity Stack.push must enforce capacity bounds across
    # None, boolean masks, integer prefixes, oversized batches, and zero-capacity stores
    # without overwriting live rows.
    zero_s = Stack.build(max_size=0, value_class=_TaggedItem)
    zero_s = zero_s.push(_tagged_batch([1, 2]))
    assert zero_s.size == 0

    s = Stack.build(max_size=5, value_class=_TaggedItem)
    s = s.push(
        _tagged_batch([11, 12, 13, 14, 15, 16]),
        jnp.array([True, True, False, False, True, False]),
    )
    assert s.size == 3
    chex.assert_trees_all_equal(s.peek(3), _tagged_batch([11, 12, 15]))

    # Scalar prefix clips negative counts and appends up to remaining capacity.
    s = s.push(_tagged_batch([20, 21]), jnp.int32(-2))
    assert s.size == 3
    s = s.push(_tagged_batch([20, 21]), jnp.int32(1))
    assert s.size == 4

    # With 1 free slot, a boolean mask writes only the first active row and preserves earlier rows.
    s = s.push(_tagged_batch([30, 31, 32]), jnp.array([False, True, True]))
    assert s.size == 5
    chex.assert_trees_all_equal(s.peek(5), _tagged_batch([11, 12, 15, 20, 31]))

    # Overflow on a full stack is a no-op and never overwrites live rows.
    s = s.push(_tagged_batch([90, 91, 92]))
    assert s.size == 5
    chex.assert_trees_all_equal(s.peek(5), _tagged_batch([11, 12, 15, 20, 31]))

    # Oversized batch truncates to max_size; mask selects True entries past max_size.
    s = s.clear().push(_tagged_batch([1, 2, 3, 4, 5, 6, 7]))
    assert s.size == 5
    chex.assert_trees_all_equal(s.peek(5), _tagged_batch([1, 2, 3, 4, 5]))

    s = s.clear().push(
        _tagged_batch([1, 2, 3, 4, 5, 6, 7]),
        jnp.array([False, False, False, False, False, True, True]),
    )
    assert s.size == 2
    chex.assert_trees_all_equal(s.peek(2), _tagged_batch([6, 7]))

    # Single-item scalar boolean selector.
    single = _tagged_batch([42])[0]
    s = s.clear().push(single, False)
    assert s.size == 0
    s = s.push(single, True)
    assert s.size == 1
    chex.assert_trees_all_equal(s.peek(), single)


def test_pop_and_peek_bounded_prefix_defaults_and_stale_isolation():
    # Author: tinker495. Stack.pop and Stack.peek must never underflow uint32 size,
    # must prefix-align partial reads, and must mask out-of-range tail slots to
    # value_class.default() rather than exposing stale popped or cleared rows.
    default_item = _TaggedItem.default()
    s = Stack.build(max_size=5, value_class=_TaggedItem)

    # Empty pop/peek must keep size == 0 (no uint32 underflow) and return defaults.
    chex.assert_trees_all_equal(s.peek(), default_item)
    s, empty_single = s.pop()
    assert s.size == 0
    chex.assert_trees_all_equal(empty_single, default_item)
    s, empty_batch = s.pop(3)
    assert s.size == 0
    assert jnp.array_equal(empty_batch.val, jnp.array([99, 99, 99], dtype=jnp.uint32))

    # Fill to max_size (including backing slot max_size - 1), pop 3, then partially pop 4:
    # survivors [10, 20] must land at the prefix and slots [2, 3] must be default (not stale).
    s = s.push(_tagged_batch([10, 20, 30, 40, 50]))
    s, top3 = s.pop(3)
    assert s.size == 2
    chex.assert_trees_all_equal(top3, _tagged_batch([30, 40, 50]))

    partial_peek = s.peek(4)
    assert jnp.array_equal(partial_peek.val, jnp.array([10, 20, 99, 99], dtype=jnp.uint32))
    assert jnp.array_equal(partial_peek.flag, jnp.array([True, True, True, True], dtype=jnp.bool_))

    s, partial_pop = s.pop(4)
    assert s.size == 0
    chex.assert_trees_all_equal(partial_pop, partial_peek)

    # clear() must hide previously written rows; num_items > max_size pads with defaults.
    s = s.push(_tagged_batch([10, 20, 30, 40, 50])).clear().push(_tagged_batch([7, 8]))
    s, oversized = s.pop(7)
    assert s.size == 0
    assert jnp.array_equal(oversized.val, jnp.array([7, 8, 99, 99, 99, 99, 99], dtype=jnp.uint32))

    s, zero_out = s.pop(0)
    assert zero_out.val.shape == (0,)
    with pytest.raises(ValueError):
        s.pop(-1)


def test_getitem_logical_bounds_and_negative_indexing():
    # Author: tinker495. Stack.__getitem__ must address logical indices in [0, size)
    # (wrapping negative indices by live size, not backing max_size) and return
    # value_class.default() out of bounds.
    default_item = _TaggedItem.default()
    s = Stack.build(max_size=5, value_class=_TaggedItem)
    s = s.push(_tagged_batch([10, 20, 30, 40, 50]))
    s, _ = s.pop(2)  # live logical items: [10, 20, 30]

    chex.assert_trees_all_equal(s[0], _tagged_batch([10])[0])
    chex.assert_trees_all_equal(s[2], _tagged_batch([30])[0])
    # -1 must address logical top (30), never backing slot max_size - 1 (stale 50).
    chex.assert_trees_all_equal(s[-1], _tagged_batch([30])[0])
    chex.assert_trees_all_equal(s[-3], _tagged_batch([10])[0])
    chex.assert_trees_all_equal(s[jnp.uint32(1)], _tagged_batch([20])[0])

    for bad_idx in (3, 4, 10**18, -4, -(10**18), jnp.uint32(3), jnp.uint32(2**32 - 1)):
        chex.assert_trees_all_equal(s[bad_idx], default_item)
    chex.assert_trees_all_equal(s.clear()[0], default_item)

    with pytest.raises(TypeError):
        _ = s[1.5]
    with pytest.raises(ValueError):
        _ = s[jnp.array([0, 1])]


def test_getitem_narrow_unsigned_index_above_255_live_size():
    # Author: tinker495. Regression test for EC13: comparing uint8 index against
    # live_size must widen rather than narrowing live_size to uint8 (300 -> 44, 256 -> 0).
    for live_n in (256, 300):
        s = Stack.build(max_size=300, value_class=PointU32x2)
        items = PointU32x2(
            x=jnp.arange(live_n, dtype=jnp.uint32),
            y=jnp.arange(1000, 1000 + live_n, dtype=jnp.uint32),
        )
        s = s.push(items)
        for idx in (0, 50, 255):
            got = s[jnp.uint8(idx)]
            assert int(got.x) == idx
            assert int(got.y) == 1000 + idx
