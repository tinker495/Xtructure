"""Tests covering the `xnp.update_on_condition` helper."""

import jax
import jax.numpy as jnp
import pytest

from tests.xnp.shared_data import NestedData, SimpleData, VectorData
from xtructure import numpy as xnp


def _make_simple_default(shape):
    instance = SimpleData.default(shape)
    return instance.replace(
        id=jnp.zeros(instance.shape, dtype=jnp.uint32),
        value=jnp.zeros(instance.shape, dtype=jnp.float32),
    )


def test_update_on_condition_basic():
    """Test update_on_condition with a simple dataclass."""
    original = _make_simple_default((5,))
    indices = jnp.array([0, 2, 4])
    condition = jnp.array([True, True, True])
    values_to_set = 1.0

    result = xnp.update_on_condition(original, indices, condition, values_to_set)

    expected_id = jnp.array([1, 0, 1, 0, 1], dtype=jnp.uint32)
    expected_value = jnp.array([1.0, 0.0, 1.0, 0.0, 1.0], dtype=jnp.float32)
    assert jnp.array_equal(result.id, expected_id)
    assert jnp.array_equal(result.value, expected_value)


def test_update_on_condition_duplicate_indices_first_wins():
    """Test update_on_condition with duplicate indices - first True wins."""
    original = _make_simple_default((5,))
    indices = jnp.array([0, 2, 0])
    condition = jnp.array([True, True, True])
    values_to_set = jnp.array([1.0, 2.0, 3.0])

    result = xnp.update_on_condition(original, indices, condition, values_to_set)

    expected_id = jnp.array([1, 0, 2, 0, 0], dtype=jnp.uint32)
    expected_value = jnp.array([1.0, 0.0, 2.0, 0.0, 0.0], dtype=jnp.float32)
    assert jnp.array_equal(result.id, expected_id)
    assert jnp.array_equal(result.value, expected_value)


def test_update_on_condition_advanced_indexing():
    """Test update_on_condition with advanced indexing."""
    original = VectorData.default((2, 3))
    original = original.replace(
        position=jnp.zeros((2, 3, 3), dtype=jnp.float32),
        velocity=jnp.zeros((2, 3, 3), dtype=jnp.float32),
    )
    indices = (jnp.array([0, 1, 0]), jnp.array([1, 2, 1]))
    condition = jnp.array([True, True, False])
    values_to_set = 5.0

    result = xnp.update_on_condition(original, indices, condition, values_to_set)

    expected_position = jnp.array(
        [
            [[0.0, 0.0, 0.0], [5.0, 5.0, 5.0], [0.0, 0.0, 0.0]],
            [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [5.0, 5.0, 5.0]],
        ],
        dtype=jnp.float32,
    )
    expected_velocity = expected_position.copy()

    assert jnp.array_equal(result.position, expected_position)
    assert jnp.array_equal(result.velocity, expected_velocity)


def test_update_on_condition_all_false():
    """Test update_on_condition when all conditions are False."""
    original = SimpleData.default((5,))
    original = original.replace(
        id=jnp.arange(5, dtype=jnp.uint32), value=jnp.arange(5, dtype=jnp.float32)
    )
    indices = jnp.array([0, 1, 2])
    condition = jnp.array([False, False, False])
    values_to_set = 99.0

    result = xnp.update_on_condition(original, indices, condition, values_to_set)

    assert jnp.array_equal(result.id, original.id)
    assert jnp.array_equal(result.value, original.value)


def test_update_on_condition_scalar_value():
    """Test update_on_condition with scalar values."""
    original = SimpleData.default((4,))
    original = original.replace(
        id=jnp.ones(4, dtype=jnp.uint32), value=jnp.ones(4, dtype=jnp.float32)
    )
    indices = jnp.array([1, 3])
    condition = jnp.array([True, True])
    values_to_set = 7.0

    result = xnp.update_on_condition(original, indices, condition, values_to_set)

    expected_id = jnp.array([1, 7, 1, 7], dtype=jnp.uint32)
    expected_value = jnp.array([1.0, 7.0, 1.0, 7.0], dtype=jnp.float32)
    assert jnp.array_equal(result.id, expected_id)
    assert jnp.array_equal(result.value, expected_value)


def test_update_on_condition_array_values():
    """Test update_on_condition with array values."""
    original = _make_simple_default((5,))
    indices = jnp.array([0, 2, 4, 0])
    condition = jnp.array([True, True, False, True])
    values_to_set = jnp.array([10.0, 20.0, 30.0, 40.0])

    result = xnp.update_on_condition(original, indices, condition, values_to_set)

    expected_id = jnp.array([10, 0, 20, 0, 0], dtype=jnp.uint32)
    expected_value = jnp.array([10.0, 0.0, 20.0, 0.0, 0.0], dtype=jnp.float32)
    assert jnp.array_equal(result.id, expected_id)
    assert jnp.array_equal(result.value, expected_value)


def test_update_on_condition_dataclass_values_first_true_wins():
    """Dataclass values respect first-true-wins semantics across fields."""
    original = _make_simple_default((4,))
    indices = jnp.array([2, 2, 1, 2], dtype=jnp.int32)
    condition = jnp.array([False, True, True, True])

    updates = SimpleData.default((4,))
    updates = updates.replace(
        id=jnp.array([10, 20, 30, 40], dtype=jnp.uint32),
        value=jnp.array([-1.0, -2.0, -3.0, -4.0], dtype=jnp.float32),
    )

    result = xnp.update_on_condition(original, indices, condition, updates)

    expected_id = jnp.array([0, 30, 20, 0], dtype=jnp.uint32)
    expected_value = jnp.array([0.0, -3.0, -2.0, 0.0], dtype=jnp.float32)
    assert jnp.array_equal(result.id, expected_id)
    assert jnp.array_equal(result.value, expected_value)


def test_update_on_condition_advanced_indices_duplicate_first_true():
    """Advanced tuple indices still enforce first true wins after flattening."""
    original = VectorData.default((2, 2))
    original = original.replace(
        position=jnp.zeros((2, 2, 3), dtype=jnp.float32),
        velocity=jnp.zeros((2, 2, 3), dtype=jnp.float32),
    )

    row = jnp.array([0, 0, 1, 1], dtype=jnp.int32)
    col = jnp.array([1, 1, 0, 0], dtype=jnp.int32)
    condition = jnp.array([False, True, True, True])
    values_to_set = jnp.array(
        [
            [1.0, 1.0, 1.0],
            [2.0, 2.0, 2.0],
            [3.0, 3.0, 3.0],
            [4.0, 4.0, 4.0],
        ],
        dtype=jnp.float32,
    )

    result = xnp.update_on_condition(original, (row, col), condition, values_to_set)

    expected = jnp.zeros((2, 2, 3), dtype=jnp.float32)
    expected = expected.at[0, 1].set(values_to_set[1])
    expected = expected.at[1, 0].set(values_to_set[2])
    assert jnp.array_equal(result.position, expected)
    assert jnp.array_equal(result.velocity, expected)


def test_update_on_condition_nested_dataclass_first_true_wins_everywhere():
    """Nested dataclasses update every leaf with the same first-true policy."""
    base_simple = SimpleData.default((3,))
    base_simple = base_simple.replace(
        id=jnp.zeros(3, dtype=jnp.uint32), value=jnp.zeros(3, dtype=jnp.float32)
    )
    base_vector = VectorData.default((3,))
    base_vector = base_vector.replace(
        position=jnp.zeros((3, 3), dtype=jnp.float32),
        velocity=jnp.zeros((3, 3), dtype=jnp.float32),
    )
    original = NestedData.default((3,))
    original = original.replace(simple=base_simple, vector=base_vector)

    indices = jnp.array([2, 0, 2], dtype=jnp.int32)
    condition = jnp.array([True, True, True])

    updates_simple = SimpleData.default((3,))
    updates_simple = updates_simple.replace(
        id=jnp.array([11, 22, 33], dtype=jnp.uint32),
        value=jnp.array([1.1, 2.2, 3.3], dtype=jnp.float32),
    )
    updates_vector = VectorData.default((3,))
    updates_vector = updates_vector.replace(
        position=jnp.array([[1.0, 1.0, 1.0], [2.0, 2.0, 2.0], [3.0, 3.0, 3.0]], dtype=jnp.float32),
        velocity=jnp.array([[4.0, 4.0, 4.0], [5.0, 5.0, 5.0], [6.0, 6.0, 6.0]], dtype=jnp.float32),
    )
    updates = NestedData.default((3,))
    updates = updates.replace(simple=updates_simple, vector=updates_vector)

    result = xnp.update_on_condition(original, indices, condition, updates)

    assert jnp.array_equal(result.simple.id, jnp.array([22, 0, 11], dtype=jnp.uint32))
    assert jnp.allclose(result.simple.value, jnp.array([2.2, 0.0, 1.1], dtype=jnp.float32))

    expected_position = jnp.zeros((3, 3), dtype=jnp.float32)
    expected_position = expected_position.at[0].set(updates_vector.position[1])
    expected_position = expected_position.at[2].set(updates_vector.position[0])
    expected_velocity = jnp.zeros((3, 3), dtype=jnp.float32)
    expected_velocity = expected_velocity.at[0].set(updates_vector.velocity[1])
    expected_velocity = expected_velocity.at[2].set(updates_vector.velocity[0])
    assert jnp.allclose(result.vector.position, expected_position)
    assert jnp.allclose(result.vector.velocity, expected_velocity)


def test_update_on_condition_array_basic():
    """Array inputs follow the same first-true-wins semantics."""
    original = jnp.zeros(5, dtype=jnp.float32)
    indices = jnp.array([0, 2, 4])
    condition = jnp.array([True, True, True])
    values_to_set = jnp.array([1.0, 2.0, 3.0], dtype=jnp.float32)

    result = xnp.update_on_condition(original, indices, condition, values_to_set)

    expected = jnp.array([1.0, 0.0, 2.0, 0.0, 3.0], dtype=jnp.float32)
    assert jnp.array_equal(result, expected)


def test_update_on_condition_array_duplicate_indices_first_true():
    """Array inputs with duplicate indices keep the first True update."""
    original = jnp.zeros(3, dtype=jnp.float32)
    indices = jnp.array([1, 1, 1], dtype=jnp.int32)
    condition = jnp.array([True, True, True])
    values_to_set = jnp.array([9.0, 8.0, 7.0], dtype=jnp.float32)

    result = xnp.update_on_condition(original, indices, condition, values_to_set)

    expected = jnp.array([0.0, 9.0, 0.0], dtype=jnp.float32)
    assert jnp.array_equal(result, expected)


def test_update_on_condition_array_advanced_indices():
    """Tuple indices work for array inputs too."""
    original = jnp.zeros((2, 2), dtype=jnp.float32)
    row = jnp.array([0, 1, 1], dtype=jnp.int32)
    col = jnp.array([1, 0, 1], dtype=jnp.int32)
    condition = jnp.array([True, False, True])
    values_to_set = jnp.array([5.0, 6.0, 7.0], dtype=jnp.float32)

    result = xnp.update_on_condition(original, (row, col), condition, values_to_set)

    expected = jnp.zeros((2, 2), dtype=jnp.float32)
    expected = expected.at[0, 1].set(5.0)
    expected = expected.at[1, 1].set(7.0)
    assert jnp.array_equal(result, expected)


def test_update_on_condition_structure_mismatch_raises():
    """Different dataclass structures should raise before attempting updates."""
    original = SimpleData.default((2,))
    indices = jnp.array([0, 1], dtype=jnp.int32)
    condition = jnp.array([True, True])
    values_to_set = VectorData.default((2,))

    with pytest.raises((ValueError, TypeError)):
        xnp.update_on_condition(original, indices, condition, values_to_set)


def test_update_on_condition_condition_shape_mismatch_raises():
    """Condition arrays must match the flattened indices shape exactly."""
    original = SimpleData.default((3,))
    original = original.replace(
        id=jnp.arange(3, dtype=jnp.uint32), value=jnp.arange(3, dtype=jnp.float32)
    )
    indices = jnp.array([0, 1, 2], dtype=jnp.int32)
    condition = jnp.array([[True, False, True]], dtype=jnp.bool_)

    with pytest.raises(ValueError, match="`condition` shape .* must match `true_values` shape"):
        xnp.update_on_condition(original, indices, condition, 5.0)


def test_update_on_condition_non_broadcastable_values_raise():
    """Values that cannot broadcast to the update shape should fail loudly."""
    original = _make_simple_default((2,))
    indices = jnp.array([0, 1], dtype=jnp.int32)
    condition = jnp.array([True, True])
    bad_values = jnp.array([[9.0, 10.0]], dtype=jnp.float32)

    with pytest.raises((ValueError, TypeError)):
        xnp.update_on_condition(original, indices, condition, bad_values)


def test_update_on_condition_empty_condition_noop():
    """Empty update requests should leave the dataclass untouched."""
    original = SimpleData.default((2,))
    original = original.replace(
        id=jnp.array([5, 6], dtype=jnp.uint32), value=jnp.array([1.5, 2.5], dtype=jnp.float32)
    )
    indices = jnp.array([], dtype=jnp.int32)
    condition = jnp.array([], dtype=jnp.bool_)

    result = xnp.update_on_condition(original, indices, condition, -1.0)

    assert jnp.array_equal(result.id, original.id)
    assert jnp.array_equal(result.value, original.value)


def test_update_on_condition_pytree_shared_resolution_and_values():
    # Author: tinker495. Verify xnp.update_on_condition shares a single first-True-wins
    # index resolution across mixed PyTrees (Xtructurable + arrays + None), supports
    # tuple advanced indices, per-leaf or scalar values_to_set, unique_indices=True,
    # jax.jit, and rejects mismatched structures or batch shapes.
    dc = _make_simple_default((5,))
    arr1 = jnp.zeros((5,), dtype=jnp.int32)
    arr2 = jnp.zeros((5, 2), dtype=jnp.float32)
    target = (dc, arr1, arr2, None)

    indices = jnp.array([1, 1, 3, 1], dtype=jnp.int32)
    condition = jnp.array([False, True, True, True])
    dc_upd = SimpleData(
        id=jnp.array([10, 20, 30, 40], dtype=jnp.uint32),
        value=jnp.array([1.0, 2.0, 3.0, 4.0], dtype=jnp.float32),
    )
    arr1_upd = jnp.array([11, 22, 33, 44], dtype=jnp.int32)
    values = (dc_upd, arr1_upd, 9.0, None)

    # 4 primitive array leaves: 1 shared first-True scatter + 4 leaf scatters = 5 total.
    dense_ir = (
        jax.jit(lambda o, i, c, v: xnp.update_on_condition(o, i, c, v))
        .lower(target, indices, condition, values)
        .as_text()
    )
    assert dense_ir.count('"stablehlo.scatter"') == 5

    res_dc, res_a1, res_a2, res_opt = jax.jit(
        lambda o, i, c, v: xnp.update_on_condition(o, i, c, v)
    )(target, indices, condition, values)
    assert jnp.array_equal(res_dc.id, jnp.array([0, 20, 0, 30, 0], dtype=jnp.uint32))
    assert jnp.array_equal(res_dc.value, jnp.array([0.0, 2.0, 0.0, 3.0, 0.0], dtype=jnp.float32))
    assert jnp.array_equal(res_a1, jnp.array([0, 22, 0, 33, 0], dtype=jnp.int32))
    assert jnp.array_equal(
        res_a2,
        jnp.array(
            [[0.0, 0.0], [9.0, 9.0], [0.0, 0.0], [9.0, 9.0], [0.0, 0.0]],
            dtype=jnp.float32,
        ),
    )
    assert res_opt is None

    # Sparse unsigned path computes argsort once across the whole PyTree.
    big_target = (
        _make_simple_default((32,)),
        jnp.zeros((32,), dtype=jnp.int32),
        jnp.zeros((32, 2), dtype=jnp.float32),
        None,
    )
    sparse_idx = jnp.array([2, 2], dtype=jnp.uint32)
    sparse_cond = jnp.array([True, True])
    sparse_vals = (dc_upd[:2], jnp.array([7, 8], dtype=jnp.int32), 3.0, None)
    sparse_ir = (
        jax.jit(lambda o, i, c, v: xnp.update_on_condition(o, i, c, v))
        .lower(big_target, sparse_idx, sparse_cond, sparse_vals)
        .as_text()
    )
    assert sparse_ir.count('"stablehlo.sort"') == 1
    assert sparse_ir.count('"stablehlo.scatter"') == 5

    # Single broadcast scalar and unique_indices=True across tuple PyTree.
    b_dc, b_a1, b_a2, _ = xnp.update_on_condition(
        target,
        jnp.array([0, 4], dtype=jnp.int32),
        jnp.array([True, True]),
        5.0,
        unique_indices=True,
    )
    assert jnp.array_equal(b_dc.id, jnp.array([5, 0, 0, 0, 5], dtype=jnp.uint32))
    assert jnp.array_equal(b_a1, jnp.array([5, 0, 0, 0, 5], dtype=jnp.int32))
    assert jnp.array_equal(b_a2[4], jnp.array([5.0, 5.0], dtype=jnp.float32))

    # Advanced tuple indexing over mixed 2D batch PyTree.
    vec2 = VectorData.default((2, 3)).replace(position=jnp.zeros((2, 3, 3), dtype=jnp.float32))
    grid2 = jnp.zeros((2, 3), dtype=jnp.int32)
    u_vec2, u_grid2 = xnp.update_on_condition(
        (vec2, grid2),
        (jnp.array([0, 1, 0]), jnp.array([1, 2, 1])),
        jnp.array([False, True, True]),
        (7.0, jnp.array([10, 20, 30], dtype=jnp.int32)),
    )
    assert jnp.array_equal(u_vec2.position[0, 1], jnp.array([7.0, 7.0, 7.0], dtype=jnp.float32))
    assert u_grid2[0, 1] == 30 and u_grid2[1, 2] == 20

    with pytest.raises(TypeError):
        xnp.update_on_condition(target, indices, condition, [dc_upd, arr1_upd, 9.0, None])
    with pytest.raises(TypeError):
        xnp.update_on_condition(
            (arr1, arr2), indices, condition, (dc_upd, jnp.ones((4, 2), dtype=jnp.float32))
        )
    with pytest.raises(ValueError):
        xnp.update_on_condition((dc, jnp.zeros((4,), dtype=jnp.int32)), indices, condition, 1.0)
    with pytest.raises(ValueError):
        xnp.update_on_condition((), indices, condition, 1.0)
    with pytest.raises(ValueError):
        xnp.update_on_condition(target, (), condition, 1.0)


@pytest.mark.parametrize("unique_indices", [False, True])
def test_update_on_condition_narrow_uint8_no_sentinel_wraparound(unique_indices):
    # Author: tinker495. Regression test for EC13: at N=256 with uint8 indices,
    # invalid_index=256 must not wrap to 0 and overwrite arr[0] when condition is False.
    arr = jnp.arange(1, 257, dtype=jnp.int32)
    indices = jnp.array([10, 20, 255], dtype=jnp.uint8)
    condition = jnp.array([False, False, False], dtype=jnp.bool_)
    values = jnp.array([999, 888, 777], dtype=jnp.int32)

    out = xnp.update_on_condition(arr, indices, condition, values, unique_indices=unique_indices)
    assert jnp.array_equal(out, arr)
    assert int(out[0]) == 1

    # All-256 updates with uint8 indices must not wrap sentinel_value=256 -> 0.
    all_idx = jnp.arange(256, dtype=jnp.uint8)
    all_cond = jnp.ones((256,), dtype=jnp.bool_)
    all_vals = jnp.arange(1000, 1256, dtype=jnp.int32)
    out_all = xnp.update_on_condition(
        arr, all_idx, all_cond, all_vals, unique_indices=unique_indices
    )
    assert jnp.array_equal(out_all, all_vals)

    # Signed int8 at N=128 must not wrap invalid_index=128 -> -128.
    arr128 = jnp.arange(1, 129, dtype=jnp.int32)
    out128 = xnp.update_on_condition(
        arr128,
        jnp.array([0, 5], dtype=jnp.int8),
        jnp.array([False, False], dtype=jnp.bool_),
        jnp.array([777, 888], dtype=jnp.int32),
        unique_indices=unique_indices,
    )
    assert jnp.array_equal(out128, arr128)


@pytest.mark.parametrize("unique_indices", [False, True])
def test_update_on_condition_oob_tuple_coords_dropped_not_clipped(unique_indices):
    # Author: tinker495. Regression test for EC13: out-of-bounds multi-dimensional
    # tuple coordinates must be ignored (dropped) instead of mode="clip" writing
    # onto live boundary cells or stealing first-True priority.
    arr = jnp.arange(12, dtype=jnp.int32).reshape(3, 4)
    rows = jnp.array([5, -1, 1, 2], dtype=jnp.int32)
    cols = jnp.array([0, 2, 7, 1], dtype=jnp.int32)
    condition = jnp.array([True, True, True, True], dtype=jnp.bool_)
    values = jnp.array([100, 200, 300, 400], dtype=jnp.int32)

    out = xnp.update_on_condition(
        arr, (rows, cols), condition, values, unique_indices=unique_indices
    )
    expected = arr.at[2, 1].set(400)
    assert jnp.array_equal(out, expected)

    if not unique_indices:
        # An OOB coordinate (5, 0) that previously clipped to (2, 0) must not steal
        # first-True priority from a later valid update targeting (2, 0).
        rows2 = jnp.array([5, 2], dtype=jnp.int32)
        cols2 = jnp.array([0, 0], dtype=jnp.int32)
        out2 = xnp.update_on_condition(
            arr,
            (rows2, cols2),
            jnp.array([True, True], dtype=jnp.bool_),
            jnp.array([999, 555], dtype=jnp.int32),
        )
        assert jnp.array_equal(out2, arr.at[2, 0].set(555))
