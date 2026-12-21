"""Tests for target_platform resolution and multi-device sharding contracts."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import pytest
from jax.sharding import AbstractDevice, AbstractMesh, AxisType, Mesh, NamedSharding
from jax.sharding import PartitionSpec as P

from tests.testdata import HashValueAB, PointU32x2
from xtructure import HashTable
from xtructure import numpy as xnp
from xtructure.core import target_platform


@pytest.mark.parametrize("platform", ["gpu", "tpu", "cpu"])
def test_target_platform_prefers_active_abstract_mesh(platform):
    # Author: tinker495. Offline compilation selects kernels via target_platform();
    # an active AbstractMesh must take precedence over jax.default_device and host backend.
    abstract_device = AbstractDevice(
        device_kind=f"simulated-{platform}",
        num_cores=None,
        platform=platform,
    )
    mesh = AbstractMesh((1,), ("x",), abstract_device=abstract_device)
    with jax.default_device(jax.devices("cpu")[0]):
        with jax.sharding.use_abstract_mesh(mesh):
            assert target_platform() == platform


def test_target_platform_uses_default_device_and_host_fallback():
    # Author: tinker495. Without an AbstractMesh, target_platform() must honor
    # jax.default_device (both Device objects and platform strings) and fall back
    # to jax.default_backend() when unset.
    assert target_platform() == jax.default_backend()

    cpu_device = jax.devices("cpu")[0]
    with jax.default_device(cpu_device):
        assert target_platform() == "cpu"

    with jax.default_device("cpu"):
        assert target_platform() == "cpu"


@pytest.mark.multi_device
def test_xnp_out_sharding_forwarding_on_arrays_and_dataclass_rejection():
    # Author: tinker495. Verify xnp array wrappers forward `out_sharding` to jax.numpy
    # across 4 simulated CPU devices with exact value parity against unsharded jnp,
    # while rejecting `out_sharding` on Xtructurable inputs with TypeError.
    devices = jax.devices()
    assert len(devices) >= 4, f"Expected >=4 devices via XLA_FLAGS, got {len(devices)}"

    mesh = Mesh(devices[:4], ("x",), axis_types=(AxisType.Explicit,))
    sharded_1d = NamedSharding(mesh, P("x"))

    host_arr = jnp.arange(16, dtype=jnp.int32)
    host_idx = jnp.array([15, 0, 7, 3, 12, 5, 1, 9], dtype=jnp.int32)
    host_2d = jnp.arange(16, dtype=jnp.int32).reshape(4, 4)
    host_idx_2d = jnp.array([[3, 2, 1, 0], [0, 1, 2, 3], [2, 0, 3, 1], [1, 3, 0, 2]], jnp.int32)
    host_small = jnp.arange(4, dtype=jnp.int32)

    with jax.set_mesh(mesh):
        arr = jax.device_put(host_arr, sharded_1d)
        idx = jax.device_put(host_idx, sharded_1d)
        arr_2d = jax.device_put(host_2d, NamedSharding(mesh, P("x", None)))
        idx_2d = jax.device_put(host_idx_2d, NamedSharding(mesh, P("x", None)))
        small = jax.device_put(host_small, sharded_1d)

        taken = xnp.take(arr, idx, axis=0, out_sharding=P("x"))
        assert taken.sharding.spec == P("x")
        assert jnp.array_equal(taken, jnp.take(host_arr, host_idx, axis=0))

        taken_along = xnp.take_along_axis(arr_2d, idx_2d, axis=1, out_sharding=P("x", None))
        assert taken_along.sharding.spec == P("x", None)
        assert jnp.array_equal(taken_along, jnp.take_along_axis(host_2d, host_idx_2d, axis=1))

        reshaped = xnp.reshape(arr, (4, 4), out_sharding=P("x", None))
        assert reshaped.sharding.spec == P("x", None)
        assert jnp.array_equal(reshaped, host_arr.reshape(4, 4))

        raveled = xnp.ravel(arr_2d, out_sharding=P("x"))
        assert raveled.sharding.spec == P("x")
        assert jnp.array_equal(raveled, host_2d.ravel())

        repeated = xnp.repeat(small, 2, axis=0, out_sharding=P("x"))
        assert repeated.sharding.spec == P("x")
        assert jnp.array_equal(repeated, jnp.repeat(host_small, 2, axis=0))

        full_out = xnp.full_like(arr, 7, out_sharding=P("x"))
        assert full_out.sharding.spec == P("x")
        assert jnp.array_equal(full_out, jnp.full_like(host_arr, 7))

        zeros_out = xnp.zeros_like(arr, out_sharding=P("x"))
        assert zeros_out.sharding.spec == P("x")
        assert jnp.array_equal(zeros_out, jnp.zeros_like(host_arr))

        ones_out = xnp.ones_like(arr, out_sharding=P("x"))
        assert ones_out.sharding.spec == P("x")
        assert jnp.array_equal(ones_out, jnp.ones_like(host_arr))

    pts = PointU32x2.default((8,))
    with pytest.raises(TypeError, match="out_sharding"):
        xnp.take(pts, jnp.arange(4), axis=0, out_sharding=P("x"))
    with pytest.raises(TypeError, match="out_sharding"):
        xnp.reshape(pts, (2, 4), out_sharding=P("x"))
    with pytest.raises(TypeError, match="out_sharding"):
        xnp.zeros_like(pts, out_sharding=P("x"))


@pytest.mark.multi_device
def test_xnp_and_hashtable_sharded_parity_across_four_devices():
    # Author: tinker495. Confirm Xtructurable batch ops and HashTable parallel
    # insert/lookup over 4-way sharded inputs match unsharded single-device results.
    devices = jax.devices()
    assert len(devices) >= 4, f"Expected >=4 devices via XLA_FLAGS, got {len(devices)}"

    mesh = Mesh(devices[:4], ("x",))
    sharding_1d = NamedSharding(mesh, P("x"))
    replicated = NamedSharding(mesh, P())

    pts_a = PointU32x2(
        x=jnp.arange(16, dtype=jnp.uint32),
        y=jnp.arange(100, 116, dtype=jnp.uint32),
    )
    pts_b = PointU32x2(
        x=jnp.arange(200, 216, dtype=jnp.uint32),
        y=jnp.arange(300, 316, dtype=jnp.uint32),
    )
    cond = (jnp.arange(16) % 2) == 0
    gather_idx = jnp.array([15, 11, 7, 3, 12, 8, 4, 0], dtype=jnp.int32)

    sharded_a = jax.device_put(pts_a, sharding_1d)
    sharded_b = jax.device_put(pts_b, sharding_1d)
    sharded_cond = jax.device_put(cond, sharding_1d)
    sharded_idx = jax.device_put(gather_idx, sharding_1d)

    where_ref = xnp.where(cond, pts_a, pts_b)
    where_sharded = xnp.where(sharded_cond, sharded_a, sharded_b)
    assert jnp.array_equal(where_sharded.x, where_ref.x)
    assert jnp.array_equal(where_sharded.y, where_ref.y)

    take_ref = xnp.take(pts_a, gather_idx, axis=0)
    take_sharded = xnp.take(sharded_a, sharded_idx, axis=0)
    assert jnp.array_equal(take_sharded.x, take_ref.x)
    assert jnp.array_equal(take_sharded.y, take_ref.y)

    concat_ref = xnp.concat([pts_a, pts_b], axis=0)
    concat_sharded = xnp.concat([sharded_a, sharded_b], axis=0)
    assert jnp.array_equal(concat_sharded.x, concat_ref.x)
    assert jnp.array_equal(concat_sharded.y, concat_ref.y)

    keys = HashValueAB.random((32,), key=jax.random.PRNGKey(42))
    sharded_keys = jax.device_put(keys, sharding_1d)
    tbl_ref = HashTable.build(HashValueAB, seed=11, capacity=128)
    tbl_sharded = jax.device_put(HashTable.build(HashValueAB, seed=11, capacity=128), replicated)

    tbl_ref, ins_ref, _, idx_ref = tbl_ref.parallel_insert(keys)
    tbl_sharded, ins_sharded, _, idx_sharded = tbl_sharded.parallel_insert(sharded_keys)
    assert jnp.array_equal(ins_sharded, ins_ref)
    assert jnp.array_equal(idx_sharded.index, idx_ref.index)

    lu_ref, found_ref = tbl_ref.lookup_parallel(keys)
    lu_sharded, found_sharded = tbl_sharded.lookup_parallel(sharded_keys)
    assert jnp.array_equal(found_sharded, found_ref)
    assert jnp.array_equal(lu_sharded.index, lu_ref.index)
