import chex
import jax
import jax.numpy as jnp
import numpy as np

from xtructure import FieldDescriptor, Xtructurable
from xtructure.core.layout.bitpack import packed_num_bytes, to_uint8


class PackedState(Xtructurable):
    # Store packed bytes, expose faces_unpacked and set_unpacked(faces=...)
    faces: FieldDescriptor.packed_tensor(
        unpacked_dtype=jnp.uint8,
        shape=(6, 9),
        packed_bits=3,
    )


class PackedBoolState(Xtructurable):
    flags: FieldDescriptor.packed_tensor(
        unpacked_dtype=jnp.bool_,
        shape=(17,),
        packed_bits=1,
    )


class WidePackedState(Xtructurable):
    values: FieldDescriptor.packed_tensor(
        unpacked_dtype=jnp.uint32,
        shape=(5,),
        packed_bits=27,
    )


def test_packed_tensor_logical_descriptor_storage_layout_shape():
    num_values = 6 * 9
    expected = packed_num_bytes(num_values, 3)
    descriptor = FieldDescriptor.packed_tensor(shape=(6, 9), packed_bits=3)

    assert descriptor.intrinsic_shape == (6, 9)
    assert PackedState.default_shape.faces == (expected,)


def test_packed_field_roundtrip_single():
    raw = jnp.arange(6 * 9, dtype=jnp.uint8).reshape((6, 9)) & jnp.uint8(7)
    state2 = PackedState.from_unpacked(faces=raw)

    assert state2.faces.dtype == jnp.uint8
    assert state2.faces.shape == (packed_num_bytes(6 * 9, 3),)
    chex.assert_trees_all_equal(state2.faces_unpacked, raw)


def test_packed_field_roundtrip_batched():
    raw = jnp.arange(2 * 6 * 9, dtype=jnp.uint8).reshape((2, 6, 9)) & jnp.uint8(7)
    state2 = PackedState.from_unpacked(shape=(2,), faces=raw)

    assert state2.faces.shape == (2, packed_num_bytes(6 * 9, 3))
    chex.assert_trees_all_equal(state2.faces_unpacked, raw)


def test_packed_bool_roundtrip():
    raw = jnp.array(np.random.RandomState(0).randint(0, 2, size=(17,)), dtype=jnp.bool_)
    state2 = PackedBoolState.from_unpacked(flags=raw)
    assert state2.flags.dtype == jnp.uint8
    chex.assert_trees_all_equal(state2.flags_unpacked, raw)


def test_packed_field_unpacks_on_host_without_device_transfer():
    raw = jnp.array(
        [0, 1, (1 << 26) - 1, (1 << 27) - 2, (1 << 27) - 1],
        dtype=jnp.uint32,
    )
    state = WidePackedState.from_unpacked(values=raw)
    host_state = jax.device_get(state)

    with jax.transfer_guard("disallow"):
        host_values = host_state.values_unpacked

    assert isinstance(host_values, np.ndarray)
    np.testing.assert_array_equal(host_values, np.asarray(raw))


class OddPackedBits3(Xtructurable):
    # 5 * 3 = 15 active bits inside 3 uint8 bytes (24 bits) -> 9 trailing bits.
    codes: FieldDescriptor.packed_tensor(unpacked_dtype=jnp.uint8, shape=(5,), packed_bits=3)


class PackedBits1Uint8(Xtructurable):
    flags: FieldDescriptor.packed_tensor(unpacked_dtype=jnp.uint8, shape=(17,), packed_bits=1)


class PackedBits1Uint32(Xtructurable):
    flags: FieldDescriptor.packed_tensor(unpacked_dtype=jnp.uint32, shape=(9,), packed_bits=1)


class OddAggregate6(Xtructurable, bitpack="aggregate"):
    # 6 active bits in uint8 () -> 2 inactive high bits.
    a: FieldDescriptor.tensor(dtype=jnp.uint8, shape=(2,), bits=3, fill_value=0)


class OddAggregate40(Xtructurable, bitpack="aggregate"):
    # 40 active bits in uint16 (3, 1) (48 bits) -> 8 inactive high bits.
    a: FieldDescriptor.tensor(dtype=jnp.uint8, shape=(8,), bits=5, fill_value=0)


def test_random_masks_inactive_trailing_bits_for_field_and_aggregate_bitpack():
    # Author: tinker495. Regression test for EC9: Xtructurable.random() must zero
    # inactive padding bits in packed fields and AggregateStorage so random states
    # equal and hash identically to their canonical repacked counterparts.
    for cls, field_name in (
        (OddPackedBits3, "codes"),
        (PackedBoolState, "flags"),
        (WidePackedState, "values"),
    ):
        for shape in ((), (8,)):
            rand_s = cls.random(shape=shape, key=jax.random.PRNGKey(123))
            unpacked = getattr(rand_s, f"{field_name}_unpacked")
            rebuilt = cls.from_unpacked(shape=shape, **{field_name: unpacked})
            chex.assert_trees_all_equal(rand_s, rebuilt)
            assert jnp.array_equal(rand_s.hash(), rebuilt.hash())

    for agg_cls in (OddAggregate6, OddAggregate40):
        for shape in ((), (8,)):
            rand_p = agg_cls.Packed.random(shape=shape, key=jax.random.PRNGKey(456))
            rebuilt_p = rand_p.as_original().packed
            chex.assert_trees_all_equal(rand_p, rebuilt_p)
            assert jnp.array_equal(rand_p.hash(), rebuilt_p.hash())


def test_packed_bits_1_host_and_device_unpack_dtype_parity():
    # Author: tinker495. Regression test for EC9: packed_bits=1 with non-bool
    # unpacked_dtype must unpack to that declared dtype on both device and host.
    for cls, expected_dtype, length in (
        (PackedBoolState, jnp.bool_, 17),
        (PackedBits1Uint8, jnp.uint8, 17),
        (PackedBits1Uint32, jnp.uint32, 9),
    ):
        raw = jnp.asarray(
            np.random.default_rng(7).integers(0, 2, size=length),
            dtype=expected_dtype,
        )
        state = cls.from_unpacked(flags=raw)
        device_unpacked = state.flags_unpacked
        host_unpacked = jax.device_get(state).flags_unpacked

        assert device_unpacked.dtype == jnp.dtype(expected_dtype)
        assert host_unpacked.dtype == np.dtype(expected_dtype)
        np.testing.assert_array_equal(np.asarray(device_unpacked), host_unpacked)
        np.testing.assert_array_equal(host_unpacked, np.asarray(raw))


class PackedBoolUint16Storage17(Xtructurable):
    # 17 active bits in (3,) uint16 byte-stream -> masks [255, 255, 1] in uint16.
    flags: FieldDescriptor.packed_tensor(
        storage_dtype=jnp.uint16,
        unpacked_dtype=jnp.bool_,
        shape=(17,),
        packed_bits=1,
    )


class PackedBoolUint16Storage16(Xtructurable):
    # 16 active bits in (2,) uint16 byte-stream -> exact byte multiple, masks [255, 255].
    flags: FieldDescriptor.packed_tensor(
        storage_dtype=jnp.uint16,
        unpacked_dtype=jnp.bool_,
        shape=(16,),
        packed_bits=1,
    )


def test_random_masks_byte_stream_for_wide_storage_dtype_packed_field():
    # Author: tinker495. Regression test for packed fields with storage_dtype wider
    # than uint8 (e.g. uint16): unpack_field reads each element as uint8, so
    # Xtructurable.random() must mask using uint8 byte-stream width (keeping all
    # logical bits including bits 9..16 active while zeroing upper storage bits >=8
    # and trailing inactive bits).
    for cls, num_bits, last_mask in (
        (PackedBoolUint16Storage17, 17, 0x01),
        (PackedBoolUint16Storage16, 16, 0xFF),
    ):
        rand_s = cls.random(shape=(64,), key=jax.random.PRNGKey(789))
        assert rand_s.flags.dtype == jnp.uint16
        assert jnp.all(rand_s.flags <= jnp.uint16(0xFF))
        assert jnp.all((rand_s.flags[..., -1] & ~jnp.uint16(last_mask)) == 0)

        unpacked = rand_s.flags_unpacked
        assert unpacked.shape == (64, num_bits)
        # Every logical bit position (including bits 9..16) must take both 0 and 1.
        assert bool(jnp.all(jnp.any(unpacked, axis=0)))
        assert bool(jnp.all(jnp.any(~unpacked, axis=0)))

        # Canonical byte-stream repacking cast to uint16 must match bit-for-bit.
        repacked = jax.vmap(lambda row: to_uint8(row, active_bits=1))(unpacked).astype(jnp.uint16)
        rebuilt = cls(flags=repacked)
        chex.assert_trees_all_equal(rand_s, rebuilt)
        assert jnp.array_equal(rand_s.hash(), rebuilt.hash())
