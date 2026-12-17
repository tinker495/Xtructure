from dataclasses import fields

import chex
import jax.numpy as jnp
import pytest

from xtructure import FieldDescriptor, Xtructurable
from xtructure.core import aggregate_bitpack as aggregate_bitpack_module


class AggState(Xtructurable, bitpack="aggregate"):
    # 1-bit flags
    flags: FieldDescriptor.tensor(dtype=jnp.bool_, shape=(17,), bits=1, fill_value=False)
    # 3-bit values in [0,7]
    faces: FieldDescriptor.tensor(dtype=jnp.uint8, shape=(6, 9), bits=3, fill_value=0)
    # 12-bit values -> should unpack to uint32 by default
    codes: FieldDescriptor.tensor(dtype=jnp.uint16, shape=(5,), bits=12, fill_value=0)


def test_aggregate_pack_roundtrip_single():
    # Author: tinker495. These fields occupy 17 + 54*3 + 5*12 = 239 bits.
    # A single 30-byte array keeps all 239 bits without a separately tiled tail.
    s = AggState.default()
    s = s.replace(
        flags=jnp.array([True] * 17, dtype=jnp.bool_),
        faces=(jnp.arange(54, dtype=jnp.uint8).reshape((6, 9)) & jnp.uint8(7)),
        codes=jnp.array([1, 2, 4095, 17, 1234], dtype=jnp.uint16),
    )

    p = s.packed
    assert tuple(field.name for field in fields(p)) == ("words",)
    assert p.words.dtype == jnp.uint8
    assert p.words.shape == (30, 1)
    assert p.words.nbytes == 30

    u = p.unpacked
    chex.assert_trees_all_equal(u.flags, s.flags)
    chex.assert_trees_all_equal(u.faces, s.faces.astype(jnp.uint8))
    # codes should come back as uint32 by default for bits>8
    assert u.codes.dtype == jnp.uint32
    chex.assert_trees_all_equal(u.codes, s.codes.astype(jnp.uint32))

    # Reconstruction to original declared dtypes should pass validation.
    o = p.as_original()
    assert o.codes.dtype == jnp.uint16
    chex.assert_trees_all_equal(o, s)


def test_aggregate_pack_roundtrip_batched():
    s = AggState.default(shape=(2,))
    s = s.replace(
        flags=jnp.array([[True] * 17, [False] * 17], dtype=jnp.bool_),
        faces=jnp.stack(
            [
                (jnp.arange(54, dtype=jnp.uint8).reshape((6, 9)) & jnp.uint8(7)),
                (jnp.arange(54, dtype=jnp.uint8).reshape((6, 9)) & jnp.uint8(7)),
            ],
            axis=0,
        ),
        codes=jnp.array([[1, 2, 3, 4, 5], [4095, 0, 17, 32, 999]], dtype=jnp.uint16),
    )

    p = s.packed
    u = p.unpacked
    chex.assert_trees_all_equal(u.flags, s.flags)
    chex.assert_trees_all_equal(u.faces, s.faces.astype(jnp.uint8))
    chex.assert_trees_all_equal(u.codes, s.codes.astype(jnp.uint32))

    o = p.as_original()
    chex.assert_trees_all_equal(o, s)


class AggStateAuto(Xtructurable):
    # Same structure as AggState, but rely on auto aggregate activation (all fields have bits, no nesting)
    flags: FieldDescriptor.tensor(dtype=jnp.bool_, shape=(17,), bits=1, fill_value=False)
    faces: FieldDescriptor.tensor(dtype=jnp.uint8, shape=(6, 9), bits=3, fill_value=0)
    codes: FieldDescriptor.tensor(dtype=jnp.uint16, shape=(5,), bits=12, fill_value=0)


def test_generated_representations_validate_their_own_schema():
    # Author: tinker495. Packed storage and logical views have distinct declared
    # dtypes and shapes. Use the correct byte dtype in the shape case so a dtype
    # error cannot hide a failure to enforce the two storage axes.
    packed = AggState.Packed.default()
    with pytest.raises(TypeError, match="expected dtype"):
        packed.replace(words=packed.words.astype(jnp.int32))
    with pytest.raises(ValueError, match="expected trailing shape"):
        packed.replace(words=jnp.zeros((packed.words.size + 1,), dtype=jnp.uint8))
    view = packed.unpacked
    with pytest.raises(TypeError, match="expected dtype"):
        view.replace(codes=view.codes.astype(jnp.uint16))
    with pytest.raises(ValueError, match="expected trailing shape"):
        view.replace(codes=jnp.zeros((6,), dtype=jnp.uint32))


def test_original_validators_run_on_original_restore_not_packed_views():
    # Author: tinker495. The raw representations do not inherit logical value
    # validators; reconstructing an original, including a nested one, does.
    def nonzero(value):
        if jnp.any(value == 0):
            raise ValueError("zero code")

    class Codes(Xtructurable, bitpack="aggregate"):
        value: FieldDescriptor.tensor(dtype=jnp.uint16, shape=(4,), bits=12, validator=nonzero)

    class NestedCodes(Xtructurable, bitpack="aggregate"):
        codes: FieldDescriptor.scalar(dtype=Codes)

    packed = Codes.Packed.default()
    assert jnp.array_equal(packed.unpacked.value, jnp.zeros((4,), dtype=jnp.uint32))
    with pytest.raises(ValueError, match="zero code"):
        packed.as_original()
    nested = NestedCodes.Packed.default()
    assert nested.unpacked.codes.value.dtype == jnp.uint32
    with pytest.raises(ValueError, match="zero code"):
        nested.as_original()


def test_aggregate_auto_enabled_when_all_fields_have_bits():
    # Author: tinker495. Automatic and explicit packing must choose the same
    # physical words for identical fields so changing the mode does not alter IO.
    s = AggStateAuto.default()
    p = s.packed
    u = p.unpacked
    assert type(p) is AggStateAuto.Packed
    assert p.words.dtype == jnp.uint8
    assert p.words.shape == (30, 1)
    assert u.codes.dtype == jnp.uint32


def test_aggregate_unpack_dtype_policy_and_schema():
    # Author: tinker495. Consumers size buffers from the schema. Its word count,
    # storage axes and byte count must describe the only leaf in a packed row.
    s = AggState.default()
    p = s.packed
    u_default = p.unpack(dtype_policy="default")
    o_declared = p.unpack(dtype_policy="declared")
    assert u_default.__class__.__name__.endswith("Unpacked")
    assert o_declared.__class__.__name__ == "AggState"
    schema = AggState.bitpack_schema()
    assert schema["mode"] == "aggregate"
    assert tuple(AggState.Packed.default_shape._fields) == ("words",)
    assert schema["storage_intrinsic_shape"] == AggState.Packed.default_shape.words == (30, 1)
    assert schema["storage_dtype"] == "uint8"
    assert schema["words_len"] == 30
    assert schema["tail_bytes"] == 0
    assert schema["storage_bytes"] == p.words.nbytes == 30


def test_aggregate_unpack_field_partial():
    s = AggState.default(shape=(2,))
    s = s.replace(
        flags=jnp.array([[True] * 17, [False] * 17], dtype=jnp.bool_),
        faces=jnp.stack(
            [
                (jnp.arange(54, dtype=jnp.uint8).reshape((6, 9)) & jnp.uint8(7)),
                (jnp.arange(54, dtype=jnp.uint8).reshape((6, 9)) & jnp.uint8(7)),
            ],
            axis=0,
        ),
        codes=jnp.array([[1, 2, 3, 4, 5], [4095, 0, 17, 32, 999]], dtype=jnp.uint16),
    )
    p = s.packed

    # Decode only one field (full), without materializing all fields.
    faces = p.unpack_field("faces")
    chex.assert_trees_all_equal(faces, s.faces.astype(jnp.uint8))

    # Decode a subset of flattened indices for one field.
    idxs = jnp.array([0, 2, 4], dtype=jnp.int32)
    codes_subset = p.unpack_field("codes", indices=idxs)
    chex.assert_trees_all_equal(codes_subset, s.codes.astype(jnp.uint32)[:, [0, 2, 4]])

    # Works on batch-sliced packed objects too.
    p0 = p[0]
    faces0 = p0.unpack_field("faces")
    chex.assert_trees_all_equal(faces0, s.faces.astype(jnp.uint8)[0])


def test_aggregate_unpack_field_declared_dtype_uses_layout_cast_policy(monkeypatch):
    s = AggState.default()
    p = s.packed
    calls = []

    def fail_cast(value, declared_dtype, *, path, context):
        calls.append((value, declared_dtype, path, context))
        raise TypeError("sentinel cast failure")

    monkeypatch.setattr(aggregate_bitpack_module, "cast_declared_dtype", fail_cast)

    with pytest.raises(TypeError, match="sentinel cast failure"):
        p.unpack_field("codes", dtype_policy="declared")

    assert len(calls) == 1
    _, declared_dtype, path, context = calls[0]
    assert declared_dtype is jnp.uint16
    assert path == ("codes",)
    assert context == "unpacking AggStatePacked.codes"


class InnerState(Xtructurable):
    # 4-bit values
    a: FieldDescriptor.tensor(dtype=jnp.uint8, shape=(6,), bits=4, fill_value=0)
    # 12-bit values
    codes: FieldDescriptor.tensor(dtype=jnp.uint16, shape=(5,), bits=12, fill_value=0)


class OuterState(Xtructurable, bitpack="aggregate"):
    inner: FieldDescriptor.scalar(dtype=InnerState)
    flags: FieldDescriptor.tensor(dtype=jnp.bool_, shape=(7,), bits=1, fill_value=False)


def test_aggregate_nested_roundtrip_and_partial():
    s = OuterState.default(shape=(2,))
    s = s.replace(
        inner=InnerState(
            a=jnp.array([[1, 2, 3, 4, 5, 6], [7, 0, 1, 2, 3, 4]], dtype=jnp.uint8),
            codes=jnp.array([[1, 2, 3, 4, 5], [4095, 0, 17, 32, 999]], dtype=jnp.uint16),
        ),
        flags=jnp.array([[True] * 7, [False] * 7], dtype=jnp.bool_),
    )

    p = s.packed
    u = p.unpacked

    # Nested view should preserve structure.
    assert hasattr(u, "inner")
    chex.assert_trees_all_equal(u.flags, s.flags)
    chex.assert_trees_all_equal(u.inner.a, s.inner.a.astype(jnp.uint8))
    chex.assert_trees_all_equal(u.inner.codes, s.inner.codes.astype(jnp.uint32))

    # Declared reconstruction should match exactly (and pass validation).
    o = p.unpack(dtype_policy="declared")
    chex.assert_trees_all_equal(o, s)

    # Partial decode for nested leaf via dotted path.
    codes_subset = p.unpack_field("inner.codes", indices=[0, 2, 4])
    chex.assert_trees_all_equal(codes_subset, s.inner.codes.astype(jnp.uint32)[:, [0, 2, 4]])
