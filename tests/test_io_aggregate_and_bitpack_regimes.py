"""Tests for Aggregate Bitpack storage regimes, IO v1/v2 roundtrips, and unpacked accessors."""

import chex
import jax.numpy as jnp
import numpy as np
import pytest

from xtructure import FieldDescriptor, Xtructurable, io
from xtructure.io.io import _AGGREGATE_KEY

# Module-level classes covering all 6 `_aggregate_storage` bit-width regimes so
# `io.load(path)` without explicit `cls=` can resolve them via importlib.


class Regime1To8(Xtructurable, bitpack="aggregate"):
    # total_bits = 6 -> uint8, ()
    a: FieldDescriptor.tensor(dtype=jnp.uint8, shape=(2,), bits=3, fill_value=0)


class Regime9To16(Xtructurable, bitpack="aggregate"):
    # total_bits = 13 -> uint16, ()
    a: FieldDescriptor.scalar(dtype=jnp.uint8, bits=5, default=0)
    b: FieldDescriptor.scalar(dtype=jnp.uint8, bits=8, default=0)


class Regime33To48(Xtructurable, bitpack="aggregate"):
    # total_bits = 40 -> uint16, (3, 1); v1 stores 1 u32 + 1 tail byte (5 bytes),
    # leaving byte 5 unused so raw high bits trigger v2 serialization.
    a: FieldDescriptor.tensor(dtype=jnp.uint8, shape=(8,), bits=5, fill_value=0)


class Regime65To72(Xtructurable, bitpack="aggregate"):
    # total_bits = 69 -> uint8, (3, 3)
    a: FieldDescriptor.tensor(dtype=jnp.uint8, shape=(23,), bits=3, fill_value=0)


class RegimeMod64Byte(Xtructurable, bitpack="aggregate"):
    # total_bits = 100 (100 % 64 = 36 in 33..48) -> uint8, (13, 1)
    a: FieldDescriptor.tensor(dtype=jnp.uint8, shape=(25,), bits=4, fill_value=0)


class RegimeDefaultU32Single(Xtructurable, bitpack="aggregate"):
    # total_bits = 24 -> default uint32, (1, 1)
    a: FieldDescriptor.tensor(dtype=jnp.uint8, shape=(4,), bits=6, fill_value=0)


class RegimeDefaultU32Multi(Xtructurable, bitpack="aggregate"):
    # total_bits = 56 -> default uint32, (2, 1)
    a: FieldDescriptor.tensor(dtype=jnp.uint8, shape=(8,), bits=7, fill_value=0)


class MixedPackedAndPlain(Xtructurable, bitpack="field"):
    # Field-level packed tensor alongside a plain field for set_unpacked/from_unpacked tests.
    codes: FieldDescriptor.packed_tensor(unpacked_dtype=jnp.uint8, shape=(5,), packed_bits=3)
    flags: FieldDescriptor.packed_tensor(unpacked_dtype=jnp.bool_, shape=(6,), packed_bits=1)
    tag: FieldDescriptor.scalar(dtype=jnp.uint32, default=42)


def _python_little_endian_bitstream(
    field_values_and_bits: list[tuple[np.ndarray, int]], storage_bytes: int
) -> np.ndarray:
    """Independent pure-Python bit-packing oracle producing little-endian bytes."""
    acc = 0
    bit_pos = 0
    for values, bits in field_values_and_bits:
        mask = (1 << bits) - 1
        for raw in np.asarray(values).reshape(-1):
            acc |= (int(raw) & mask) << bit_pos
            bit_pos += bits
    return np.frombuffer(acc.to_bytes(storage_bytes, byteorder="little"), dtype=np.uint8)


@pytest.mark.parametrize(
    ("cls", "expected_dtype", "expected_shape", "expected_bits"),
    [
        (Regime1To8, np.dtype("uint8"), (), 6),
        (Regime9To16, np.dtype("uint16"), (), 13),
        (Regime33To48, np.dtype("uint16"), (3, 1), 40),
        (Regime65To72, np.dtype("uint8"), (3, 3), 69),
        (RegimeMod64Byte, np.dtype("uint8"), (13, 1), 100),
        (RegimeDefaultU32Single, np.dtype("uint32"), (1, 1), 24),
        (RegimeDefaultU32Multi, np.dtype("uint32"), (2, 1), 56),
    ],
)
def test_all_six_aggregate_storage_regimes_match_python_bitstream_and_io(
    tmp_path, cls, expected_dtype, expected_shape, expected_bits
):
    # Author: tinker495. Exercise every branch of `_aggregate_storage` against an
    # independent pure-Python little-endian bitstream oracle and verify lossless
    # packed IO roundtrips on both single and batched instances.
    schema = cls.bitpack_schema()
    assert schema["total_bits"] == expected_bits
    assert schema["storage_dtype"] == expected_dtype.name
    assert schema["storage_intrinsic_shape"] == expected_shape

    rng = np.random.default_rng(expected_bits)
    for batch_shape in ((), (3,)):
        kwargs = {}
        fields_meta = schema["fields"]
        for field_info in fields_meta:
            name = field_info["path"]
            bits = int(field_info["bits"])
            unpacked_shape = tuple(field_info["unpacked_shape"])
            vals = rng.integers(0, 1 << bits, size=batch_shape + unpacked_shape, dtype=np.uint8)
            kwargs[name] = jnp.asarray(vals, dtype=jnp.uint8)
        instance = cls(**kwargs)
        packed = instance.packed
        assert packed.words.dtype == expected_dtype
        assert packed.words.shape == batch_shape + expected_shape

        # Compare every row's little-endian wire bytes against the Python oracle.
        storage_bytes = int(schema["storage_bytes"])
        words_np = np.ascontiguousarray(
            np.asarray(packed.words), dtype=expected_dtype.newbyteorder("<")
        )
        raw_bytes = words_np.view(np.uint8).reshape((-1, storage_bytes))
        n_rows = raw_bytes.shape[0]
        for row_idx in range(n_rows):
            row_fields = []
            for field_info in fields_meta:
                name = field_info["path"]
                bits = int(field_info["bits"])
                arr = np.asarray(kwargs[name])
                row_arr = arr if batch_shape == () else arr[row_idx]
                row_fields.append((row_arr, bits))
            expected_bytes = _python_little_endian_bitstream(row_fields, storage_bytes)
            np.testing.assert_array_equal(raw_bytes[row_idx], expected_bytes)

        # Roundtrip unpack and .as_original().
        chex.assert_trees_all_equal(packed.as_original(), instance)

        # Roundtrip packed archive save/load.
        path = tmp_path / f"{cls.__name__}_{len(batch_shape)}.npz"
        packed.save(str(path))
        loaded_packed = cls.Packed.load(str(path))
        chex.assert_trees_all_equal(loaded_packed, packed)
        chex.assert_trees_all_equal(loaded_packed.as_original(), instance)


def test_aggregate_io_v1_and_v2_wire_format_and_error_paths(tmp_path):
    # Author: tinker495. Clean aggregate instances must write backward-compatible
    # v1 keys (`words` + `tail`), whereas raw-constructed instances carrying nonzero
    # unused high bytes must automatically promote to `__xtructure_aggregate_v2__`
    # and roundtrip losslessly; malformed archives must fail loudly.
    clean = Regime33To48(
        a=jnp.array([[1, 2, 3, 4, 5, 6, 7, 8], [31, 0, 15, 7, 3, 1, 16, 20]], dtype=jnp.uint8)
    ).packed
    v1_path = tmp_path / "agg_v1.npz"
    clean.save(str(v1_path))
    with np.load(v1_path, allow_pickle=False) as archive:
        keys = set(archive.files)
        assert "words" in keys and "tail" in keys
        assert _AGGREGATE_KEY not in keys
    loaded_v1 = Regime33To48.Packed.load(str(v1_path))
    chex.assert_trees_all_equal(loaded_v1, clean)

    # Set unused trailing byte (byte 5 of the 6-byte uint16[3, 1] buffer) to 0xAB.
    raw = (
        np.ascontiguousarray(np.asarray(clean.words), dtype="<u2")
        .view(np.uint8)
        .reshape(2, 6)
        .copy()
    )
    raw[:, 5] = np.array([0xAB, 0xCD], dtype=np.uint8)
    dirty_words = jnp.asarray(raw.view("<u2").reshape(clean.words.shape))
    dirty = Regime33To48.Packed(words=dirty_words)

    v2_path = tmp_path / "agg_v2.npz"
    dirty.save(str(v2_path))
    with np.load(v2_path, allow_pickle=False) as archive:
        keys = set(archive.files)
        assert _AGGREGATE_KEY in keys
        assert "words" not in keys and "tail" not in keys
    loaded_v2 = Regime33To48.Packed.load(str(v2_path))
    chex.assert_trees_all_equal(loaded_v2, dirty)
    # Active logical bits must still decode identically despite dirty trailing high bits.
    chex.assert_trees_all_equal(loaded_v2.as_original(), clean.as_original())

    # Mixed v1 + v2 archive must raise ValueError.
    mixed_path = tmp_path / "agg_mixed.npz"
    with (
        np.load(v1_path, allow_pickle=False) as v1_arc,
        np.load(v2_path, allow_pickle=False) as v2_arc,
    ):
        merged = {**dict(v1_arc), _AGGREGATE_KEY: v2_arc[_AGGREGATE_KEY]}
    np.savez_compressed(mixed_path, **merged)
    with pytest.raises(ValueError, match="Mixed v1 and v2"):
        Regime33To48.Packed.load(str(mixed_path))

    # Missing aggregate key must raise KeyError.
    missing_path = tmp_path / "agg_missing.npz"
    with np.load(v1_path, allow_pickle=False) as v1_arc:
        dropped = {k: v for k, v in v1_arc.items() if k != "tail"}
    np.savez_compressed(missing_path, **dropped)
    with pytest.raises(KeyError, match="Missing aggregate field"):
        Regime33To48.Packed.load(str(missing_path))

    # Wrong storage dtype in v2 archive must raise TypeError before JAX narrowing.
    wrong_dtype_path = tmp_path / "agg_bad_dtype.npz"
    with np.load(v2_path, allow_pickle=False) as v2_arc:
        bad_dtype = dict(v2_arc)
        bad_dtype[_AGGREGATE_KEY] = bad_dtype[_AGGREGATE_KEY].astype(np.uint32)
    np.savez_compressed(wrong_dtype_path, **bad_dtype)
    with pytest.raises(TypeError, match="expected dtype"):
        Regime33To48.Packed.load(str(wrong_dtype_path))

    # Mismatched batch shapes between `words` and `tail` must raise ValueError.
    bad_batch_path = tmp_path / "agg_bad_batch.npz"
    with np.load(v1_path, allow_pickle=False) as v1_arc:
        bad_batch = dict(v1_arc)
        bad_batch["tail"] = bad_batch["tail"][:1]
    np.savez_compressed(bad_batch_path, **bad_batch)
    with pytest.raises(ValueError, match="different batch shapes"):
        Regime33To48.Packed.load(str(bad_batch_path))


def test_io_load_without_cls_and_cls_mismatch_errors(tmp_path):
    # Author: tinker495. Verify `io.load(path)` resolves module-level classes
    # automatically without `cls=`, while mismatched or non-Xtructurable `cls=` raises TypeError.
    orig = Regime9To16(a=jnp.uint8(19), b=jnp.uint8(211))
    path = tmp_path / "regime9to16.npz"
    io.save(str(path), orig)

    loaded_auto = io.load(str(path))
    assert type(loaded_auto) is Regime9To16
    chex.assert_trees_all_equal(loaded_auto, orig)

    with pytest.raises(TypeError, match="Loaded instance metadata is for"):
        io.load(str(path), cls=Regime1To8)

    with pytest.raises(TypeError, match="Expected an Xtructurable subclass"):
        io.load(str(path), cls=int)  # type: ignore[arg-type]


def test_set_unpacked_and_from_unpacked_partial_and_error_contracts():
    # Author: tinker495. Verify partial updates via `set_unpacked` and partial
    # construction via `from_unpacked` preserve untouched fields/defaults, and
    # reject unknown or non-packed fields explicitly.
    codes = jnp.array([[1, 2, 3, 4, 5], [7, 6, 5, 4, 0]], dtype=jnp.uint8)
    flags = jnp.array(
        [[True, False, True, False, True, False], [False, True, False, True, False, True]],
        dtype=jnp.bool_,
    )

    partial = MixedPackedAndPlain.from_unpacked(shape=(2,), codes=codes)
    chex.assert_trees_all_equal(partial.codes_unpacked, codes)
    chex.assert_trees_all_equal(partial.flags_unpacked, jnp.zeros((2, 6), dtype=jnp.bool_))
    assert jnp.array_equal(partial.tag, jnp.array([42, 42], dtype=jnp.uint32))

    updated = partial.set_unpacked(flags=flags)
    chex.assert_trees_all_equal(updated.codes_unpacked, codes)
    chex.assert_trees_all_equal(updated.flags_unpacked, flags)
    assert jnp.array_equal(updated.tag, jnp.array([42, 42], dtype=jnp.uint32))

    with pytest.raises(KeyError, match="Unknown field"):
        partial.set_unpacked(nonexistent=codes)
    with pytest.raises(KeyError, match="Unknown field"):
        MixedPackedAndPlain.from_unpacked(shape=(2,), nonexistent=codes)
    with pytest.raises(TypeError, match="not a packed field"):
        partial.set_unpacked(tag=jnp.array([1, 2], dtype=jnp.uint32))
