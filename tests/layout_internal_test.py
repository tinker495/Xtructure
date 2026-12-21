"""Packed storage byte counts across supported widths and invalid inputs."""

import math

import jax.numpy as jnp
import pytest

from xtructure.core.layout.bitpack import from_uint8, packed_num_bytes, to_uint8


@pytest.mark.parametrize("active_bits", range(1, 33))
@pytest.mark.parametrize("num_values", [0, 1, 2, 7, 8, 9, 15, 16, 31, 54, 100, 4096])
def test_packed_num_bytes_matches_block_formula(num_values, active_bits):
    """Byte count is the smallest block-aligned byte multiple holding all active bits.

    The historical special cases for 1 / 8 / 2 / 4 bits were exactly this
    formula; the guard keeps a re-specialisation from changing stored shapes.
    """
    # Author: tinker495. Preserve full 1..32-bit and long-length (31, 54, 100, 4096)
    # coverage anchored to an independent byte-alignment oracle: ceil(width * length / 8)
    # rounded up to the whole-block byte multiple (active_bits // gcd(active_bits, 8)).
    min_bytes = (num_values * active_bits + 7) // 8
    block_align_bytes = active_bits // math.gcd(active_bits, 8)
    expected = ((min_bytes + block_align_bytes - 1) // block_align_bytes) * block_align_bytes
    assert packed_num_bytes(num_values, active_bits) == expected


@pytest.mark.parametrize("active_bits", range(1, 9))
def test_packed_num_bytes_matches_to_uint8_byte_widths(active_bits):
    # Author: tinker495. Verify packed_num_bytes agrees with to_uint8/from_uint8
    # across 1..8-bit widths and lengths 0..16 as an additional encoder parity check
    # so a re-specialization for 1/2/4/8 bits cannot drift from the stored byte shape.
    mask = (1 << active_bits) - 1
    for num_values in range(0, 17):
        if active_bits == 1:
            values = (jnp.arange(num_values, dtype=jnp.uint8) & jnp.uint8(1)).astype(jnp.bool_)
        else:
            values = jnp.arange(num_values, dtype=jnp.uint8) & jnp.uint8(mask)
        encoded = to_uint8(values, active_bits=active_bits)
        assert packed_num_bytes(num_values, active_bits) == int(encoded.shape[0])
        decoded = from_uint8(encoded, (num_values,), active_bits=active_bits)
        assert jnp.array_equal(decoded, values)


@pytest.mark.parametrize("active_bits", [9, 12, 16, 24, 27, 32])
def test_packed_num_bytes_matches_to_uint8_wide_widths(active_bits):
    # Author: tinker495. Additional encoder roundtrip parity check for multi-byte
    # widths (>8 bits) across block boundaries alongside the full 1..32-bit oracle.
    mask = 0xFFFFFFFF if active_bits == 32 else (1 << active_bits) - 1
    for num_values in (0, 1, 2, 7, 8, 9, 15, 16):
        values = jnp.arange(num_values, dtype=jnp.uint32) & jnp.uint32(mask)
        encoded = to_uint8(values, active_bits=active_bits)
        assert packed_num_bytes(num_values, active_bits) == int(encoded.shape[0])
        decoded = from_uint8(encoded, (num_values,), active_bits=active_bits)
        assert jnp.array_equal(decoded, values)


@pytest.mark.parametrize(
    "num_values,active_bits,message",
    [
        (-1, 8, "non-negative"),
        (1, 0, "1-32"),
        (1, 33, "1-32"),
    ],
)
def test_packed_num_bytes_rejects_out_of_range(num_values, active_bits, message):
    with pytest.raises(ValueError, match=message):
        packed_num_bytes(num_values, active_bits)
