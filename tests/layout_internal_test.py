"""Packed storage byte counts across supported widths and invalid inputs."""

import jax.numpy as jnp
import pytest

from xtructure.core.layout.bitpack import packed_num_bytes, to_uint8


@pytest.mark.parametrize("active_bits", range(1, 9))
def test_packed_num_bytes_matches_to_uint8_byte_widths(active_bits):
    # Author: tinker495. Verify packed_num_bytes against the actual emitted length
    # of to_uint8 across 1..8-bit widths and lengths 0..16 so a re-specialization
    # for 1/2/4/8 bits cannot silently drift from the encoder's stored byte shape.
    dtype = jnp.bool_ if active_bits == 1 else jnp.uint8
    for num_values in range(0, 17):
        values = jnp.zeros((num_values,), dtype=dtype)
        encoded = to_uint8(values, active_bits=active_bits)
        assert packed_num_bytes(num_values, active_bits) == int(encoded.shape[0])


@pytest.mark.parametrize("active_bits", [9, 12, 16, 24, 27, 32])
def test_packed_num_bytes_matches_to_uint8_wide_widths(active_bits):
    # Author: tinker495. Check multi-byte widths (>8 bits) against to_uint8 output
    # length across block boundaries without mirroring packed_num_bytes' own lcm math.
    for num_values in (0, 1, 2, 7, 8, 9, 15, 16):
        values = jnp.zeros((num_values,), dtype=jnp.uint32)
        encoded = to_uint8(values, active_bits=active_bits)
        assert packed_num_bytes(num_values, active_bits) == int(encoded.shape[0])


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
