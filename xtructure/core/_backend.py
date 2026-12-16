"""Trace-time platform selection for container kernels."""

import jax


def target_platform() -> str:
    """Prefer the trace's mesh over the host device for offline lowering."""
    device = jax.sharding.get_abstract_mesh().abstract_device
    if device is not None:
        return device.platform

    default = jax.default_device.value
    if default is None:
        return jax.default_backend()
    return default if isinstance(default, str) else default.platform
