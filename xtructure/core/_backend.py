"""Trace-time platform selection for container kernels."""

import jax


def target_platform() -> str:
    """Resolve the platform from the active mesh, default device, or host.

    For offline compilation, enter the target mesh before tracing. Changing
    the lowering platform cannot change a Python branch in an existing trace.
    """
    device = jax.sharding.get_abstract_mesh().abstract_device
    if device is not None:
        return device.platform

    default = jax.default_device.value
    if default is None:
        return jax.default_backend()
    return default if isinstance(default, str) else default.platform
