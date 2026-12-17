"""Core public facade for xtructure."""

from __future__ import annotations

from importlib import import_module
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from . import xtructure_numpy as xtructure_numpy
    from ._backend import target_platform as target_platform
    from .dataclass import base_dataclass as base_dataclass
    from .field_descriptor_utils import clone_field_descriptor as clone_field_descriptor
    from .field_descriptors import FieldDescriptor as FieldDescriptor
    from .protocol import Xtructurable as Xtructurable
    from .structuredtype import StructuredType as StructuredType

__all__ = [
    "Xtructurable",
    "StructuredType",
    "base_dataclass",
    "FieldDescriptor",
    "clone_field_descriptor",
    "target_platform",
    "xtructure_numpy",
]

_EXPORTS: dict[str, tuple[str, str | None]] = {
    "Xtructurable": (".protocol", "Xtructurable"),
    "StructuredType": (".structuredtype", "StructuredType"),
    "base_dataclass": (".dataclass", "base_dataclass"),
    "FieldDescriptor": (".field_descriptors", "FieldDescriptor"),
    "clone_field_descriptor": (".field_descriptor_utils", "clone_field_descriptor"),
    "target_platform": ("._backend", "target_platform"),
    "xtructure_numpy": (".xtructure_numpy", None),
}


def __getattr__(name: str) -> Any:
    target = _EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module_name, attr_name = target
    module = import_module(module_name, __name__)
    value = module if attr_name is None else getattr(module, attr_name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
