"""Xtructure Layout Interface."""

from __future__ import annotations

from importlib import import_module
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .instance_layout import get_instance_layout as get_instance_layout
    from .type_layout import get_type_layout as get_type_layout

__all__ = ["get_instance_layout", "get_type_layout"]

_EXPORTS: dict[str, tuple[str, str]] = {
    "get_instance_layout": (".instance_layout", "get_instance_layout"),
    "get_type_layout": (".type_layout", "get_type_layout"),
}


def __getattr__(name: str) -> Any:
    target = _EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module_name, attr_name = target
    module = import_module(module_name, __name__)
    value = getattr(module, attr_name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
