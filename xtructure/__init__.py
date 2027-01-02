"""Public API for xtructure."""

from __future__ import annotations

from importlib import import_module
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from . import io as io
    from . import numpy as numpy
    from .bgpq.bgpq import BGPQ as BGPQ
    from .core.dataclass import base_dataclass as base_dataclass
    from .core.display import BatchDisplayOptions as BatchDisplayOptions
    from .core.field_descriptor_utils import clone_field_descriptor as clone_field_descriptor
    from .core.field_descriptors import FieldDescriptor as FieldDescriptor
    from .core.protocol import Xtructurable as Xtructurable
    from .core.structuredtype import StructuredType as StructuredType
    from .hashtable.iceberg import (
        IcebergHashTable as IcebergHashTable,
    )
    from .hashtable.iceberg import (
        IcebergResolvedSlots as IcebergResolvedSlots,
    )
    from .hashtable.table import HashTable as HashTable
    from .hashtable.types import (
        HashIdx as HashIdx,
    )
    from .hashtable.types import (
        HashTableProbe as HashTableProbe,
    )
    from .hashtable.types import (
        ResolvedHashSlots as ResolvedHashSlots,
    )
    from .queue.queue import Queue as Queue
    from .stack.stack import Stack as Stack

__all__ = [
    "BGPQ",
    "BatchDisplayOptions",
    "HashTable",
    "IcebergHashTable",
    "IcebergResolvedSlots",
    "HashIdx",
    "HashTableProbe",
    "ResolvedHashSlots",
    "Queue",
    "Stack",
    "Xtructurable",
    "base_dataclass",
    "StructuredType",
    "FieldDescriptor",
    "clone_field_descriptor",
    "numpy",
    "io",
]

_EXPORTS: dict[str, tuple[str, str | None]] = {
    "BGPQ": (".bgpq.bgpq", "BGPQ"),
    "BatchDisplayOptions": (".core.display", "BatchDisplayOptions"),
    "HashTable": (".hashtable.table", "HashTable"),
    "IcebergHashTable": (".hashtable.iceberg", "IcebergHashTable"),
    "IcebergResolvedSlots": (".hashtable.iceberg", "IcebergResolvedSlots"),
    "HashIdx": (".hashtable.types", "HashIdx"),
    "HashTableProbe": (".hashtable.types", "HashTableProbe"),
    "ResolvedHashSlots": (".hashtable.types", "ResolvedHashSlots"),
    "Queue": (".queue.queue", "Queue"),
    "Stack": (".stack.stack", "Stack"),
    "Xtructurable": (".core.protocol", "Xtructurable"),
    "base_dataclass": (".core.dataclass", "base_dataclass"),
    "StructuredType": (".core.structuredtype", "StructuredType"),
    "FieldDescriptor": (".core.field_descriptors", "FieldDescriptor"),
    "clone_field_descriptor": (".core.field_descriptor_utils", "clone_field_descriptor"),
    "numpy": (".numpy", None),
    "io": (".io", None),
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
