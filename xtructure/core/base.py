"""Dependency-free runtime base marker for Xtructurable types."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from xtructure.core.layout.types import InstanceLayout


class XtructurableBase:
    """Minimal runtime base class for `Xtructurable` without core/IO dependencies.

    Low-level core and IO modules check `isinstance`/`issubclass` against this
    base without importing `xtructure.core.protocol`, avoiding circular imports.
    """

    __slots__ = ()

    if TYPE_CHECKING:

        @property
        def layout(self) -> InstanceLayout: ...

        def check_invariants(self) -> None: ...
