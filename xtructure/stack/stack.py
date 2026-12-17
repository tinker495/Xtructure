from dataclasses import replace
from functools import partial

import jax
import jax.numpy as jnp

from ..core.dataclass import base_dataclass
from ..core.dtype_facts import SIZE_DTYPE
from ..core.packing import (
    normalize_scalar_index,
    packed_default_store,
    read_item_at,
    read_items,
    write_items,
)
from ..core.protocol import Xtructurable


@partial(jax.jit, static_argnums=(0, 1))
def _stack_build_jit(max_size: int, value_class: type[Xtructurable]):
    size = SIZE_DTYPE(0)
    val_store = packed_default_store(value_class, max_size)
    return Stack(max_size=max_size, value_class=value_class, size=size, val_store=val_store)


@partial(jax.jit, static_argnums=(1,))
def _stack_pop_jit(stack, num_items: int = 1):
    if num_items < 0:
        raise ValueError("num_items must be non-negative")
    size = jnp.minimum(stack.size, SIZE_DTYPE(stack.max_size))
    valid_count = jnp.minimum(size, SIZE_DTYPE(min(num_items, stack.max_size))).astype(jnp.int32)
    new_size = size - valid_count.astype(SIZE_DTYPE)
    popped_items = read_items(
        stack.value_class,
        stack.max_size,
        stack.val_store,
        new_size.astype(jnp.int32),
        valid_count,
        num_items,
        may_exceed_end=False,
    )
    return replace(stack, size=new_size), popped_items


@partial(jax.jit, static_argnums=(1,))
def _stack_peek_jit(stack, num_items: int = 1):
    if num_items < 0:
        raise ValueError("num_items must be non-negative")
    size = jnp.minimum(stack.size, SIZE_DTYPE(stack.max_size))
    valid_count = jnp.minimum(size, SIZE_DTYPE(min(num_items, stack.max_size))).astype(jnp.int32)
    start = (size - valid_count.astype(SIZE_DTYPE)).astype(jnp.int32)
    return read_items(
        stack.value_class,
        stack.max_size,
        stack.val_store,
        start,
        valid_count,
        num_items,
        may_exceed_end=False,
    )


@jax.jit
def _stack_clear_jit(stack):
    return replace(stack, size=SIZE_DTYPE(0))


@jax.jit
def _stack_getitem_jit(stack, idx: jax.Array) -> Xtructurable:
    live = jnp.minimum(stack.size, SIZE_DTYPE(stack.max_size)).astype(jnp.int32)
    return read_item_at(stack.value_class, stack.max_size, stack.val_store, jnp.int32(0), live, idx)


@base_dataclass(static_fields=("max_size", "value_class"))
class Stack:
    """
    A JAX-compatible bounded batched Stack data structure.
    Stores all value fields in one byte buffer on GPU and TPU.

    Attributes:
        max_size: Maximum number of elements the stack can hold.
        value_class: The Xtructurable class stored in the stack.
        size: Current number of elements in the stack (``0 <= size <= max_size``).
        val_store: Opaque packed byte storage. Use the container methods for row access.
    """

    max_size: int
    value_class: type[Xtructurable]
    size: jax.Array
    val_store: jnp.ndarray

    @staticmethod
    def build(max_size: int, value_class: type[Xtructurable]) -> "Stack":
        """
        Creates a new Stack instance.

        Args:
            max_size: The maximum number of elements the stack can hold.
            value_class: The class of values to be stored in the stack.
                        It must be a subclass of Xtructurable.

        Returns:
            A new, empty Stack instance.
        """
        return _stack_build_jit(max_size, value_class)

    def push(self, items: Xtructurable, valid: int | jax.Array | None = None) -> "Stack":
        """Push all items, a boolean mask, or an integer prefix up to remaining capacity.

        Items that exceed ``max_size - size`` are dropped without overwriting live rows.
        """
        store, size = write_items(
            self.value_class, self.max_size, self.val_store, self.size, items, valid
        )
        return replace(self, val_store=store, size=size)

    def pop(self, num_items: int = 1) -> tuple["Stack", Xtructurable]:
        """Remove and return up to ``num_items`` top items.

        Valid items are prefix-aligned in ascending stack order; out-of-range tail
        slots contain ``value_class.default()``. ``size`` never underflows below 0.
        """
        return _stack_pop_jit(self, num_items)

    def peek(self, num_items: int = 1) -> Xtructurable:
        """View up to ``num_items`` top items without modifying the stack.

        Valid items are prefix-aligned in ascending stack order; out-of-range tail
        slots contain ``value_class.default()``.
        """
        return _stack_peek_jit(self, num_items)

    def clear(self) -> "Stack":
        """Clear the stack by resetting ``size`` to 0."""
        return _stack_clear_jit(self)

    def __getitem__(self, idx: int | jax.Array) -> Xtructurable:
        """Return the logical item at ``idx`` (0-based from bottom; negative wraps by ``size``).

        Out-of-range indices return ``value_class.default()``.
        """
        return _stack_getitem_jit(self, normalize_scalar_index(idx, self.max_size))
