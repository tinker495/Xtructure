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
def _queue_build_jit(max_size: int, value_class: type[Xtructurable]):
    val_store = packed_default_store(value_class, max_size)
    head = SIZE_DTYPE(0)
    tail = SIZE_DTYPE(0)
    return Queue(
        max_size=max_size, value_class=value_class, val_store=val_store, head=head, tail=tail
    )


def _clamped_bounds(queue) -> tuple[jax.Array, jax.Array]:
    tail = jnp.minimum(queue.tail, SIZE_DTYPE(queue.max_size))
    head = jnp.minimum(queue.head, tail)
    return head, tail


@partial(jax.jit, static_argnums=(1,))
def _queue_dequeue_jit(queue, num_items: int = 1):
    if num_items < 0:
        raise ValueError("num_items must be non-negative")
    head, tail = _clamped_bounds(queue)
    valid_count = jnp.minimum(tail - head, SIZE_DTYPE(min(num_items, queue.max_size))).astype(
        jnp.int32
    )
    items = read_items(
        queue.value_class,
        queue.max_size,
        queue.val_store,
        head.astype(jnp.int32),
        valid_count,
        num_items,
        may_exceed_end=True,
    )
    return replace(queue, head=head + valid_count.astype(SIZE_DTYPE)), items


@partial(jax.jit, static_argnums=(1,))
def _queue_peek_jit(queue, num_items: int = 1):
    if num_items < 0:
        raise ValueError("num_items must be non-negative")
    head, tail = _clamped_bounds(queue)
    valid_count = jnp.minimum(tail - head, SIZE_DTYPE(min(num_items, queue.max_size))).astype(
        jnp.int32
    )
    return read_items(
        queue.value_class,
        queue.max_size,
        queue.val_store,
        head.astype(jnp.int32),
        valid_count,
        num_items,
        may_exceed_end=True,
    )


@jax.jit
def _queue_clear_jit(queue):
    return replace(queue, head=SIZE_DTYPE(0), tail=SIZE_DTYPE(0))


@jax.jit
def _queue_getitem_jit(queue, idx: jax.Array) -> Xtructurable:
    head, tail = _clamped_bounds(queue)
    return read_item_at(
        queue.value_class,
        queue.max_size,
        queue.val_store,
        head.astype(jnp.int32),
        (tail - head).astype(jnp.int32),
        idx,
    )


@base_dataclass(static_fields=("max_size", "value_class"))
class Queue:
    """
    A JAX-compatible bounded batched Queue data structure.
    Stores all value fields in one byte buffer on GPU and TPU.

    Attributes:
        max_size: Maximum number of elements the queue can hold before ``clear()``.
        value_class: The Xtructurable class stored in the queue.
        val_store: Opaque packed byte storage. Use the container methods for row access.
        head: Index of the first live item in the queue (``0 <= head <= tail <= max_size``).
        tail: Index of the next available slot (``0 <= head <= tail <= max_size``).
    """

    max_size: int
    value_class: type[Xtructurable]
    val_store: jnp.ndarray
    head: jax.Array
    tail: jax.Array

    @property
    def size(self):
        head, tail = _clamped_bounds(self)
        return tail - head

    @staticmethod
    def build(max_size: int, value_class: type[Xtructurable]) -> "Queue":
        """
        Creates a new Queue instance.
        """
        return _queue_build_jit(max_size, value_class)

    def enqueue(self, items: Xtructurable, valid: int | jax.Array | None = None) -> "Queue":
        """Append all items, a boolean mask, or an integer prefix up to remaining capacity.

        Items that exceed ``max_size - tail`` are dropped without overwriting live rows.
        Dequeued slots are unavailable until ``clear()``.
        """
        store, tail = write_items(
            self.value_class, self.max_size, self.val_store, self.tail, items, valid
        )
        return replace(self, val_store=store, tail=tail)

    def dequeue(self, num_items: int = 1) -> tuple["Queue", Xtructurable]:
        """Remove and return up to ``num_items`` front items.

        Valid items are prefix-aligned; out-of-range tail slots contain
        ``value_class.default()``. ``head`` never advances past ``tail``.
        """
        return _queue_dequeue_jit(self, num_items)

    def peek(self, num_items: int = 1) -> Xtructurable:
        """View up to ``num_items`` front items without modifying the queue.

        Valid items are prefix-aligned; out-of-range tail slots contain
        ``value_class.default()``.
        """
        return _queue_peek_jit(self, num_items)

    def clear(self) -> "Queue":
        """
        Clears the queue by resetting ``head`` and ``tail`` to 0.
        """
        return _queue_clear_jit(self)

    def __getitem__(self, idx: int | jax.Array) -> Xtructurable:
        """Return the logical item at ``idx`` (0-based from ``head``; negative wraps by ``size``).

        Out-of-range indices return ``value_class.default()``.
        """
        return _queue_getitem_jit(self, normalize_scalar_index(idx, self.max_size))
