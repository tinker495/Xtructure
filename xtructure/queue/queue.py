from functools import partial

import jax
import jax.numpy as jnp

from ..core.dataclass import base_dataclass
from ..core.dtype_facts import SIZE_DTYPE
from ..core.packing import packed_default_store, unpack_items, write_items
from ..core.protocol import Xtructurable


@partial(jax.jit, static_argnums=(0, 1))
def _queue_build_jit(max_size: int, value_class: type[Xtructurable]):
    # Packed default rows, not zeros: reads of never-written slots must keep
    # returning value_class defaults (legacy val_store semantics).
    val_store = packed_default_store(value_class, max_size)
    head = SIZE_DTYPE(0)
    tail = SIZE_DTYPE(0)
    return Queue(
        max_size=max_size, value_class=value_class, val_store=val_store, head=head, tail=tail
    )


@jax.jit
def _queue_enqueue_jit(queue, items: Xtructurable):
    val_store, tail = write_items(queue.value_class, queue.val_store, queue.tail, items)
    return queue.replace(val_store=val_store, tail=tail)


def _read_items(queue, start: jax.Array, num_items: int) -> Xtructurable:
    rows = jax.lax.dynamic_slice(
        queue.val_store,
        (start.astype(jnp.int32), jnp.int32(0)),
        (num_items, queue.val_store.shape[1]),
    )
    return unpack_items(queue.value_class, rows)


@partial(jax.jit, static_argnums=(1,))
def _queue_dequeue_jit(queue, num_items: int = 1):
    items = _read_items(queue, queue.head, num_items)
    return queue.replace(head=queue.head + num_items), items


@partial(jax.jit, static_argnums=(1,))
def _queue_peek_jit(queue, num_items: int = 1):
    return _read_items(queue, queue.head, num_items)


@jax.jit
def _queue_clear_jit(queue):
    return queue.replace(head=SIZE_DTYPE(0), tail=SIZE_DTYPE(0))


@jax.jit
def _queue_getitem_jit(queue, idx: int | jax.Array) -> Xtructurable:
    return _read_items(queue, queue.head + idx, 1)


@base_dataclass(static_fields=("max_size", "value_class"))
class Queue:
    """
    A JAX-compatible batched Queue data structure.
    Optimized for parallel operations on GPU using JAX.

    Attributes:
        max_size: Maximum number of elements the queue can hold.
        value_class: The Xtructurable class stored in the queue.
        val_store: Packed byte storage, ``uint8[max_size, row_bytes]``.
        head: Index of the first item in the queue.
        tail: Index of the next available slot.
    """

    max_size: int
    value_class: type[Xtructurable]
    val_store: jnp.ndarray
    head: jax.Array
    tail: jax.Array

    @property
    def size(self):
        return self.tail - self.head

    @staticmethod
    def build(max_size: int, value_class: type[Xtructurable]) -> "Queue":
        """
        Creates a new Queue instance.
        """
        return _queue_build_jit(max_size, value_class)

    def enqueue(self, items: Xtructurable) -> "Queue":
        """
        Enqueues a number of items into the queue.
        """
        return _queue_enqueue_jit(self, items)

    def dequeue(self, num_items: int = 1) -> tuple["Queue", Xtructurable]:
        """
        Dequeues a number of items from the queue.
        """
        return _queue_dequeue_jit(self, num_items)

    def peek(self, num_items: int = 1) -> Xtructurable:
        """
        Peeks at the front items of the queue without removing them.
        """
        return _queue_peek_jit(self, num_items)

    def clear(self) -> "Queue":
        """
        Clears the queue.
        """
        return _queue_clear_jit(self)

    def __getitem__(self, idx: int | jax.Array) -> Xtructurable:
        """
        Returns the item at the logical queue index (0-based, relative to head).
        """
        return _queue_getitem_jit(self, idx)
