"""Shared pytest fixtures and differential test harness for Xtructure."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from contextlib import contextmanager
from typing import TypeVar

import chex
import jax
import jax.numpy as jnp
import pytest

from tests.testdata import HashValueAB, HeapValueABC, PointU32x2
from xtructure import BGPQ, HashTable, Queue, Stack

OpT = TypeVar("OpT")


@pytest.fixture(autouse=True)
def clear_chex_trace_counter():
    # Author: tinker495. Reset chex trace counters around every test so
    # @chex.assert_max_traces checks never leak state across tests.
    chex.clear_trace_counter()
    yield
    chex.clear_trace_counter()


@pytest.fixture
def x64_mode():
    # Author: tinker495. Isolate jax_enable_x64 toggles with guaranteed
    # restoration so tests exercising 64-bit dtypes never leak process state.
    @contextmanager
    def _set_x64(enabled: bool):
        previous = bool(jax.config.jax_enable_x64)
        jax.config.update("jax_enable_x64", enabled)
        try:
            yield
        finally:
            jax.config.update("jax_enable_x64", previous)

    return _set_x64


@pytest.fixture
def small_queue() -> Queue:
    # Author: tinker495. Compact Queue fixture for fast CPU contract tests.
    return Queue.build(max_size=16, value_class=PointU32x2)


@pytest.fixture
def small_stack() -> Stack:
    # Author: tinker495. Compact Stack fixture for fast CPU contract tests.
    return Stack.build(max_size=16, value_class=PointU32x2)


@pytest.fixture
def small_bgpq() -> BGPQ:
    # Author: tinker495. Compact multi-row BGPQ fixture for fast CPU contract tests.
    return BGPQ.build(total_size=32, batch_size=4, value_class=HeapValueABC, key_dtype=jnp.float32)


@pytest.fixture
def small_hashtable() -> HashTable:
    # Author: tinker495. Compact HashTable fixture for fast CPU contract tests.
    return HashTable.build(HashValueAB, seed=7, capacity=32, bucket_size=4)


def shrink_failing_prefix(
    ops: Sequence[OpT],
    fails: Callable[[Sequence[OpT]], bool],
) -> list[OpT]:
    """Binary-search for the shortest failing prefix of an operation trace.

    Author: tinker495. Provides deterministic counterexample minimization for
    stateful container differential traces without adding external dependencies.
    """
    if not ops or not fails(ops):
        return []
    lo, hi = 1, len(ops)
    while lo < hi:
        mid = (lo + hi) // 2
        if fails(ops[:mid]):
            hi = mid
        else:
            lo = mid + 1
    return list(ops[:lo])


@pytest.fixture
def differential_trace_runner():
    # Author: tinker495. Execute a deterministic operation trace against a reference
    # oracle and automatically bisect to the minimal failing prefix on divergence.
    def _run(
        ops: Sequence[OpT],
        execute_prefix: Callable[[Sequence[OpT]], None],
    ) -> None:
        try:
            execute_prefix(ops)
        except AssertionError as exc:

            def _fails(prefix: Sequence[OpT]) -> bool:
                try:
                    execute_prefix(prefix)
                except AssertionError:
                    return True
                return False

            minimal = shrink_failing_prefix(ops, _fails)
            raise AssertionError(
                f"Differential trace diverged; minimal failing prefix (len={len(minimal)}): "
                f"{minimal!r}\nOriginal error: {exc}"
            ) from exc

    return _run
