import heapq
import json
from typing import List, Literal, Optional

import jax
import jax.numpy as jnp
import tyro

from xtructure import BGPQ, Xtructurable
from xtructure_benchmarks.common import (
    RESULTS_DIR,
    BenchmarkValue,
    build_results_envelope,
    check_system_load,
    parse_batch_sizes,
    print_results_table,
    resolve_batch_sizes,
    run_jax_trials,
    run_python_trials,
    throughput_stats,
    to_python_values,
    validate_results_schema,
)


# Key generation function adapted from tests/heap_test.py
# Improved to reduce ties by using full hash range
@jax.jit
def key_gen(x: Xtructurable) -> jax.Array:
    uint32_hash = x.hash()
    # Map to [0,1) with much fewer ties
    key = uint32_hash / jnp.float32(2**32)
    return key.astype(jnp.float32)


vmapped_key_gen = jax.jit(jax.vmap(key_gen))


def benchmark_bgpq_insert(
    heap: BGPQ,
    keys: jnp.ndarray,
    values: BenchmarkValue,
    trials: int = 10,
    args_supplier=None,
):
    """Benchmarks the batched insertion into the xtructure BGPQ."""

    def _supply():
        batch_keys, batch_values = args_supplier() if args_supplier is not None else (keys, values)
        return heap, batch_keys, batch_values

    durations = run_jax_trials(
        lambda h, batch_keys, batch_values: h.insert(batch_keys, batch_values),
        trials=trials,
        args_supplier=_supply,
    )
    return durations


def benchmark_bgpq_delete(heap: BGPQ, trials: int = 10, include_host_transfer: bool = False):
    """Benchmarks the batched deletion from the xtructure BGPQ."""

    # heap as a jit ARGUMENT — a closure constant lets XLA fold the whole
    # delete into precomputed outputs (impossible ops/s readings).
    durations = run_jax_trials(
        lambda h: BGPQ.delete_mins(h),
        trials=trials,
        include_device_transfer=include_host_transfer,
        args_supplier=lambda: (heap,),
    )
    return durations


# Fixed per-batch heap regimes independent of sweep composition:
# - single_block: branch_size=2 (<= 3 shallow path; root-only insert/delete)
# - multilevel_sift: branch_size=8 (> 3 multi-level tree) pre-populated with 7 blocks
#   (complete 3-level tree, heap_size=6) so insert sifts root-to-leaf and delete sifts down.
SINGLE_BLOCK_BRANCH_SIZE = 2
MULTILEVEL_BRANCH_SIZE = 8
MULTILEVEL_INITIAL_BLOCKS = 7


def benchmark_heapq_insert(
    keys: jnp.ndarray,
    values: BenchmarkValue,
    trials: int = 10,
    bulk_mode: bool = False,
    include_preprocessing: bool = False,
    initial_heap: Optional[List] = None,
    tie_offset: int = 0,
):
    """Benchmarks insertion into Python's heapq from an empty or pre-populated state."""
    # Precompute equivalent Python objects
    cached_values = to_python_values(values)
    cached_keys = jax.device_get(keys).tolist()

    def payload_supplier():
        if include_preprocessing:
            return (
                jax.device_get(keys).tolist(),
                to_python_values(values),
            )
        return cached_keys, cached_values

    def bulk_op(base_heap: List):
        nk, vals = payload_supplier()
        # Python's heapq stores (priority, tie_breaker, value)
        base_heap.extend((nk[i], tie_offset + i, vals[i]) for i in range(len(nk)))
        heapq.heapify(base_heap)
        return base_heap

    def incremental_op(base_heap: List):
        nk, vals = payload_supplier()
        for i in range(len(nk)):
            heapq.heappush(base_heap, (nk[i], tie_offset + i, vals[i]))
        return base_heap

    op = bulk_op if bulk_mode else incremental_op
    setup = (lambda: initial_heap.copy()) if initial_heap is not None else (lambda: [])
    results_tuple = run_python_trials(op, trials=trials, setup=setup)
    return throughput_stats(len(cached_keys), results_tuple), lambda: op(setup())


def benchmark_heapq_delete(prototype_heap: List, count: int, trials: int = 10):
    """Benchmarks deletion from Python's heapq, copying initial state outside the timer."""

    def delete_op(data_heap: List):
        results = []
        for _ in range(count):
            if data_heap:
                results.append(heapq.heappop(data_heap))
        return results

    results_tuple = run_python_trials(
        delete_op,
        trials=trials,
        setup=prototype_heap.copy,
    )
    return throughput_stats(count, results_tuple)


def _build_python_heap_entries(
    keys: jnp.ndarray,
    values: BenchmarkValue,
    tie_offset: int = 0,
) -> List:
    py_keys = jax.device_get(keys).tolist()
    py_values = to_python_values(values)
    return [(py_keys[i], tie_offset + i, py_values[i]) for i in range(len(py_keys))]


def run_benchmarks(
    mode: str = "kernel",
    trials: int = 10,
    batch_sizes: Optional[List[int]] = None,
    python_heap_insert_mode: str = "auto",
):
    """Runs the full suite of Heap benchmarks and saves the results."""
    plan = resolve_batch_sizes(batch_sizes)
    resolved_batch_sizes = list(plan.batch_sizes)

    check_system_load()

    results = build_results_envelope(plan)
    results["batch_metadata"] = []

    print("Running Heap (BGPQ) Benchmarks...")
    try:
        print(f"JAX backend: {jax.default_backend()}")
        print("JAX devices:", ", ".join([d.platform + ":" + d.device_kind for d in jax.devices()]))
    except Exception:
        pass
    for batch_size in resolved_batch_sizes:
        print(f"  Batch Size: {batch_size}")
        key = jax.random.PRNGKey(batch_size)
        values_device = BenchmarkValue.random(shape=(batch_size,), key=key)
        keys_device = vmapped_key_gen(values_device)

        # --- Regime 1: Single-block shallow heap (branch_size=2 <= 3) ---
        # Capacity depends strictly on batch_size so sweep composition never alters branch_size.
        single_total_size = SINGLE_BLOCK_BRANCH_SIZE * batch_size
        bgpq_heap = BGPQ.build(single_total_size, batch_size, BenchmarkValue, jnp.float32)

        padded_keys, padded_values = BGPQ.make_batched(keys_device, values_device, batch_size)
        padded_keys_host = jax.device_get(padded_keys)
        padded_values_host = jax.device_get(padded_values)

        def insert_args_supplier():
            if mode == "e2e":
                return (
                    jax.device_put(padded_keys_host),
                    jax.device_put(padded_values_host),
                )
            return padded_keys, padded_values

        insert_durations = benchmark_bgpq_insert(
            bgpq_heap,
            padded_keys,
            padded_values,
            trials=trials,
            args_supplier=insert_args_supplier,
        )
        xtructure_insert_stats = throughput_stats(batch_size, insert_durations)

        heap_with_data = bgpq_heap.insert(padded_keys, padded_values)
        jax.block_until_ready(heap_with_data)
        delete_durations = benchmark_bgpq_delete(
            heap_with_data, trials=trials, include_host_transfer=(mode == "e2e")
        )
        xtructure_delete_stats = throughput_stats(batch_size, delete_durations)

        results["xtructure"].setdefault("insert_ops_per_sec", []).append(xtructure_insert_stats)
        results["xtructure"].setdefault("delete_ops_per_sec", []).append(xtructure_delete_stats)

        insert_candidates = []
        modes_to_try = (
            [python_heap_insert_mode]
            if python_heap_insert_mode != "auto"
            else ["bulk", "incremental"]
        )
        for candidate in modes_to_try:
            use_bulk = candidate == "bulk"
            stats, op = benchmark_heapq_insert(
                keys_device,
                values_device,
                trials=trials,
                bulk_mode=use_bulk,
                include_preprocessing=(mode == "e2e"),
            )
            insert_candidates.append((stats, op))

        insert_candidates.sort(key=lambda t: t[0]["median"], reverse=True)
        best_insert_stats, build_heap_op = insert_candidates[0]
        py_heap = build_heap_op()

        python_delete_stats = benchmark_heapq_delete(py_heap, batch_size, trials=trials)

        results["python"].setdefault("insert_ops_per_sec", []).append(best_insert_stats)
        results["python"].setdefault("delete_ops_per_sec", []).append(python_delete_stats)

        # --- Regime 2: Multi-level sift heap (branch_size=8 > 3, 7 pre-populated blocks) ---
        # Populate both BGPQ and Python heapq with identical initial contents before timing.
        multilevel_total_size = MULTILEVEL_BRANCH_SIZE * batch_size
        multilevel_heap = BGPQ.build(multilevel_total_size, batch_size, BenchmarkValue, jnp.float32)
        py_multilevel_heap: List = []
        init_keys = jax.random.split(
            jax.random.PRNGKey(batch_size + 100_000), MULTILEVEL_INITIAL_BLOCKS
        )
        for block_idx, subkey in enumerate(init_keys):
            init_values = BenchmarkValue.random(shape=(batch_size,), key=subkey)
            init_block_keys = vmapped_key_gen(init_values)
            multilevel_heap = multilevel_heap.insert(init_block_keys, init_values)
            py_multilevel_heap.extend(
                _build_python_heap_entries(
                    init_block_keys, init_values, tie_offset=block_idx * batch_size
                )
            )
        jax.block_until_ready(multilevel_heap)
        heapq.heapify(py_multilevel_heap)

        sift_insert_durations = benchmark_bgpq_insert(
            multilevel_heap,
            padded_keys,
            padded_values,
            trials=trials,
            args_supplier=insert_args_supplier,
        )
        xtructure_sift_insert_stats = throughput_stats(batch_size, sift_insert_durations)

        sift_delete_durations = benchmark_bgpq_delete(
            multilevel_heap, trials=trials, include_host_transfer=(mode == "e2e")
        )
        xtructure_sift_delete_stats = throughput_stats(batch_size, sift_delete_durations)

        results["xtructure"].setdefault("multilevel_insert_ops_per_sec", []).append(
            xtructure_sift_insert_stats
        )
        results["xtructure"].setdefault("multilevel_delete_ops_per_sec", []).append(
            xtructure_sift_delete_stats
        )

        sift_insert_candidates = []
        for candidate in modes_to_try:
            use_bulk = candidate == "bulk"
            stats, op = benchmark_heapq_insert(
                keys_device,
                values_device,
                trials=trials,
                bulk_mode=use_bulk,
                include_preprocessing=(mode == "e2e"),
                initial_heap=py_multilevel_heap,
                tie_offset=MULTILEVEL_INITIAL_BLOCKS * batch_size,
            )
            sift_insert_candidates.append((stats, op))
        sift_insert_candidates.sort(key=lambda t: t[0]["median"], reverse=True)
        best_sift_insert_stats, _ = sift_insert_candidates[0]

        python_sift_delete_stats = benchmark_heapq_delete(
            py_multilevel_heap, batch_size, trials=trials
        )

        results["python"].setdefault("multilevel_insert_ops_per_sec", []).append(
            best_sift_insert_stats
        )
        results["python"].setdefault("multilevel_delete_ops_per_sec", []).append(
            python_sift_delete_stats
        )

        results["batch_metadata"].append(
            {
                "batch_size": batch_size,
                "active_items": batch_size,
                "regimes": {
                    "single_block": {
                        "requested_capacity": single_total_size,
                        "allocated_capacity": int(bgpq_heap.max_size),
                        "branch_size": int(bgpq_heap.branch_size),
                        "exercises_multilevel_sift": False,
                        "initial_occupancy": {
                            "insert": 0,
                            "delete": int(heap_with_data.size),
                        },
                        "initial_heap_size": {
                            "insert": int(bgpq_heap.heap_size),
                            "delete": int(heap_with_data.heap_size),
                        },
                    },
                    "multilevel_sift": {
                        "requested_capacity": multilevel_total_size,
                        "allocated_capacity": int(multilevel_heap.max_size),
                        "branch_size": int(multilevel_heap.branch_size),
                        "exercises_multilevel_sift": True,
                        "initial_occupancy": {
                            "multilevel_insert": int(multilevel_heap.size),
                            "multilevel_delete": int(multilevel_heap.size),
                        },
                        "initial_heap_size": {
                            "multilevel_insert": int(multilevel_heap.heap_size),
                            "multilevel_delete": int(multilevel_heap.heap_size),
                        },
                    },
                },
            }
        )

    # Validate and save results to the package results directory
    validate_results_schema(results)
    output_path = RESULTS_DIR / "heap_results.json"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w") as f:
        json.dump(results, f, indent=4)

    print(f"Heap benchmark results saved to {output_path}")
    print_results_table(results, "Heap (BGPQ) Performance Results")


def main(
    mode: Literal["kernel", "e2e"] = "kernel",
    trials: int = 10,
    batch_sizes: str = "",
    python_heap_insert_mode: Literal["auto", "bulk", "incremental"] = "auto",
) -> None:
    """Run Heap (BGPQ) benchmarks.

    Args:
        mode: Measure kernel execution or end-to-end transfer costs.
        trials: Number of timing trials.
        batch_sizes: Comma-separated batch sizes (e.g. 1024,4096,16384).
        python_heap_insert_mode: Choose the Python heap insert algorithm for fairness.
    """
    run_benchmarks(
        mode=mode,
        trials=trials,
        batch_sizes=parse_batch_sizes(batch_sizes),
        python_heap_insert_mode=python_heap_insert_mode,
    )


if __name__ == "__main__":
    tyro.cli(main)
