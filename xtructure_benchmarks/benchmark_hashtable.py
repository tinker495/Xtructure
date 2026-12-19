import json
from typing import Dict, List, Literal, Optional

import jax
import jax.numpy as jnp
import tyro

from xtructure import HashTable
from xtructure_benchmarks.common import (
    RESULTS_DIR,
    BenchmarkValue,
    PythonBenchmarkValue,
    build_results_envelope,
    check_system_load,
    host_values_to_python,
    make_device_args_supplier,
    measure_jax_trials,
    measure_python_trials,
    parse_batch_sizes,
    prepare_benchmark_values,
    print_results_table,
    resolve_batch_sizes,
    throughput_stats,
    to_python_values,
    validate_results_schema,
    verify_operation_counts,
)


def benchmark_dict_lookup(
    data_dict: Dict,
    keys: BenchmarkValue,
    trials: int = 10,
    include_preprocessing: bool = False,
    precomputed_keys: Optional[List[PythonBenchmarkValue]] = None,
):
    """Benchmarks lookup from a standard Python dict using Python objects."""
    cached_keys = precomputed_keys if precomputed_keys is not None else to_python_values(keys)

    def lookup_op():
        # In e2e mode, we include the cost of converting JAX arrays to Python objects
        # mimicking the overhead of "receiving" data
        py_keys = to_python_values(keys) if include_preprocessing else cached_keys

        # Optimized bulk lookup using map (faster than list comprehension for built-in methods)
        return list(map(data_dict.get, py_keys))

    durations, last_lookup = measure_python_trials(lookup_op, trials)
    found_items = sum(value is not None for value in last_lookup)
    counts = verify_operation_counts(
        op_name="HashTable.lookup (python)",
        unit="lookup_queries",
        requested_items=len(cached_keys),
        active_items=len(cached_keys),
        actual_items=found_items,
        expected_actual=len(cached_keys),
    )
    return throughput_stats(len(cached_keys), durations, unit="lookup_queries", counts=counts)


def run_benchmarks(mode: str = "kernel", trials: int = 10, batch_sizes: Optional[List[int]] = None):
    """Runs the full suite of HashTable benchmarks and saves the results."""
    plan = resolve_batch_sizes(batch_sizes)
    resolved_batch_sizes = list(plan.batch_sizes)

    check_system_load()

    results = build_results_envelope(plan)
    results["batch_metadata"] = []
    load_factor_inverse = 1.5  # Keep load factor constant across batch sizes

    print("Running HashTable Benchmarks...")
    try:
        print(f"JAX backend: {jax.default_backend()}")
        print("JAX devices:", ", ".join([d.platform + ":" + d.device_kind for d in jax.devices()]))
    except Exception:
        pass
    for batch_size in resolved_batch_sizes:
        print(f"  Batch Size: {batch_size}")
        key = jax.random.PRNGKey(0)
        prepared = prepare_benchmark_values(batch_size, key)

        # Keep table size proportional to batch size for constant load factor
        table_size = int(batch_size * load_factor_inverse)

        # --- xtructure.HashTable Benchmark ---
        xtructure_table = HashTable.build(BenchmarkValue, 1, table_size)
        batch_args_supplier = make_device_args_supplier(mode, (prepared.device,), (prepared.host,))

        def insert_op(batch):
            # The key and value are the same in this benchmark
            return xtructure_table.parallel_insert(batch)[0]

        insert_durations, last_inserted_table = measure_jax_trials(
            insert_op,
            trials=trials,
            args_supplier=batch_args_supplier,
        )

        # Verify insert masks and stored size outside the timed loop and reuse the populated table.
        table_with_data, inserted_mask, present_mask, _ = xtructure_table.parallel_insert(
            prepared.device
        )
        jax.block_until_ready((table_with_data, inserted_mask, present_mask))
        inserted_items = int(jnp.sum(inserted_mask))
        present_items = int(jnp.sum(present_mask))
        stored_size = int(table_with_data.size)
        if int(last_inserted_table.size) != stored_size or inserted_items != stored_size:
            raise RuntimeError(
                f"HashTable.insert count inconsistency: timed_size={int(last_inserted_table.size)}, "
                f"stored_size={stored_size}, inserted_mask={inserted_items}."
            )
        if present_items != inserted_items:
            raise RuntimeError(
                f"HashTable.insert on empty table expected present_items ({present_items}) == "
                f"inserted_items ({inserted_items})."
            )

        def lookup_op(batch):
            return table_with_data.lookup_parallel(batch)

        lookup_durations, (_, found_mask) = measure_jax_trials(
            lookup_op,
            trials=trials,
            include_device_transfer=(mode == "e2e"),
            args_supplier=batch_args_supplier,
        )
        found_items = int(jnp.sum(found_mask))
        jax_lookup_counts = verify_operation_counts(
            op_name="HashTable.lookup (xtructure)",
            unit="lookup_queries",
            requested_items=batch_size,
            active_items=batch_size,
            actual_items=found_items,
            expected_actual=batch_size,
        )
        xtructure_lookup_stats = throughput_stats(
            batch_size, lookup_durations, unit="lookup_queries", counts=jax_lookup_counts
        )

        # --- Python dict Benchmark ---
        # Test both incremental and bulk modes, report the better one
        python_insert_candidates = []

        def _python_insert_trial(bulk_mode: bool):
            def key_supplier():
                if mode == "e2e":
                    return to_python_values(prepared.device)
                return prepared.python

            def op():
                kb = key_supplier()
                if bulk_mode:
                    return {k: k for k in kb}
                data_dict = {}
                for k in kb:
                    data_dict[k] = k
                return data_dict

            durations, built_dict = measure_python_trials(op, trials=trials)
            distinct_keys = len(built_dict)
            py_counts = verify_operation_counts(
                op_name="HashTable.insert (python)",
                unit="requested_keys",
                requested_items=batch_size,
                active_items=batch_size,
                actual_items=distinct_keys,
                extra={"duplicate_items": batch_size - distinct_keys},
            )
            stats = throughput_stats(batch_size, durations, unit="requested_keys", counts=py_counts)
            return stats, built_dict, bulk_mode

        for candidate_bulk in (False, True):
            stats, built_dict, _ = _python_insert_trial(candidate_bulk)
            python_insert_candidates.append((stats, built_dict, candidate_bulk))

        python_insert_candidates.sort(key=lambda t: t[0]["median"], reverse=True)
        best_python_insert_stats, py_dict, _ = python_insert_candidates[0]

        distinct_python_keys = len(py_dict)
        saturated_items = max(0, distinct_python_keys - stored_size)
        jax_insert_counts = verify_operation_counts(
            op_name="HashTable.insert (xtructure)",
            unit="requested_keys",
            requested_items=batch_size,
            active_items=batch_size,
            actual_items=stored_size,
            expected_actual=distinct_python_keys,
            extra={
                "present_items": present_items,
                "duplicate_items": batch_size - distinct_python_keys,
                "saturated_items": saturated_items,
            },
        )
        xtructure_insert_stats = throughput_stats(
            batch_size, insert_durations, unit="requested_keys", counts=jax_insert_counts
        )

        # Materialize distinct Python lookup keys from prepared.host outside the timer
        # so CPython dict.get executes structural __eq__ instead of pointer-identity short-circuiting.
        lookup_python_keys = host_values_to_python(prepared.host)
        python_lookup_stats = benchmark_dict_lookup(
            py_dict,
            prepared.device,
            trials=trials,
            include_preprocessing=(mode == "e2e"),
            precomputed_keys=lookup_python_keys,
        )

        results["xtructure"].setdefault("insert_ops_per_sec", []).append(xtructure_insert_stats)
        results["xtructure"].setdefault("lookup_ops_per_sec", []).append(xtructure_lookup_stats)
        results["python"].setdefault("insert_ops_per_sec", []).append(best_python_insert_stats)
        results["python"].setdefault("lookup_ops_per_sec", []).append(python_lookup_stats)
        results["batch_metadata"].append(
            {
                "batch_size": batch_size,
                "requested_capacity": table_size,
                "allocated_slots": int(xtructure_table.shape[0]),
                "bucket_size": int(xtructure_table.bucket_size),
                "initial_occupancy": {
                    "insert": 0,
                    "lookup": stored_size,
                },
                "active_items": batch_size,
                "distinct_active_items": distinct_python_keys,
            }
        )

    # Validate and save results to the package results directory
    validate_results_schema(results)
    output_path = RESULTS_DIR / "hashtable_results.json"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w") as f:
        json.dump(results, f, indent=4)

    print(f"HashTable benchmark results saved to {output_path}")
    print_results_table(results, "HashTable Performance Results")


def main(
    mode: Literal["kernel", "e2e"] = "kernel",
    trials: int = 10,
    batch_sizes: str = "",
) -> None:
    """Run HashTable benchmarks.

    Args:
        mode: Measure kernel execution or end-to-end transfer costs.
        trials: Number of timing trials.
        batch_sizes: Comma-separated batch sizes (e.g. 1024,4096,16384).
    """
    run_benchmarks(mode=mode, trials=trials, batch_sizes=parse_batch_sizes(batch_sizes))


if __name__ == "__main__":
    tyro.cli(main)
