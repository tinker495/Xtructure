import json
from pathlib import Path

import pytest
import tyro

from xtructure_benchmarks import (
    benchmark_hashtable,
    benchmark_heap,
    benchmark_queue,
    benchmark_stack,
    run_all,
    visualize,
)
from xtructure_benchmarks.common import (
    GPU_WORKLOAD_MIN_BATCH_SIZE,
    _ops_stats,
    build_results_envelope,
    classify_batch_scope,
    parse_batch_sizes,
    resolve_batch_sizes,
    select_gpu_report_indices,
    select_smoke_indices,
    validate_results_schema,
)


def test_batch_size_parser_preserves_empty_input_distinction():
    assert parse_batch_sizes("") is None
    assert parse_batch_sizes(",") == []


@pytest.mark.parametrize(
    "module",
    [benchmark_hashtable, benchmark_queue, benchmark_stack],
)
def test_benchmark_cli_forwards_options(monkeypatch, module):
    calls = []
    monkeypatch.setattr(module, "run_benchmarks", lambda **kwargs: calls.append(kwargs))

    tyro.cli(module.main, args=["--mode", "e2e", "--trials", "3", "--batch-sizes", "8,16"])

    assert calls == [{"mode": "e2e", "trials": 3, "batch_sizes": [8, 16]}]


def test_heap_cli_forwards_options(monkeypatch):
    calls = []
    monkeypatch.setattr(benchmark_heap, "run_benchmarks", lambda **kwargs: calls.append(kwargs))

    tyro.cli(
        benchmark_heap.main,
        args=[
            "--mode",
            "e2e",
            "--trials",
            "3",
            "--batch-sizes",
            "8,16",
            "--python-heap-insert-mode",
            "bulk",
        ],
    )

    assert calls == [
        {
            "mode": "e2e",
            "trials": 3,
            "batch_sizes": [8, 16],
            "python_heap_insert_mode": "bulk",
        }
    ]


def test_resolve_batch_sizes_and_scope_classification_invariants():
    # Author: tinker495. Verify the 1,024 GPU workload floor, order-preserving
    # deduplication, sweep scope classification, and invalid batch-size rejection.
    assert GPU_WORKLOAD_MIN_BATCH_SIZE == 1024
    assert classify_batch_scope(1023) == "smoke"
    assert classify_batch_scope(1024) == "gpu_workload"

    default_plan = resolve_batch_sizes(None)
    assert default_plan.scope == "gpu_workload"
    assert default_plan.smoke_batch_sizes == ()
    assert all(b >= 1024 for b in default_plan.batch_sizes)
    assert default_plan.largest_gpu_batch_size == max(default_plan.batch_sizes)

    mixed_plan = resolve_batch_sizes([4096, 128, 1024, 128, 1023])
    assert mixed_plan.batch_sizes == (4096, 128, 1024, 1023)
    assert mixed_plan.gpu_batch_sizes == (4096, 1024)
    assert mixed_plan.smoke_batch_sizes == (128, 1023)
    assert mixed_plan.scope == "mixed"
    assert mixed_plan.largest_gpu_batch_size == 4096

    smoke_plan = resolve_batch_sizes([32, 512, 1023])
    assert smoke_plan.scope == "smoke"
    assert smoke_plan.gpu_batch_sizes == ()
    assert smoke_plan.largest_gpu_batch_size is None

    for bad in ([], [0], [-16, 1024]):
        with pytest.raises(ValueError, match="positive integer"):
            resolve_batch_sizes(bad)


def test_gpu_vs_smoke_index_selection_partitions_at_1024_floor():
    # Author: tinker495. Reporting and plotting rely on select_gpu_report_indices
    # and select_smoke_indices partitioning results cleanly at 1,024 in ascending order.
    results = {"batch_sizes": [4096, 128, 1024, 1023, 512, 16384]}
    gpu_idx = select_gpu_report_indices(results)
    smoke_idx = select_smoke_indices(results)

    assert gpu_idx == [2, 0, 5]
    assert [results["batch_sizes"][i] for i in gpu_idx] == [1024, 4096, 16384]
    assert smoke_idx == [1, 4, 3]
    assert [results["batch_sizes"][i] for i in smoke_idx] == [128, 512, 1023]
    assert set(gpu_idx).isdisjoint(smoke_idx)
    assert set(gpu_idx) | set(smoke_idx) == set(range(len(results["batch_sizes"])))


def test_ops_stats_exact_throughput_and_validation():
    # Author: tinker495. Verify median/IQR/p99 throughput arithmetic against
    # hand-computed ops/sec values and ensure non-positive denominators/timings fail.
    # num_ops=1000 over [0.1, 0.2, 0.25, 0.5, 1.0]s -> ops=[10000, 5000, 4000, 2000, 1000].
    # Sorted ops: [1000, 2000, 4000, 5000, 10000] -> median=4000, q25=2000, q75=5000, iqr=3000.
    counts = {"requested_items": 1000, "active_items": 1000, "actual_items": 1000}
    stats = _ops_stats(
        1000,
        [0.1, 0.2, 0.25, 0.5, 1.0],
        unit="push_items",
        counts=counts,
    )
    assert stats["median"] == pytest.approx(4000.0)
    assert stats["iqr"] == pytest.approx(3000.0)
    assert stats["p99_ops"] <= stats["median"]
    assert stats["denominator"] == 1000
    assert stats["unit"] == "push_items"
    assert stats["counts"] == counts

    with pytest.raises(ValueError, match="positive"):
        _ops_stats(0, [0.1])
    with pytest.raises(ValueError, match="strictly positive"):
        _ops_stats(10, [])
    with pytest.raises(ValueError, match="strictly positive"):
        _ops_stats(10, [0.1, 0.0])


def test_validate_results_schema_accepts_valid_and_rejects_violations():
    # Author: tinker495. Guard benchmark result schema invariants so corrupted
    # JSON artifacts fail validation before being saved or visualized.
    plan = resolve_batch_sizes([512, 1024])
    valid = build_results_envelope(plan)
    entry = {
        "median": 1000.0,
        "iqr": 50.0,
        "counts": {"requested_items": 512, "active_items": 512, "actual_items": 512},
    }
    valid["xtructure"] = {"push_ops_per_sec": [entry, entry]}
    valid["python"] = {"push_ops_per_sec": [entry, entry]}
    validate_results_schema(valid)

    bad_ops = {**valid, "python": {"pop_ops_per_sec": [entry, entry]}}
    with pytest.raises(AssertionError, match="operation keys mismatch"):
        validate_results_schema(bad_ops)

    bad_len = {**valid, "xtructure": {"push_ops_per_sec": [entry]}}
    with pytest.raises(AssertionError, match="length"):
        validate_results_schema(bad_len)

    bad_scopes = {**valid, "batch_scopes": ["gpu_workload", "gpu_workload"]}
    with pytest.raises(AssertionError, match="batch_scopes mismatch"):
        validate_results_schema(bad_scopes)

    bad_counts_entry = {
        "median": 1000.0,
        "iqr": 50.0,
        "counts": {"requested_items": 10, "active_items": 11, "actual_items": 10},
    }
    bad_counts = {**valid, "xtructure": {"push_ops_per_sec": [bad_counts_entry, entry]}}
    with pytest.raises(AssertionError, match="active_items cannot exceed"):
        validate_results_schema(bad_counts)


def test_visualize_plot_performance_smoke_and_stale_cleanup(tmp_path):
    # Author: tinker495. Exercise visualize.plot_performance end-to-end in tmp_path:
    # GPU-eligible sweeps write PNG plots, while smoke-only sweeps skip plotting
    # and clean up stale PNGs so below-floor smoke runs never publish misleading charts.
    gpu_plan = resolve_batch_sizes([1024, 2048])
    gpu_payload = build_results_envelope(gpu_plan)
    gpu_payload["xtructure"] = {
        "push_ops_per_sec": [
            {"median": 1.0e6, "iqr": 1.0e5},
            {"median": 2.0e6, "iqr": 2.0e5},
        ]
    }
    gpu_payload["python"] = {
        "push_ops_per_sec": [
            {"median": 5.0e4, "iqr": 5.0e3},
            {"median": 6.0e4, "iqr": 6.0e3},
        ]
    }
    results_path = tmp_path / "stack_results.json"
    results_path.write_text(json.dumps(gpu_payload), encoding="utf-8")

    visualize.plot_performance(results_path)
    expected_plot = tmp_path / "stack_push_performance.png"
    assert expected_plot.is_file()
    assert expected_plot.stat().st_size > 0

    smoke_plan = resolve_batch_sizes([64, 512])
    smoke_payload = build_results_envelope(smoke_plan)
    smoke_payload["xtructure"] = {"push_ops_per_sec": [{"median": 1.0e4, "iqr": 1.0e3}] * 2}
    smoke_payload["python"] = {"push_ops_per_sec": [{"median": 5.0e3, "iqr": 5.0e2}] * 2}
    results_path.write_text(json.dumps(smoke_payload), encoding="utf-8")

    visualize.plot_performance(results_path)
    assert not expected_plot.exists()


def test_run_all_cli_forwards_common_and_heap_options(monkeypatch):
    calls = []
    monkeypatch.setattr(
        run_all,
        "run_script",
        lambda path, extra_args=None: calls.append((path, extra_args)),
    )
    monkeypatch.setattr(run_all, "display_summary_table", lambda: None)

    tyro.cli(
        run_all.main,
        args=[
            "--mode",
            "kernel",
            "--trials",
            "2",
            "--batch-sizes",
            "8,16",
            "--python-heap-insert-mode",
            "incremental",
            "--use-float32",
        ],
    )

    benchmark_calls = [(path, args) for path, args in calls if path.name.startswith("benchmark_")]
    assert len(benchmark_calls) == 4
    for path, args in benchmark_calls:
        assert args[:6] == [
            "--mode",
            "kernel",
            "--trials",
            "2",
            "--batch-sizes",
            "8,16",
        ]
        if path.name == "benchmark_heap.py":
            assert args[-2:] == ["--python-heap-insert-mode", "incremental"]

    assert calls[-1] == (Path(run_all.__file__).parent / "visualize.py", None)
