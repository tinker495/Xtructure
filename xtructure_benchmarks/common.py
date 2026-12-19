import gc
import json
import os
import platform
import time
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Any, Callable, Dict, List, Literal, Optional, Tuple

import jax
import jax.numpy as jnp
import numpy as np

from xtructure import FieldDescriptor, Xtructurable

RESULTS_DIR = Path(__file__).resolve().parent / "results"
GPU_WORKLOAD_MIN_BATCH_SIZE = 1024
DEFAULT_GPU_BATCH_SIZES: tuple[int, ...] = (1024, 4096, 16384)
CONTAINER_RESULT_FILENAMES: tuple[str, ...] = (
    "hashtable_results.json",
    "heap_results.json",
    "queue_results.json",
    "stack_results.json",
)

WorkloadScope = Literal["gpu_workload", "smoke"]
SweepScope = Literal["gpu_workload", "mixed", "smoke"]


@dataclass(frozen=True)
class BatchSweepPlan:
    """Validated benchmark batch sizes split into GPU workload and smoke scopes."""

    batch_sizes: tuple[int, ...]
    gpu_batch_sizes: tuple[int, ...]
    smoke_batch_sizes: tuple[int, ...]
    scope: SweepScope
    largest_gpu_batch_size: Optional[int]

    def validation_metadata(self) -> Dict[str, Any]:
        return {
            "gpu_min_batch_size": GPU_WORKLOAD_MIN_BATCH_SIZE,
            "scope": self.scope,
            "gpu_batch_sizes": list(self.gpu_batch_sizes),
            "smoke_batch_sizes": list(self.smoke_batch_sizes),
            "largest_gpu_batch_size": self.largest_gpu_batch_size,
        }


def parse_batch_sizes(value: str) -> Optional[List[int]]:
    """Parse the benchmark CLI's comma-separated batch-size option."""
    if not value:
        return None
    return [int(item.strip()) for item in value.split(",") if item.strip()]


def classify_batch_scope(batch_size: int) -> WorkloadScope:
    """Classify a single batch size against the GPU workload validation floor."""
    return "gpu_workload" if batch_size >= GPU_WORKLOAD_MIN_BATCH_SIZE else "smoke"


def resolve_batch_sizes(batch_sizes: Optional[Sequence[int]]) -> BatchSweepPlan:
    """Resolve and validate benchmark batch sizes consistently across all entry points."""
    raw = list(DEFAULT_GPU_BATCH_SIZES) if batch_sizes is None else [int(b) for b in batch_sizes]
    if not raw:
        raise ValueError("batch_sizes must contain at least one positive integer.")
    if any(b <= 0 for b in raw):
        raise ValueError(f"All batch_sizes must be positive integers, got {raw}.")

    deduped = tuple(dict.fromkeys(raw))
    gpu = tuple(b for b in deduped if b >= GPU_WORKLOAD_MIN_BATCH_SIZE)
    smoke = tuple(b for b in deduped if b < GPU_WORKLOAD_MIN_BATCH_SIZE)
    if gpu and smoke:
        scope: SweepScope = "mixed"
    elif gpu:
        scope = "gpu_workload"
    else:
        scope = "smoke"
    return BatchSweepPlan(
        batch_sizes=deduped,
        gpu_batch_sizes=gpu,
        smoke_batch_sizes=smoke,
        scope=scope,
        largest_gpu_batch_size=max(gpu) if gpu else None,
    )


def build_results_envelope(plan: BatchSweepPlan) -> Dict[str, Any]:
    """Create the shared result payload header for all container benchmarks."""
    return {
        "batch_sizes": list(plan.batch_sizes),
        "batch_scopes": [classify_batch_scope(b) for b in plan.batch_sizes],
        "validation": plan.validation_metadata(),
        "xtructure": {},
        "python": {},
        "environment": get_system_info(),
    }


def select_gpu_report_indices(results: Dict[str, Any]) -> List[int]:
    """Return GPU-eligible (>= 1,024) batch indices sorted ascending by batch size."""
    batch_sizes = results.get("batch_sizes", [])
    eligible = [
        (int(size), idx)
        for idx, size in enumerate(batch_sizes)
        if int(size) >= GPU_WORKLOAD_MIN_BATCH_SIZE
    ]
    eligible.sort()
    return [idx for _, idx in eligible]


def select_smoke_indices(results: Dict[str, Any]) -> List[int]:
    """Return below-floor (< 1,024) smoke batch indices sorted ascending by batch size."""
    batch_sizes = results.get("batch_sizes", [])
    smoke = [
        (int(size), idx)
        for idx, size in enumerate(batch_sizes)
        if int(size) < GPU_WORKLOAD_MIN_BATCH_SIZE
    ]
    smoke.sort()
    return [idx for _, idx in smoke]


def list_container_result_files(results_dir: Path = RESULTS_DIR) -> List[Path]:
    """Return existing result JSON files for the four standard container benchmarks."""
    return [
        results_dir / filename
        for filename in CONTAINER_RESULT_FILENAMES
        if (results_dir / filename).exists()
    ]


def human_format(num, pos=None):
    num = float("{:.3g}".format(num))
    magnitude = 0
    while abs(num) >= 1000:
        magnitude += 1
        num /= 1000.0
    return "{}{}".format(
        "{:f}".format(num).rstrip("0").rstrip("."), ["", "K", "M", "B", "T"][magnitude]
    )


def validate_results_schema(results: Dict[str, Any]) -> None:
    """
    Validates that the results dictionary has consistent shapes and symmetric ops.

    Requirements:
      - keys: batch_sizes, xtructure, python
      - operations present under xtructure and python are identical
      - for every operation, list lengths equal len(batch_sizes)
      - entries are either numbers or dicts with {median, iqr}
    Raises AssertionError on violation.
    """
    assert isinstance(results, dict), "results must be a dict"
    assert "batch_sizes" in results and isinstance(results["batch_sizes"], list), (
        "results must contain a list 'batch_sizes'"
    )
    batch_sizes = results["batch_sizes"]
    assert "xtructure" in results and isinstance(results["xtructure"], dict), (
        "results must contain dict 'xtructure'"
    )
    assert "python" in results and isinstance(results["python"], dict), (
        "results must contain dict 'python'"
    )

    # Optional environment and GPU workload validation metadata
    if "environment" in results:
        assert isinstance(results["environment"], dict), "environment must be a dict"
    if "batch_scopes" in results:
        batch_scopes = results["batch_scopes"]
        assert isinstance(batch_scopes, list) and len(batch_scopes) == len(batch_sizes), (
            "batch_scopes must align with batch_sizes"
        )
        expected_scopes = [classify_batch_scope(int(b)) for b in batch_sizes]
        assert batch_scopes == expected_scopes, (
            f"batch_scopes mismatch: {batch_scopes} vs {expected_scopes}"
        )
    if "validation" in results:
        validation = results["validation"]
        assert isinstance(validation, dict), "validation must be a dict"
        assert validation.get("gpu_min_batch_size") == GPU_WORKLOAD_MIN_BATCH_SIZE, (
            "validation.gpu_min_batch_size mismatch"
        )
    if "batch_metadata" in results:
        batch_metadata = results["batch_metadata"]
        assert isinstance(batch_metadata, list) and len(batch_metadata) == len(batch_sizes), (
            "batch_metadata must align with batch_sizes"
        )
        for entry, expected_size in zip(batch_metadata, batch_sizes):
            assert isinstance(entry, dict), "each batch_metadata entry must be a dict"
            assert int(entry["batch_size"]) == int(expected_size), (
                f"batch_metadata batch_size mismatch: {entry['batch_size']} vs {expected_size}"
            )

    x_ops = set(results["xtructure"].keys())
    p_ops = set(results["python"].keys())
    assert x_ops == p_ops, (
        f"operation keys mismatch between xtructure and python: {x_ops} vs {p_ops}"
    )

    for op in x_ops:
        x_list = results["xtructure"][op]
        p_list = results["python"][op]
        assert isinstance(x_list, list) and isinstance(p_list, list), (
            f"'{op}' entries must be lists"
        )
        assert len(x_list) == len(batch_sizes), (
            f"xtructure['{op}'] length {len(x_list)} != len(batch_sizes) {len(batch_sizes)}"
        )
        assert len(p_list) == len(batch_sizes), (
            f"python['{op}'] length {len(p_list)} != len(batch_sizes) {len(batch_sizes)}"
        )

        def _validate_entry(e: Any) -> None:
            if isinstance(e, (int, float)):
                return
            assert isinstance(e, dict) and "median" in e and "iqr" in e, (
                "each entry must be a number or a dict with 'median' and 'iqr'"
            )
            if "counts" in e:
                counts = e["counts"]
                assert isinstance(counts, dict), "counts must be a dict"
                for field in ("requested_items", "active_items", "actual_items"):
                    assert field in counts and int(counts[field]) >= 0, (
                        f"counts.{field} must be a non-negative integer"
                    )
                assert int(counts["active_items"]) <= int(counts["requested_items"]), (
                    "counts.active_items cannot exceed counts.requested_items"
                )

        for e in x_list:
            _validate_entry(e)
        for e in p_list:
            _validate_entry(e)


def _ops_stats(
    num_ops: int,
    durations: Iterable[float],
    *,
    unit: Optional[str] = None,
    counts: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Compute median/IQR/P99 throughput from per-trial durations."""
    if num_ops <= 0:
        raise ValueError(f"Throughput denominator num_ops must be positive, got {num_ops}.")
    durations_arr = np.asarray(list(durations), dtype=np.float64)
    if durations_arr.size == 0 or not bool(np.all(durations_arr > 0)):
        raise ValueError("All benchmark trial durations must be strictly positive.")
    ops = num_ops / durations_arr

    median_ops = float(np.median(ops))
    q75, q25 = np.percentile(ops, [75, 25])
    p99_ops = float(np.percentile(ops, 1))

    stats: Dict[str, Any] = {
        "median": median_ops,
        "iqr": float(q75 - q25),
        "p99_ops": p99_ops,
        "denominator": int(num_ops),
    }
    if unit is not None:
        stats["unit"] = unit
    if counts is not None:
        stats["counts"] = dict(counts)
    return stats


def verify_operation_counts(
    *,
    op_name: str,
    unit: str,
    requested_items: int,
    active_items: int,
    actual_items: int,
    expected_actual: Optional[int] = None,
    extra: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Validate and package out-of-timer operation counts so failed runs never pass."""
    req = int(requested_items)
    active = int(active_items)
    actual = int(actual_items)
    if req < 0 or active < 0 or actual < 0:
        raise RuntimeError(
            f"{op_name}: negative count detected (req={req}, active={active}, actual={actual})."
        )
    if active > req:
        raise RuntimeError(f"{op_name}: active_items ({active}) exceeded requested_items ({req}).")
    if expected_actual is not None and actual != int(expected_actual):
        raise RuntimeError(
            f"{op_name}: actual_items ({actual}) != expected ({int(expected_actual)}) "
            f"[requested={req}, active={active}]."
        )
    payload: Dict[str, Any] = {
        "unit": unit,
        "requested_items": req,
        "active_items": active,
        "actual_items": actual,
    }
    if extra:
        payload.update(extra)
    return payload


def get_system_info() -> dict[str, str | float | list[str]]:
    """Captures system environment information for reproducibility."""
    info: dict[str, str | float | list[str]] = {
        "system": platform.system(),
        "release": platform.release(),
        "version": platform.version(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "python_version": platform.python_version(),
    }
    try:
        import jax

        info["jax_version"] = jax.__version__
        info["jax_backend"] = jax.default_backend()
        devices = jax.devices()
        if devices:
            # Simplify device list to avoid clutter
            device_types = [f"{d.platform}:{d.device_kind}" for d in devices]
            info["jax_devices"] = device_types
    except ImportError:
        pass

    if hasattr(os, "getloadavg"):
        try:
            info["load_avg_1min"] = os.getloadavg()[0]
        except OSError:
            pass

    return info


def check_system_load(threshold: float = 2.0) -> None:
    """Warns if system load is high."""
    if hasattr(os, "getloadavg"):
        try:
            load = os.getloadavg()[0]
            if load > threshold:
                print(
                    f"\n⚠️  WARNING: High system load detected ({load:.2f} > {threshold}). Results may be noisy.\n"
                )
        except OSError:
            pass


class BenchmarkValue(Xtructurable):
    """
    A standard data structure for use across all benchmarks.
    It contains a mix of different data types and shapes to provide a
    representative workload.
    """

    id: Annotated[jax.Array, FieldDescriptor.scalar(dtype=jnp.uint32)]
    timestamp: Annotated[jax.Array, FieldDescriptor.scalar(dtype=jnp.uint32)]
    position: Annotated[jax.Array, FieldDescriptor.tensor(dtype=jnp.float32, shape=(3,))]
    embedding: Annotated[jax.Array, FieldDescriptor.tensor(dtype=jnp.float16, shape=(128,))]


@dataclass(frozen=True, slots=True)
class PythonBenchmarkValue:
    """
    Python equivalent of BenchmarkValue for strict fairness.
    Using __slots__ for memory efficiency similar to how JAX arrays are packed,
    though Python objects still have overhead.
    """

    id: int
    timestamp: int
    position: Tuple[float, ...]
    embedding: Tuple[float, ...]

    def __hash__(self):
        # Mimic structural hashing
        return hash((self.id, self.timestamp, self.position))

    def __lt__(self, other):
        # For heap comparisons
        if not isinstance(other, PythonBenchmarkValue):
            return NotImplemented
        return self.id < other.id


def host_values_to_python(host_values: BenchmarkValue) -> List[PythonBenchmarkValue]:
    """Convert already-on-host Struct-of-Arrays values to Python List-of-Structs."""
    ids = host_values.id.tolist()
    timestamps = host_values.timestamp.tolist()
    positions = host_values.position.tolist()
    embeddings = host_values.embedding.tolist()

    return [
        PythonBenchmarkValue(id=i, timestamp=t, position=tuple(p), embedding=tuple(e))
        for i, t, p, e in zip(ids, timestamps, positions, embeddings)
    ]


def to_python_values(jax_values: BenchmarkValue) -> List[PythonBenchmarkValue]:
    """Converts JAX Struct-of-Arrays to Python List-of-Structs for fair comparison."""
    return host_values_to_python(jax.device_get(jax_values))


@dataclass(frozen=True)
class PreparedValues:
    """Reusable per-batch device, host, and Python views built with one D2H copy."""

    device: BenchmarkValue
    host: BenchmarkValue
    python: List[PythonBenchmarkValue]


def prepare_benchmark_values(batch_size: int, key: jax.Array) -> PreparedValues:
    """Generate one random BenchmarkValue batch and materialize its host/Python views once."""
    device_values = BenchmarkValue.random(shape=(batch_size,), key=key)
    host_values = jax.device_get(device_values)
    return PreparedValues(
        device=device_values,
        host=host_values,
        python=host_values_to_python(host_values),
    )


def make_device_args_supplier(
    mode: str,
    device_args: Tuple[Any, ...],
    host_args: Tuple[Any, ...],
) -> Callable[[], Tuple[Any, ...]]:
    """Build a shared args supplier: kernel passes device buffers; e2e measures H2D put."""
    if mode == "e2e":
        return lambda: tuple(jax.device_put(arg) for arg in host_args)
    return lambda: device_args


def measure_jax_trials(
    func: Callable[..., Any],
    trials: int = 10,
    warmup: int = 5,
    include_device_transfer: bool = False,
    args_supplier: Optional[Callable[[], Tuple[Any, ...]]] = None,
) -> Tuple[List[float], Any]:
    """JIT, warm up, measure JAX latency, and return ``(durations, last_result)``."""
    jitted = jax.jit(func)

    def _invoke():
        args = args_supplier() if args_supplier else ()
        result = jitted(*args)
        jax.block_until_ready(result)
        if include_device_transfer:
            _ = jax.device_get(result)
        return result

    # Warmup to avoid counting compilation and stabilize caches
    # Interleave GC to ensure clean state
    last_result: Any = None
    for _ in range(max(1, warmup)):
        result = _invoke()
        del result
        gc.collect()

    durations: List[float] = []
    for trial_idx in range(trials):
        # Release any prior device result before GC and before timing starts so
        # previous buffer deallocation is never billed to the next trial.
        last_result = None
        gc.collect()

        start = time.perf_counter()
        result = _invoke()
        end = time.perf_counter()
        durations.append(end - start)
        if trial_idx == trials - 1:
            last_result = result
        del result

    return durations, last_result


def run_jax_trials(
    func: Callable[..., Any],
    trials: int = 10,
    warmup: int = 5,
    include_device_transfer: bool = False,
    args_supplier: Optional[Callable[[], Tuple[Any, ...]]] = None,
) -> List[float]:
    """JIT, warm up, and measure JAX function latency per trial."""
    durations, _ = measure_jax_trials(
        func,
        trials=trials,
        warmup=warmup,
        include_device_transfer=include_device_transfer,
        args_supplier=args_supplier,
    )
    return durations


def measure_python_trials(
    func: Callable[..., Any],
    trials: int = 10,
    warmup: int = 5,
    disable_gc: bool = False,
    setup: Optional[Callable[[], Any]] = None,
) -> Tuple[List[float], Any]:
    """Measure Python latency and return ``(durations, last_result)``.

    When ``setup`` is given, it runs before the timer starts on every warmup and
    timed trial and its return value is passed to ``func`` so container setup or
    copying is never billed to the timed operation.
    """

    def _run_once(state: Any) -> Any:
        return func() if setup is None else func(state)

    last_result: Any = None
    # Warmup
    for _ in range(max(1, warmup)):
        state = setup() if setup is not None else None
        result = _run_once(state)
        del result, state
        gc.collect()

    durations: List[float] = []

    # Phase 1: Latency Measurement (No tracemalloc overhead)
    gc_was_enabled = gc.isenabled()
    if disable_gc:
        gc.disable()

    try:
        for trial_idx in range(trials):
            # Drop any prior trial result before GC and before timing starts so
            # previous container deallocation is never billed to the next trial.
            last_result = None
            # If disable_gc is True, we force GC between trials to ensure fair start
            if disable_gc:
                if gc_was_enabled:
                    gc.enable()
                    gc.collect()
                    gc.disable()
            else:
                # If GC is enabled (strict mode), we still collect before run
                # to start from clean slate, but let GC run during execution.
                gc.collect()

            state = setup() if setup is not None else None
            start = time.perf_counter()
            result = _run_once(state)
            end = time.perf_counter()
            durations.append(end - start)
            if trial_idx == trials - 1:
                last_result = result
            del result, state
    finally:
        if disable_gc and gc_was_enabled:
            gc.enable()

    return durations, last_result


def run_python_trials(
    func: Callable[..., Any],
    trials: int = 10,
    warmup: int = 5,
    disable_gc: bool = False,
    setup: Optional[Callable[[], Any]] = None,
) -> List[float]:
    """Run a Python function multiple times and return per-trial durations."""
    durations, _ = measure_python_trials(
        func,
        trials=trials,
        warmup=warmup,
        disable_gc=disable_gc,
        setup=setup,
    )
    return durations


def throughput_stats(
    num_ops: int,
    durations: Iterable[float],
    *,
    unit: Optional[str] = None,
    counts: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Public helper to compute ops/sec statistics with optional unit and count metadata."""
    return _ops_stats(num_ops, durations, unit=unit, counts=counts)


def run_linear_container_benchmarks(
    *,
    container_name: str,
    container_class: Any,
    add_method: str,
    remove_method: str,
    python_add: Callable[[List[PythonBenchmarkValue]], Any],
    python_remove_setup: Callable[[List[PythonBenchmarkValue]], Any],
    python_remove: Callable[[Any, int], Any],
    mode: str = "kernel",
    trials: int = 10,
    batch_sizes: Optional[List[int]] = None,
    output_path: str | Path,
    title: str,
) -> None:
    """Run the shared Queue/Stack benchmark shape with per-batch isolated capacity."""
    plan = resolve_batch_sizes(batch_sizes)
    resolved_batch_sizes = list(plan.batch_sizes)

    check_system_load()

    results = build_results_envelope(plan)
    results["batch_metadata"] = []

    print(f"Running {container_name} Benchmarks...")
    try:
        print(f"JAX backend: {jax.default_backend()}")
        print("JAX devices:", ", ".join([d.platform + ":" + d.device_kind for d in jax.devices()]))
    except Exception:
        pass

    add_key = f"{add_method}_ops_per_sec"
    remove_key = f"{remove_method}_ops_per_sec"

    for batch_size in resolved_batch_sizes:
        print(f"  Batch Size: {batch_size}")
        key = jax.random.PRNGKey(batch_size)
        prepared = prepare_benchmark_values(batch_size, key)

        def materialize_items(include_preprocessing: bool):
            return to_python_values(prepared.device) if include_preprocessing else prepared.python

        # Size each container solely from its own batch_size so sweep composition never
        # changes storage capacity or packed layout for the same batch size.
        requested_capacity = batch_size * 2
        container = container_class.build(max_size=requested_capacity, value_class=BenchmarkValue)

        add_args_supplier = make_device_args_supplier(mode, (prepared.device,), (prepared.host,))
        add_durations, added_container = measure_jax_trials(
            lambda batch: getattr(container, add_method)(batch),
            trials=trials,
            args_supplier=add_args_supplier,
        )
        add_unit = f"{add_method}_items"
        jax_add_counts = verify_operation_counts(
            op_name=f"{container_name}.{add_method} (xtructure)",
            unit=add_unit,
            requested_items=batch_size,
            active_items=batch_size,
            actual_items=int(added_container.size),
            expected_actual=batch_size,
        )
        add_stats = throughput_stats(
            batch_size, add_durations, unit=add_unit, counts=jax_add_counts
        )

        filled_container = added_container
        jax.block_until_ready(filled_container)
        # The container must be a jit ARGUMENT: as a closure constant XLA
        # can fold the whole remove into precomputed outputs (impossible
        # 40M+ ops/s readings).
        remove_durations, (after_remove, _) = measure_jax_trials(
            lambda container: getattr(container, remove_method)(batch_size),
            trials=trials,
            include_device_transfer=(mode == "e2e"),
            args_supplier=lambda: (filled_container,),
        )
        remove_unit = f"{remove_method}_items"
        jax_removed = int(filled_container.size) - int(after_remove.size)
        jax_remove_counts = verify_operation_counts(
            op_name=f"{container_name}.{remove_method} (xtructure)",
            unit=remove_unit,
            requested_items=batch_size,
            active_items=int(filled_container.size),
            actual_items=jax_removed,
            expected_actual=batch_size,
            extra={"remaining_size": int(after_remove.size)},
        )
        remove_stats = throughput_stats(
            batch_size, remove_durations, unit=remove_unit, counts=jax_remove_counts
        )

        results["xtructure"].setdefault(add_key, []).append(add_stats)
        results["xtructure"].setdefault(remove_key, []).append(remove_stats)

        def python_add_op():
            return python_add(materialize_items(mode == "e2e"))

        add_durations, py_added = measure_python_trials(python_add_op, trials=trials)
        py_add_counts = verify_operation_counts(
            op_name=f"{container_name}.{add_method} (python)",
            unit=add_unit,
            requested_items=batch_size,
            active_items=batch_size,
            actual_items=len(py_added),
            expected_actual=batch_size,
        )
        add_stats = throughput_stats(batch_size, add_durations, unit=add_unit, counts=py_add_counts)

        # Build the populated host baseline container outside the timer so remove latency
        # excludes initial container construction and matches JAX's pre-filled container.
        # Consistent with benchmark_heapq_delete, remove-side e2e only adds D2H transfer
        # on JAX because the pre-populated host Python container already returns host items.
        remove_durations, py_removed = measure_python_trials(
            lambda py_container: python_remove(py_container, batch_size),
            trials=trials,
            setup=lambda: python_remove_setup(prepared.python),
        )
        py_remove_counts = verify_operation_counts(
            op_name=f"{container_name}.{remove_method} (python)",
            unit=remove_unit,
            requested_items=batch_size,
            active_items=len(prepared.python),
            actual_items=len(py_removed),
            expected_actual=batch_size,
        )
        remove_stats = throughput_stats(
            batch_size, remove_durations, unit=remove_unit, counts=py_remove_counts
        )

        results["python"].setdefault(add_key, []).append(add_stats)
        results["python"].setdefault(remove_key, []).append(remove_stats)
        results["batch_metadata"].append(
            {
                "batch_size": batch_size,
                "requested_capacity": requested_capacity,
                "allocated_capacity": int(container.max_size),
                "initial_occupancy": {
                    add_method: 0,
                    remove_method: int(filled_container.size),
                },
                "active_items": batch_size,
            }
        )

    validate_results_schema(results)
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w") as f:
        json.dump(results, f, indent=4)

    print(f"{container_name} benchmark results saved to {output_path}")
    print_results_table(results, title)


def _capacity_label(meta: Optional[Dict[str, Any]], op_name: str) -> str:
    if not meta:
        return "-"
    regimes = meta.get("regimes")
    if isinstance(regimes, dict):
        regime_key = "multilevel_sift" if op_name.startswith("multilevel_") else "single_block"
        regime = regimes.get(regime_key)
        if isinstance(regime, dict):
            return f"{int(regime['allocated_capacity']):,} (b={int(regime['branch_size'])})"
    if "allocated_capacity" in meta:
        return f"{int(meta['allocated_capacity']):,}"
    if "allocated_slots" in meta:
        return f"{int(meta['allocated_slots']):,} slots"
    return "-"


def _counts_label(entry: Any) -> str:
    if isinstance(entry, dict) and isinstance(entry.get("counts"), dict):
        counts = entry["counts"]
        actual = int(counts["actual_items"])
        requested = int(counts["requested_items"])
        return f"{actual:,}/{requested:,}"
    return "-"


def _print_indexed_table(results: Dict[str, Any], indices: List[int], title: str) -> None:
    batch_sizes = results.get("batch_sizes", [])
    batch_metadata = results.get("batch_metadata")
    xtructure_results = results.get("xtructure", {})
    python_results = results.get("python", {})

    operations = list(xtructure_results.keys())
    rows = []

    for i in indices:
        size = batch_sizes[i]
        meta = (
            batch_metadata[i]
            if isinstance(batch_metadata, list) and i < len(batch_metadata)
            else None
        )
        for op in operations:
            op_name = op.replace("_ops_per_sec", "")
            cap_label = _capacity_label(meta, op_name)

            # Add row for xtructure
            xtructure_data = xtructure_results.get(op, [])[i]
            xtructure_p99 = "-"
            if isinstance(xtructure_data, dict):
                xtructure_perf = xtructure_data["median"]
                xtructure_iqr = xtructure_data["iqr"]
                if "p99_ops" in xtructure_data:
                    xtructure_p99 = human_format(xtructure_data["p99_ops"])
            else:
                xtructure_perf = xtructure_data
                xtructure_iqr = 0

            rows.append(
                (
                    f"{size:,}",
                    cap_label,
                    op_name,
                    "xtructure",
                    _counts_label(xtructure_data),
                    human_format(xtructure_perf),
                    f"±{human_format(xtructure_iqr)}",
                    xtructure_p99,
                )
            )

            # Add row for python
            python_data = python_results.get(op, [])[i]
            python_p99 = "-"
            if isinstance(python_data, dict):
                python_perf = python_data["median"]
                python_iqr = python_data["iqr"]
                if "p99_ops" in python_data:
                    python_p99 = human_format(python_data["p99_ops"])
            else:
                python_perf = python_data
                python_iqr = 0

            rows.append(
                (
                    "",
                    "",
                    op_name,
                    "python",
                    _counts_label(python_data),
                    human_format(python_perf),
                    f"±{human_format(python_iqr)}",
                    python_p99,
                )
            )

    headers = (
        "Batch Size",
        "Capacity",
        "Operation",
        "Implementation",
        "Actual/Req",
        "Ops/Sec (Median)",
        "IQR",
        "P99",
    )
    widths = [len(header) for header in headers]
    for row in rows:
        widths = [max(width, len(value)) for width, value in zip(widths, row)]

    def format_row(row):
        return "  ".join(value.rjust(width) for value, width in zip(row, widths))

    print(title)
    print(format_row(headers))
    print(format_row(tuple("-" * width for width in widths)))
    for row in rows:
        print(format_row(row))


def print_results_table(results: Dict[str, Any], title: str):
    """Print GPU-eligible benchmark results separately from below-floor CLI smoke runs."""
    gpu_indices = select_gpu_report_indices(results)
    smoke_indices = select_smoke_indices(results)
    if gpu_indices:
        _print_indexed_table(results, gpu_indices, title)
    if smoke_indices:
        smoke_title = (
            f"{title} [CLI Smoke Check (< {GPU_WORKLOAD_MIN_BATCH_SIZE:,}); "
            "excluded from GPU performance]"
        )
        _print_indexed_table(results, smoke_indices, smoke_title)
