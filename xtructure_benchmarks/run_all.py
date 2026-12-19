import json
import os
import subprocess
import sys
from pathlib import Path
from typing import List, Literal, Optional

import tyro

from xtructure_benchmarks.common import (
    GPU_WORKLOAD_MIN_BATCH_SIZE,
    human_format,
    list_container_result_files,
    parse_batch_sizes,
    resolve_batch_sizes,
    select_gpu_report_indices,
    select_smoke_indices,
)


def display_summary_table(results_dir: Optional[Path] = None):
    """Print largest GPU-eligible batch performance across container result files."""
    target_dir = results_dir if results_dir is not None else Path(__file__).parent / "results"
    rows = []
    smoke_only: List[tuple[str, List[int]]] = []
    for results_file in list_container_result_files(target_dir):
        with open(results_file, "r") as f:
            data = json.load(f)

        data_structure = results_file.stem.split("_")[0].capitalize()
        gpu_indices = select_gpu_report_indices(data)
        if not gpu_indices:
            smoke_indices = select_smoke_indices(data)
            smoke_sizes = [int(data["batch_sizes"][idx]) for idx in smoke_indices]
            smoke_only.append((data_structure, smoke_sizes))
            continue

        largest_batch_idx = gpu_indices[-1]
        largest_batch_size = int(data["batch_sizes"][largest_batch_idx])

        xtructure_data = data["xtructure"]
        python_data = data["python"]
        operations = list(xtructure_data.keys())

        for i, op in enumerate(operations):
            op_name = op.replace("_ops_per_sec", "")

            xtructure_result = xtructure_data[op][largest_batch_idx]
            python_result = python_data[op][largest_batch_idx]

            # Handle both old and new result formats
            if isinstance(xtructure_result, dict):
                xtructure_perf = xtructure_result["median"]
            else:
                xtructure_perf = xtructure_result

            if isinstance(python_result, dict):
                python_perf = python_result["median"]
            else:
                python_perf = python_result

            ratio = xtructure_perf / python_perf if python_perf > 0 else float("inf")

            rows.append(
                (
                    data_structure if i == 0 else "",
                    f"{largest_batch_size:,}" if i == 0 else "",
                    op_name,
                    human_format(xtructure_perf),
                    human_format(python_perf),
                    f"{ratio:.2f}x",
                )
            )

    if rows:
        headers = (
            "Data Structure",
            "Batch Size",
            "Operation",
            "xtructure Ops/Sec",
            "Python Ops/Sec",
            "Ratio (xtructure/Python)",
        )
        widths = [len(header) for header in headers]
        for row in rows:
            widths = [max(width, len(value)) for width, value in zip(widths, row)]

        def format_row(row):
            return "  ".join(value.rjust(width) for value, width in zip(row, widths))

        print(f"Benchmark Summary (Largest GPU Batch Size >= {GPU_WORKLOAD_MIN_BATCH_SIZE:,})")
        print(format_row(headers))
        print(format_row(tuple("-" * width for width in widths)))
        for row in rows:
            print(format_row(row))
    else:
        print(
            "Benchmark Summary: no GPU-eligible results "
            f"(batch size >= {GPU_WORKLOAD_MIN_BATCH_SIZE:,}) found."
        )

    if smoke_only:
        summary = ", ".join(
            f"{name} ({', '.join(str(s) for s in sizes)})" for name, sizes in smoke_only
        )
        print(
            f"CLI smoke-only results (< {GPU_WORKLOAD_MIN_BATCH_SIZE:,}; "
            f"excluded from GPU summary): {summary}"
        )


def run_script(script_path: Path, extra_args: Optional[List[str]] = None):
    """
    Runs a Python script in a subprocess with the correct PYTHONPATH.
    """
    print(f"--- Running {script_path.name} ---")

    # Copy the current environment and add the project root to PYTHONPATH
    env = os.environ.copy()
    project_root = Path(__file__).parent.parent
    env["PYTHONPATH"] = str(project_root) + os.pathsep + env.get("PYTHONPATH", "")

    # Enforce deterministic hash seed for fair comparison
    env["PYTHONHASHSEED"] = "42"

    # Check if we need to enable JAX 64-bit mode
    # We pass this via environment variable so it's set before any JAX import in the subprocess
    if "JAX_ENABLE_X64" in os.environ:
        env["JAX_ENABLE_X64"] = os.environ["JAX_ENABLE_X64"]

    try:
        cmd = [sys.executable, str(script_path)]
        if extra_args:
            cmd.extend(extra_args)
        subprocess.run(
            cmd,
            check=True,
            env=env,
            text=True,
        )
        print(f"--- Finished {script_path.name} successfully ---")
    except subprocess.CalledProcessError as e:
        print(f"!!! Error running {script_path.name} !!!")
        print("--- STDOUT ---")
        print(e.stdout)
        print("--- STDERR ---")
        print(e.stderr)
        # Re-raise the exception to stop the main script
        raise


def main(
    mode: Literal["kernel", "e2e"] = "e2e",
    trials: int = 10,
    batch_sizes: str = "",
    python_heap_insert_mode: Literal["auto", "bulk", "incremental"] = "auto",
    use_float32: bool = False,
) -> None:
    """
    Finds and runs all benchmark scripts, then runs the visualization script.

    Args:
        mode: Measure kernel execution or end-to-end transfer costs.
        trials: Number of timing trials per benchmark.
        batch_sizes: Comma-separated batch sizes (e.g. 1024,4096,16384).
        python_heap_insert_mode: Choose the Python heap insert algorithm for fairness.
        use_float32: Use JAX default precision instead of strict float64 fairness mode.
    """
    benchmarks_dir = Path(__file__).parent

    # Ensure results directory exists
    results_dir = benchmarks_dir / "results"
    results_dir.mkdir(exist_ok=True)

    # Validate batch_sizes once at the suite boundary so empty/non-positive inputs fail fast.
    batch_plan = resolve_batch_sizes(parse_batch_sizes(batch_sizes))

    # 1. Find and run all benchmark scripts
    benchmark_scripts = sorted(benchmarks_dir.glob("benchmark_*.py"))
    print(f"Found {len(benchmark_scripts)} benchmark scripts to run.")

    common_args: List[str] = ["--mode", mode, "--trials", str(trials)]
    if batch_sizes:
        common_args += ["--batch-sizes", batch_sizes]

    if not use_float32:
        # Set environment variable for this process and all subprocesses
        os.environ["JAX_ENABLE_X64"] = "True"
        print("🚀 Strict Fairness Mode (Default): JAX 64-bit floats ENABLED")
    else:
        print("⚠️  Relaxed Mode: Using JAX default precision (float32)")

    for script in benchmark_scripts:
        extra = list(common_args)
        if script.name == "benchmark_heap.py":
            extra += ["--python-heap-insert-mode", python_heap_insert_mode]
        run_script(script, extra_args=extra)

    # 2. Run the visualization script
    visualize_script = benchmarks_dir / "visualize.py"
    if visualize_script.exists():
        run_script(visualize_script)
    else:
        print(f"Warning: Visualization script not found at {visualize_script}")

    if not batch_plan.gpu_batch_sizes:
        print(
            "\n✅ CLI smoke benchmarks completed "
            f"(GPU plots skipped for batch sizes < {GPU_WORKLOAD_MIN_BATCH_SIZE:,})."
        )
    elif visualize_script.exists():
        print("\n✅ All benchmarks and visualizations completed successfully!")
    else:
        print("\n✅ All benchmarks completed (visualization script not found).")

    display_summary_table()


if __name__ == "__main__":
    tyro.cli(main)
