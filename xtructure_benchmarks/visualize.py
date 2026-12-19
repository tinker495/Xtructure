import json
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import tyro
from matplotlib.ticker import FuncFormatter

from xtructure_benchmarks.common import (
    GPU_WORKLOAD_MIN_BATCH_SIZE,
    human_format,
    list_container_result_files,
    select_gpu_report_indices,
)

matplotlib.use("Agg")


def plot_performance(results_path: Path):
    """
    Loads benchmark results from a JSON file and plots the performance comparison.
    """
    with open(results_path, "r") as f:
        data = json.load(f)

    all_batch_sizes = data["batch_sizes"]
    gpu_indices = select_gpu_report_indices(data)
    data_structure_name = results_path.stem.split("_")[0].capitalize()
    if not gpu_indices:
        removed_plots = []
        for stale_plot in sorted(
            results_path.parent.glob(f"{data_structure_name.lower()}_*_performance.png")
        ):
            stale_plot.unlink()
            removed_plots.append(stale_plot.name)
        if removed_plots:
            print(
                f"Removed stale GPU performance plot(s) for {data_structure_name}: "
                f"{', '.join(removed_plots)}"
            )
        print(
            f"Skipping GPU performance plots for {data_structure_name}: "
            f"no batch sizes >= {GPU_WORKLOAD_MIN_BATCH_SIZE:,} (smoke only)."
        )
        return

    batch_sizes = [all_batch_sizes[idx] for idx in gpu_indices]
    xtructure_data = data["xtructure"]
    python_data = data["python"]

    # Determine the operations (e.g., insert, lookup, push, pop)
    operations = list(xtructure_data.keys())

    for op in operations:
        plt.figure(figsize=(10, 6))
        ax = plt.gca()  # Get current axes

        op_name = op.replace("_ops_per_sec", "").capitalize()
        title = f"{data_structure_name} {op_name} Performance"

        # Extract median values and error bars from GPU-eligible batches in ascending order
        xtructure_values = []
        xtructure_errors = []
        python_values = []
        python_errors = []

        for idx in gpu_indices:
            result = xtructure_data[op][idx]
            if isinstance(result, dict):
                xtructure_values.append(result["median"])
                xtructure_errors.append(result["iqr"] / 2)  # Half IQR for error bars
            else:
                # Backward compatibility
                xtructure_values.append(result)
                xtructure_errors.append(0)

            py_result = python_data[op][idx]
            if isinstance(py_result, dict):
                python_values.append(py_result["median"])
                python_errors.append(py_result["iqr"] / 2)  # Half IQR for error bars
            else:
                # Backward compatibility
                python_values.append(py_result)
                python_errors.append(0)

        plt.errorbar(
            batch_sizes,
            xtructure_values,
            yerr=xtructure_errors,
            fmt="o-",
            label=f"xtructure.{data_structure_name}",
            capsize=5,
        )
        plt.errorbar(
            batch_sizes,
            python_values,
            yerr=python_errors,
            fmt="s--",
            label="Python Baseline",
            capsize=5,
        )

        plt.xscale("log", base=2)
        plt.yscale("log")

        # Apply human-readable format to the y-axis
        ax.yaxis.set_major_formatter(FuncFormatter(human_format))

        plt.xlabel("Batch Size (log scale)")
        plt.ylabel("Operations per Second")
        plt.title(title)
        plt.legend()
        plt.grid(True, which="both", ls="--")

        # Save the plot
        output_filename = (
            results_path.parent / f"{data_structure_name.lower()}_{op_name.lower()}_performance.png"
        )
        plt.savefig(output_filename)
        print(f"Saved plot to {output_filename}")
        plt.close()


def visualize_all():
    """
    Finds all benchmark result JSON files and generates plots for them.
    """
    results_dir = Path(__file__).parent / "results"

    for results_file in list_container_result_files(results_dir):
        print(f"Processing {results_file}...")
        plot_performance(results_file)


if __name__ == "__main__":
    tyro.cli(visualize_all)
