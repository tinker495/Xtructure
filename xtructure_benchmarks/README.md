# xtructure Performance Benchmarks

## Purpose

This suite of benchmarks is designed to measure and compare the performance of `xtructure`'s JAX-based data structures against their equivalent counterparts in standard Python. The primary focus is on how performance scales with increasing batch sizes, highlighting the advantages of GPU-based parallel processing for large-scale data manipulation.

[GPU workload validation](../CODING_STANDARDS.md#gpu-workload-validation) starts at 1,024 input items per batch. Use 1,024, 4,096, and 16,384 for the standard sweep, reporting the active count separately when masking is involved.

The following data structures are benchmarked:
- `xtructure.HashTable` vs. Python `dict`
- `xtructure.BGPQ` (Heap) vs. Python `heapq`
- `xtructure.Queue` vs. Python `collections.deque`
- `xtructure.Stack` vs. Python `list`

## Prerequisites

Ensure you have the necessary libraries installed with uv:

```bash
uv add "xtructure[cuda] @ git+https://github.com/tinker495/Xtructure.git@main"
```
Benchmark dependencies (`tyro` and `matplotlib`) are included by default, and local `uv sync` inside the repository installs Linux CUDA by default via `[tool.uv].default-groups`; select `xtructure[cuda]` for Linux CUDA package installs, `xtructure[tpu]` for TPU, or plain `xtructure` on CPU / pre-installed JAX environments.

## Usage

The entire benchmark and visualization process can be run from a single script. From the root directory of the project, execute the following command:

```bash
python3 xtructure_benchmarks/run_all.py
```

This will:
1. Run the benchmarks for each data structure.
2. Save the raw performance data into `.json` files.
3. Generate performance comparison graphs from the data.
4. Save the graphs as `.png` image files.

Fairness controls:
- `--mode kernel` measures just the kernel execution; `--mode e2e` includes input marshaling/H2D transfer for input-taking operations (`insert`, `lookup`, `enqueue`, `push`) on both sides and D2H output transfer on xtructure for operations returning results to the host (`lookup`, `delete`, `dequeue`, `pop`, where pre-populated Python containers already reside on the host).
- Heap benchmarks now default to `--python-heap-insert-mode auto`, timing both bulk heapify and incremental pushes and choosing the faster path as the baseline.

## Output

All output files are saved in the `xtructure_benchmarks/results/` directory.

- **JSON Files (`hashtable_results.json`, `heap_results.json`, `queue_results.json`, `stack_results.json`)**: These four standard container result files contain the raw benchmark data, measuring "operations per second" for both the `xtructure` and standard Python implementations across batch sizes. `run_all.py` and `visualize.py` read only these four standard files so stray JSON artifacts in `results/` are ignored.
- **PNG Files (`*_performance.png`)**: These files are graphical visualizations generated for GPU-eligible batch sizes (`>= 1,024`). Smoke-only runs (`< 1,024`) skip plotting and remove any stale PNGs for that container so results stay consistent with the latest JSON.
  - **X-axis**: Batch Size (on a log base 2 scale)
  - **Y-axis**: Operations per Second (on a log scale)
  - **Interpretation**: Higher values on the y-axis indicate better performance. The graphs clearly illustrate the performance difference as the amount of data processed in parallel increases.

## Measurement caveats

- **Pass timed operands as jit arguments, not closure constants.** A jitted
  callable whose operands are all captured by closure can be constant-folded
  by XLA into precomputed outputs; remove-side ops (pop/dequeue/delete_mins)
  then report impossible throughput (40M+ ops/s). The harness passes the
  container through `args_supplier` for this reason — keep that pattern when
  adding benchmarks.
- **Per-process compile lottery.** Identical code can land in fast or slow
  XLA plans per process (observed 2-5× on hashtable/heap ops). Single-process
  A/B numbers are not comparable; compare medians from multiple alternating
  processes of each arm.
- **Host-dispatch sensitivity.** Small-kernel ops (queue/stack) are dominated
  by per-call dispatch + device-sync host time on some hosts (notably WSL2),
  which can pin walls regardless of kernel count. Interpret absolute ops/s
  with the environment block recorded in the results JSON.
