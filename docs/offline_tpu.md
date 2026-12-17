# Offline TPU compilation and CPU checks

Use a compile-only TPU mesh to estimate how much device memory a stored
container occupies. Run a separate CPU process to check kernel arithmetic
and sharding. These are manual checks. A successful compilation says nothing
about timing, peak memory or correctness on physical TPU hardware.

## Keep the compiler separate from CUDA

`xtructure` exposes a single package, runtime path, and public API across GPU, TPU, and CPU. Accelerator backend plugins live in separate optional extras (`xtructure[cuda]` vs. `xtructure[tpu]`), so installing only `xtructure[tpu]` or plain `xtructure` (without `[cuda]`) never pulls `jax-cuda*` or `nvidia-*` wheels:

| Environment | Recommended install command |
| --- | --- |
| Linux GPU (CUDA) | `pip install "xtructure[cuda] @ git+https://github.com/tinker495/Xtructure.git@main"` |
| Cloud TPU VM (fresh environment) | `pip install "xtructure[tpu] @ git+https://github.com/tinker495/Xtructure.git@main"` |
| Pre-installed TPU JAX (Kaggle `v5e-8`, Colab `v5e-1` / `v6e-1`) | `pip install "xtructure @ git+https://github.com/tinker495/Xtructure.git@main"` |
| CPU / macOS / Windows | `pip install "xtructure @ git+https://github.com/tinker495/Xtructure.git@main"` |

For pre-installed TPU notebooks whose runtime already ships `jax>=0.11.2` and `libtpu`, plain `xtructure` reuses the existing TPU JAX runtime directly; if the pre-installed JAX release is older than `0.11.2`, install `xtructure[tpu]` instead. `[tool.uv].conflicts` between `cuda` and `tpu` is enforced only when running `uv` directly inside the `Xtructure` project (not by `pip` or external consumer projects installing `xtructure` as a dependency), so never combine `[cuda,tpu]` in any installer.

To create an isolated offline TPU environment from a parent checkout directory containing `Xtructure/`, install the `[tpu]` extra directly (passing `--no-config` prevents an outer umbrella `pyproject.toml` from injecting workspace CUDA overrides):

```bash
uv venv --python 3.12 runs/xtructure-135/tpu-env
uv --no-config pip install --python runs/xtructure-135/tpu-env/bin/python -e './Xtructure[tpu]'
uv pip list --editable --python runs/xtructure-135/tpu-env/bin/python
uv pip list --python runs/xtructure-135/tpu-env/bin/python
```

Confirm that `uv pip list --editable` lists this checkout, and check the full `uv pip list` output (without `--editable`) to verify no `jax-cuda*` or `nvidia-*` wheels are installed.

Inside a standalone `Xtructure/` checkout, plain `uv sync` defaults to Linux CUDA (`[tool.uv].default-groups = ["dev", "cuda"]`). Create a CUDA-free TPU environment by disabling the default `cuda` group (`uv sync --locked --no-default-groups --extra tpu`, or `uv sync --locked --no-group cuda --extra tpu` with dev tools). Because `uv sync` installs into `.venv` by default, either pass `.venv/bin/python` to the `aot` command below (or set `UV_PROJECT_ENVIRONMENT=runs/xtructure-135/tpu-env`) and run the `cpu` command in a separate CPU-only environment created without `[tpu]` (for example, `UV_PROJECT_ENVIRONMENT=runs/xtructure-135/cpu-env uv sync --locked --no-default-groups --group dev`).

## Run the local driver

The verification driver and its output live outside the source distribution.
The following commands assume a local `runs/xtructure-135/audit.py` implementing
the recipes below, a TPU environment at `runs/xtructure-135/tpu-env` (or `.venv`
when synced inside a standalone checkout), and a separate CPU development
environment (for example `.venv` in an umbrella workspace or `runs/xtructure-135/cpu-env`
synced with `--no-default-groups --group dev`). Run the second command in a fresh
process so XLA sees the device count before JAX initializes.

```bash
runs/xtructure-135/tpu-env/bin/python runs/xtructure-135/audit.py aot
JAX_PLATFORMS=cpu XLA_FLAGS=--xla_force_host_platform_device_count=8 .venv/bin/python runs/xtructure-135/audit.py cpu
```

Expect five measured rows and one collective compilation per generation,
and two CPU checks. Report each failure and continue with independent cases.
Exit with status 1 on missing or failed required results, and 0 on success.
Keep the revision, working diff, package versions, input and output shapes,
console results and compiler artifacts together in a local run directory.

## Compile a replicated state update

1. Request each topology through `jax.experimental.topologies.get_topology_desc`
   with `platform="tpu"`. The labels `v5e:2x2` and `v6e:2x2` correspond to
   `topology_name="v5e=2x2"` and `"v6e=2x2"`. Check that all four devices
   have the expected kind (`TPU v5 lite` or `TPU v6 lite`).
2. Enter `jax.set_mesh(Mesh(devices, ("d",)))` before tracing. Confirm
   `xtructure.core.target_platform() == "tpu"`. A previously traced Python
   branch can retain the host backend choice.
3. Use `jax.eval_shape` on each initializer and on `V.default((128,))`.
   Pass state and batch as dynamic abstract inputs to `jax.jit`. Specify
   `NamedSharding(mesh, P())` for each input and the entire output, where
   `P` is `jax.sharding.PartitionSpec`. Lower and compile without invoking
   the executable. Return only the updated state to keep byte counts comparable.
4. Repeat with the first device alone on the same mesh axis. Compare the
   two output sizes before interpreting the result as per-device storage.

Use an `Xtructurable` value class `V` with one scalar `uint32` field named
`key`. The batch `x` contains 128 values and the BGPQ key array `k` has
shape `(128,)` and dtype `float32`.

| Case | Abstract state or batch | Output |
| --- | --- | --- |
| Queue | `Queue.build(1024, V)` | `state.enqueue(x)` |
| Stack | `Stack.build(1024, V)` | `state.push(x)` |
| BGPQ | `BGPQ.build(1024, 128, V)` | `state.insert(k, x)` |
| HashTable | `HashTable.build(V, seed=0, capacity=1024)` | `state.parallel_insert(x)[0]` |
| Aggregate | 128 rows of the aggregate class below | `x.packed` |

For the aggregate case use a separate `Xtructurable` with
`bitpack="aggregate"`. Declare `flags` as 17 booleans at one bit each and
`codes` as six unsigned bytes at three bits each. This exercises both full
words and a partial word stored in the byte tail.

## Interpret the ratio

Divide `compiled.memory_analysis().output_size_in_bytes` by the sum of
`prod(shape) * dtype.itemsize` over the leaves of `lowered.out_info`.
Count the actual stored arrays, including packed words, tail and dynamic
metadata. For example, a Queue with 1,024 four-byte rows and two 32-bit
cursors has 4,104 logical bytes. Do not multiply by the number of replicas.

Report `ratio=N/A` and fail the measurement if either size is unavailable
or nonpositive, or the single-device control disagrees. Keep the original
compilation status. Report argument, temporary and alias bytes separately.
The ratio includes compiler allocation overhead as well as layout padding.
It cannot isolate the contribution of a particular tile size.

Save raw `cost_analysis()` results and the optimized HLO from `as_text()`
when available. Identify unsupported diagnostics explicitly. Compare the
same targets, versions and shapes across revisions, as
[JAX compiler analyses](https://docs.jax.dev/en/latest/aot.html) can vary
by backend and release.

## Check communication and kernel behavior

- **TPU lowering.** On each four-device mesh, use `jax.shard_map` with
  `P("d", None)` on a global `float32[16,128]` array. Each sender passes
  four rows and a zeroed output of the same shape to
  `jax.lax.ragged_all_to_all`. Use input offsets 0 through 3, unit send and
  receive counts, and four copies of the sender index as output offsets.
  All four vectors use `int32`. Return the exchange result, check that the
  lowered IR contains the collective and compile it.
- **CPU kernel.** Pass `interpret=pltpu.InterpretParams(detect_races=True, dma_execution_mode="on_wait", out_of_bounds_reads="raise")`
  to `jax.pallas.pallas_call` with `jax.pallas.tpu` imported as `pltpu`.
  Increment a row-major `float32[8,128]` array containing 0 through 1023.
  Synchronize and compare every result with 1 through 1024. Propagate
  race and bounds errors. This checks the interpreter on the executed path.
- **CPU fallback.** XLA CPU in JAX 0.12.1 lacks the ragged collective.
  Distribute an `int32[8,8]` matrix containing 0 through 63 by row using
  `NamedSharding` on eight CPU devices. Inside `shard_map`, gather the rows
  with tiled `lax.all_gather`, select the column indexed by the local axis
  index and return it as one row. Confirm eight shards and compare the
  assembled result with the matrix transpose.
