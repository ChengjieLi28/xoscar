# xoscar collective benchmark & profiler (T20)

This directory contains the reproducible measurement harness for the xoscar
collective-communication work (T01–T20 in
[`COLLECTIVE_HANDOFF_REPORT.md`](../../COLLECTIVE_HANDOFF_REPORT.md)):

| file | purpose |
|---|---|
| `benchmark_collective.py` | standalone CLI + importable module: latency/bandwidth/allocation sweep over layers, ops, ranks and sizes; `--mode overlap`; `--compare-to` delta tables |
| `compare_collective.py` | compare two result JSON files into a markdown/JSON delta table |
| `profile_collective.py` | `torch.profiler`/CUPTI + runtime-spy evidence for T06/T09/T12/T14 on NCCL |
| `results/` | raw baseline JSON (and any candidate JSON produced later) |
| `benchmark_copy_to.py` | pre-existing `copy_to` benchmark (unchanged) |

No build artifacts or big binary data are committed; result files are JSON/text
(profiler chrome traces are optional and should be written outside git or kept
small).

## Quick start

Run with the interpreter/build under test on `PYTHONPATH` (the harness records
`xoscar.__file__`, commit and dirty flag in `meta`):

```powershell
# Windows (libuv): baseline main build or a worktree build
$env:PYTHONPATH = 'D:\workspace\xoscar\python'   # or <worktree>\python
D:\venvs\xoscar-dev\Scripts\python.exe python\benchmarks\benchmark_collective.py `
    --ops allreduce,allgather --ranks 2,3 --sizes 16B,4KiB,1MiB `
    --layers pg,native --repeats 10 --warmup 3 `
    --json python\benchmarks\results\smoke.json
```

```bash
# WSL / Linux (TCP): baseline build in D:/workspace/xoscar-wt/base
export TMPDIR=/mnt/d/tmp PYTHONPATH=/mnt/d/workspace/xoscar-wt/base/python
cd /mnt/d/workspace/xoscar-wt/tests-bench
/mnt/d/venvs/xoscar-wsl/bin/python python/benchmarks/benchmark_collective.py \
    --full --label candidate-linux-tcp \
    --json python/benchmarks/results/candidate-linux-tcp.json
```

`--full` selects all 7 ops, ranks `2,3,4,8`, sizes
`16B,4KiB,64KiB,1MiB,16MiB,256MiB`, repeats 20 (auto-capped for large sizes).
The default (no `--full`) is a fast smoke: all ops, ranks `2,4`, sizes
`16B,4KiB,64KiB,1MiB`, repeats 8. `--ranks`, `--sizes`, `--ops`, `--layers`,
`--repeats`, `--warmup` override any of these. Typical 256 MiB runs are split
out on memory-constrained machines, e.g.:

```bash
... --ops allreduce,allgather,alltoall,broadcast,reduce,scatter,reduce_scatter \
    --ranks 2 --sizes 256MiB --layers pg,native,api --repeats 3 --warmup 1 \
    --label baseline-windows-libuv-256MiB \
    --json python/benchmarks/results/baseline-windows-libuv-256MiB.json
```

### Layers

* `api` — public async API (`xoscar.collective.allreduce` …) executed inside a
  real local `RankActor` created by `init_process_group` in an `Actor` pool
  (one pool per rank process; a small driver actor performs the calls and also
  measures `actor_ref` acquisition and `actor.ping()` RPC latency).  Init time
  is split into `setup_ms` (pool + actor creation) and `init_ms`
  (`init_process_group`); `total_init_ms = setup + init`.
* `pg` — direct synchronous `ProcessGroupGloo` / `ProcessGroupNCCL` call
  (`init_ms` = store + full-mesh / NCCL communicator setup).
* `native` — raw `xoscar_pygloo` bindings on a `TCPStore` + `Context` created by
  the benchmark itself (Gloo only; NCCL `native` is skipped because it would
  require re-implementing store/ID exchange).

Every rank runs in its own fresh subprocess; a free TCP port is allocated per
group; rank logs are written to temporary files and printed on failure; groups
have a deadline (`--timeout`, default 240 s / 600 s with `--full`).

### Operations and payload definitions

`--ops` accepts: `allreduce, allgather, reduce_scatter, alltoall, broadcast,
scatter, reduce` (all 7).  `size` in `--sizes` is the **per-rank input payload**
in bytes, with these exact adjustments (all recorded in the JSON as
`requested_size_bytes`, `size_bytes`, `count`, `recv_bytes_per_rank`,
`root_send_bytes`, `aggregate_input_bytes`):

| op | send | recv | `size_bytes` (per-rank input) | notes |
|---|---|---|---|---|
| allreduce / reduce | N | N | N·itemsize | `reduce` root=0; non-root recv stays sentinel |
| broadcast | N (root) | N | N·itemsize | root=0 |
| gather / allgather | N | P·N (root only / all ranks) | N·itemsize | blocks ordered by group rank |
| alltoall | P·c | P·c | P·c·itemsize | `c = max(1, N // P)`, input adjusted to a multiple of P |
| reduce_scatter | P·c | c | P·c·itemsize | equal counts `[c]*P` (Gloo also allows unequal); Linux-only |
| scatter | P·c (root list) | c | c·itemsize | root sends P slices of c elements; recv chunk is the payload key |

`reduce_scatter` is skipped on Windows/macOS (Gloo libuv has no
implementation) and listed in `skipped` with the reason.  `allgatherv` is not
in the T20 benchmark list (covered by the cross-platform tests).

### Metrics

* **Latency**: per-round, per-rank wall time of one call.  The headline
  `p50_ms` / `p95_ms` are percentiles over the **same-round slowest rank**
  (`slowest_rank_per_round_ms`), i.e. an end-to-end collective latency.  Per-rank
  P50/P95/P50 mean and `slowest_rank` are in `summary.per_rank`.
* **Raw samples**: `samples_ms[round][rank]` (and `enqueue_samples_ms` for NCCL)
  are kept for every row.
* **Effective bandwidth**:
  `bandwidth_gbps = P * size_bytes / (p50_ms / 1000) / 1e9` — numerator is the
  **aggregate input bytes across ranks** (`P * per-rank input bytes`), denominator
  is the slowest-rank same-round P50.  `bandwidth_gbps_per_rank = size_bytes /
  p50` is also stored.  This is an *algorithm-level* effective bandwidth, not a
  bus/hardware bandwidth.  `aggregate_input_bytes` is in every row.
* **Correctness**: inputs encode rank and offset: `(rank+1)*1024 + index % 1024`
  as float32 (exact).  After the timed loop, the result is compared against an
  independent NumPy reference (chunked comparison to bound memory): allreduce /
  reduce / broadcast / gather / allgather / alltoall / reduce_scatter / scatter
  payloads, non-root untouched outputs (`reduce`, `gather`), and send buffers
  unchanged for non-inplace ops.  Verification is outside the timed region.
  `correct`, `payload_correct`, `send_unchanged`, `guard_intact`, `valid` and a
  first-mismatch `verification_detail` are recorded.
* **Scatter safety / baseline limitation (T01)**: the pre-fix
  `ProcessGroupGloo.scatter` forwarded `sum(slice sizes)` as the per-slice
  count.  The benchmark passes each root slice and the receive buffer as views
  of `P*N`-element guard-backed allocations, so old code cannot read/write out
  of bounds.  `guard_intact` is false on baseline `pg`/`api` scatter rows (the
  payload's first N elements are still correct), and those rows get
  `valid: false`.  They are reported but **excluded from baseline/candidate
  deltas** by `compare_reports` (`status: baseline-invalid`).  `native` scatter
  passes the per-slice count already on baseline and is valid.  Scatter sizes
  whose guarded allocations would exceed `--scatter-guard-budget-mb`
  (default 768 MiB; e.g. 16 MiB at 8 ranks, 256 MiB at 2 ranks) are skipped
  with a recorded reason; raise the budget to run them.
* **Memory**: one extra call is measured under `tracemalloc` outside the timed
  region (`cpu.alloc_peak_bytes_max`); RSS before/after is recorded per rank
  (`cpu.rss_delta_bytes_max`).  For NCCL, `gpu` holds per-rank CuPy pool
  used/total and `memGetInfo` device used before/after plus max deltas.
* **Actor ping** (`api` layer aux, rank driver → local `RankActor`):
  `actor_ref_acquire_ms` and `actor_ping_ms` (40 iterations of
  `await actor_ref(...)`, `await ref.rank()`) are in `meta.groups[*].aux`.
* **Overlap** (`--mode overlap`): delayed-peer allreduce (rank 1 sleeps
  `--overlap-delay-ms`, default 300 ms) while rank 0 runs a pure-Python compute
  thread (~100 ms, `--overlap-compute-iterations`, default 1e6) concurrently with
  its allreduce.  Reports `comm_only_ms`, `compute_only_ms`, `overlap_wall_ms`,
  `overlap_gain_ms = comm_only + compute_only - wall`, and
  `overlap_efficiency = gain / min(comm_only, compute_only)` (≈0 when the GIL
  is held / calls are serialized; ≈1 when the blocking call releases the GIL
  and the compute thread runs during the wait).  A sync allreduce aligns ranks
  between phases.  Implemented for Gloo `pg`/`native` (the `api` event-loop
  response is covered by T11 async tests).
* **NCCL timing**: CUDA events on the null stream around each call with one
  `Stream.null.synchronize()` after the timed loop → completion latency
  (`samples_ms`); CPU enqueue cost is recorded separately as
  `enqueue_samples_ms` / `summary.enqueue`.  No per-iteration synchronize.
  `torch.profiler`/CUPTI is used separately by `profile_collective.py` to show
  kernel/sync evidence.

### NCCL on a single physical GPU (emulated multi-rank)

NCCL 2.32 supports multiple ranks on one GPU with
`NCCL_MULTI_RANK_GPU_ENABLE=1` (all ranks `Device(0)`); verified in WSL for 2 and
3 ranks.  This is **emulated multi-rank on one GPU**, not a multi-GPU topology;
the JSON records `meta.env.NCCL_MULTI_RANK_GPU_ENABLE` and `meta.notes`.
Defaults for `--backend nccl`: layers `pg,api`, ranks `2,3`, sizes up to 16 MiB;
ranks > `--nccl-max-ranks` (3) and sizes > `--nccl-max-bytes` (16 MiB) are
skipped with reasons to stay within the 16 GB card budget (~8 GB peak for 3
ranks on the probe machine).  Example:

```bash
export NCCL_MULTI_RANK_GPU_ENABLE=1 CUDA_VISIBLE_DEVICES=0 TMPDIR=/mnt/d/tmp
export LD_LIBRARY_PATH=/mnt/d/venvs/xoscar-wsl/lib/python3.12/site-packages/nvidia/nccl/lib:$LD_LIBRARY_PATH
PYTHONPATH=/mnt/d/workspace/xoscar-wt/base/python /mnt/d/venvs/xoscar-wsl/bin/python \
    python/benchmarks/benchmark_collective.py --backend nccl --ops allreduce,allgather,reduce_scatter,alltoall,broadcast,scatter,reduce \
    --ranks 2,3 --sizes 16B,4KiB,64KiB,1MiB,16MiB --layers pg,api --repeats 5 --warmup 2 \
    --label baseline-wsl-nccl --json python/benchmarks/results/baseline-wsl-nccl.json
```

### Baseline vs candidate comparison

```bash
# either produce the delta table while running the candidate...
python python/benchmarks/benchmark_collective.py --full --label candidate-windows-libuv \
    --json python/benchmarks/results/candidate-windows-libuv.json \
    --compare-to python/benchmarks/results/baseline-windows-libuv.json \
    --markdown python/benchmarks/results/delta-windows-libuv.md

# ...or compare two existing result files
python python/benchmarks/compare_collective.py \
    --baseline python/benchmarks/results/baseline-windows-libuv.json \
    --candidate python/benchmarks/results/candidate-windows-libuv.json \
    --markdown delta.md --json delta.json
```

`compare_reports` joins rows on
`(layer, backend, op, ranks, size_bytes, algorithm, dtype)`, computes
`delta = (candidate - baseline) / baseline * 100` for P50, P95 and bandwidth,
and labels rows `improvement` (< −10 % P50), `regression` (> +10 % P50), `same`,
`baseline-invalid`, `candidate-invalid`, `removed-in-candidate`,
`new-in-candidate`.  Rows with `valid: false` on either side never receive a
delta.

**Interleaving**: because baseline and candidate are different builds, run them
from their own worktrees with the same plan in alternating blocks (e.g.
`baseline` → `candidate` → `baseline` → `candidate`, same machine, no other
load) and compare the per-block JSONs with `compare_collective.py`.  The plan
and labels (`--label`) are stored in `meta`, and `--compare-to` can be used on
each candidate block; the report records which blocks were interleaved.  The
harness does not load two xoscar builds into one process (the compiled
extension has module-level global state).

### JSON result schema (`xoscar-collective-benchmark/v1`)

```jsonc
{
  "schema": "xoscar-collective-benchmark/v1",
  "meta": {
    "label": "baseline-windows-libuv", "commit": "08f5771...", "git_dirty": false,
    "branch": "...", "xoscar_file": "...", "xoscar_pygloo_file": "...",
    "python": "...", "platform": "...", "transport": "uv", "backend": "gloo",
    "dtype": "float32", "algorithm": "ring", "cupy_version": null, "nccl_version": null,
    "env": {"NCCL_MULTI_RANK_GPU_ENABLE": null, "CUDA_VISIBLE_DEVICES": null, ...},
    "plan": {...}, "groups": [...], "overlap": [...], "actor_ping_ms": [...]
  },
  "results": [{
    "layer": "pg", "backend": "gloo", "transport": "uv", "op": "allreduce",
    "ranks": 4, "dtype": "float32", "algorithm": "ring",
    "requested_size_bytes": 16777216, "size_bytes": 16777216, "count": 4194304,
    "recv_bytes_per_rank": 16777216, "root_send_bytes": 16777216,
    "aggregate_input_bytes": 67108864, "payload_definition": "...",
    "warmup": 2, "repeats": 6, "init_ms": 1661.0, "setup_ms": null, "total_init_ms": 1661.0,
    "samples_ms": [[...], ...],            // rounds x ranks, raw
    "enqueue_samples_ms": null,             // rounds x ranks for NCCL
    "slowest_rank_per_round_ms": [...],
    "summary": {"p50_ms": ..., "p95_ms": ..., "mean_ms": ..., "min_ms": ..., "max_ms": ...,
                "slowest_rank": 0, "slowest_rank_p50_ms": ..., "per_rank": [...],
                "bandwidth_gbps": ..., "bandwidth_gbps_per_rank": ..., "enqueue": null},
    "correct": true, "guard_intact": null, "valid": true, "verification_detail": null,
    "cpu": {"alloc_peak_bytes_max": ..., "rss_delta_bytes_max": ...},
    "gpu": null, "notes": []
  }],
  "skipped": [{"layer": "...", "op": "...", "requested_bytes": ..., "reason": "..."}],
  "errors": []
}
```

`xoscar-collective-compare/v1` (from `compare_collective.py` / `--compare-to`)
has `baseline`, `candidate`, `rows` (each with `baseline`, `candidate` briefs,
`delta_p50_ms_pct`, `delta_p95_ms_pct`, `delta_bandwidth_pct`, `status`,
`note`) and `status_counts`.

### Profiler evidence (`profile_collective.py`)

`profile_collective.py` profiles NCCL `ProcessGroupNCCL` ops (2 ranks on one GPU,
default ops `broadcast,scatter,alltoall,allreduce`, size 4 MiB) and writes a JSON
with per-rank:

* `profiler.events` — `torch.profiler` CPU/CUDA event names, counts and
  `self_cuda_time_us`; suspicious events are classified into
  `compare_any` (`cupy_not_equal`, `cupy_cub_any_*`, …), `d2h`
  (`Memcpy DtoH`), `sync` (`cudaDeviceSynchronize` / `cudaStreamSynchronize` /
  `cudaEventSynchronize`) and `kernels`; optional chrome trace via
  `--trace-dir`;
* `spies` — `cupy.concatenate` calls, `cupy.cuda.nccl.groupStart/groupEnd`
  calls, `NcclCommunicator.allToAll` capability/calls;
* `allocation_probe` — CuPy pool used/total and device used delta after one
  call following `free_all_blocks()` (T09: baseline non-root scatter allocates a
  `P*N` concatenation buffer); `verification` — correctness of the profiled op.

Run with torch + CuPy importable in the same interpreter (WSL: vllm venv torch
+ `PYTHONPATH` to xoscar-wsl site-packages, see `notes/run_profiler_probe.sh`):

```bash
export NCCL_MULTI_RANK_GPU_ENABLE=1 CUDA_VISIBLE_DEVICES=0 TMPDIR=/mnt/d/tmp
export LD_LIBRARY_PATH=/mnt/d/venvs/xoscar-wsl/lib/python3.12/site-packages/nvidia/nccl/lib:$LD_LIBRARY_PATH
PYTHONPATH=$PWD/python:/mnt/d/venvs/xoscar-wsl/lib/python3.12/site-packages \
  /home/lichengjie/venv-vllm035/bin/python python/benchmarks/profile_collective.py \
  --ops broadcast,scatter,alltoall,allreduce --ranks 2 --size 4MiB \
  --label baseline-wsl-nccl --json python/benchmarks/results/profile-baseline-wsl-nccl.json
```

If `torch` is not importable the script still runs the spies and allocation
probe and records `profiler.available=false` with the reason (no profiler
claims are made without a trace).  Interpretation hints:

* **T06 broadcast**: baseline shows `cupy_not_equal` + `cupy_cub_any_pass*` +
  `Memcpy DtoH` + extra synchronize; candidate should have none of those
  (`t06_no_compare_any`, `t06_no_d2h`).
* **T09 scatter**: `concatenate_calls == 0` on all ranks (baseline > 0,
  including non-root) and non-root `pool_total_delta_bytes` ≈ 0
  (`t09_nonroot_pool_total_delta_bytes`); `gpu.pool_used_delta` / device delta
  corroborate.
* **T12**: `t12_no_extra_sync_or_d2h` — only the harness's single final
  synchronize (≤2 events) and no DtoH copy during collectives.
* **T14 alltoall**: `t14_path` = `native` when `native_alltoall_calls > 0`, or
  `grouped` with balanced `group_start_calls == group_end_calls` (fallback);
  baseline default group uses the cupyx path (uninstrumented) and subgroups use
  grouped send/recv.

## Baseline results & limitations

See [`COLLECTIVE_HANDOFF_REPORT.md`](../../COLLECTIVE_HANDOFF_REPORT.md) for
the tables and discussion, and `results/baseline-windows-libuv*.json`,
`results/baseline-linux-tcp.json` for raw data.  Known limitations:

* one physical GPU (RTX 4070 Ti SUPER, 16 GB): NCCL rows are emulated
  multi-rank on one GPU; true multi-GPU rows are pending real hardware;
* 256 MiB rows were measured for 2 ranks only on the 32 GB Windows host (memory
  budget); 16 MiB rows cover ranks 2/3/4/8; 256 MiB scatter is skipped because
  baseline-safe guard buffers would need 1.5 GiB (see budget above);
* Gloo `reduce_scatter` is Linux-only; Windows rows skip it with a reason;
* baseline scatter through `pg`/`api` is `valid: false` (T01) and excluded from
  deltas; use `native` scatter or the candidate build for scatter performance;
* `api` layer per-call latency includes the local `RankActor` RPC; `pg`/`native`
  measure the communication path only.  Compare like-for-like layers.
