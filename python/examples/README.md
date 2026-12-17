# xoscar collective examples

`collective_demo.py` is a small, runnable walkthrough of the public collective
API (`xoscar.collective`):

```bash
# Gloo + TCPStore, 3 ranks on Windows (libuv) / Linux (TCP).
# Starts a local 3-process actor pool; no external services needed.
python python/examples/collective_demo.py
```

What the Gloo demo does, per rank:

1. starts a 3-process `Actor` pool and creates a `RankActor` per process via
   `init_process_group(rank, world_size, "gloo")` (the worker sets
   `COLLECTIVE_RANK_ADDRESS` to its own address first);
2. runs a default-group `allreduce` and `broadcast` (root is a **group-local**
   rank) and checks the results against a NumPy reference;
3. creates the `[0, 2]` subgroup with `new_group([0, 2])` (rank 1 is a
   non-member and receives `None`); members run `allreduce` and a
   non-zero-root (`root=1` = global rank 2) `broadcast` on the subgroup;
4. tears the session down with `destroy_process_group()` when the build exposes
   it (T15). On baseline builds the demo prints that it is unavailable and
   relies on actor/pool teardown instead, so the same script runs on both.

Expected output (tail):

```text
[rank 0] {'default_allreduce': [6, 33], 'default_broadcast': [7, 8, 9], ...}
[rank 1] {'default_allreduce': [6, 33], 'default_broadcast': [7, 8, 9], ...}
[rank 2] {'default_allreduce': [6, 33], 'default_broadcast': [7, 8, 9], ...}
Gloo demo OK: default group, subgroup [0,2], non-zero root broadcast.
destroy_process_group() completed on all ranks.   # fixed builds only
```

## NCCL stream / CUDA event example (single GPU, Linux)

The NCCL demo runs two ranks on one physical GPU using NCCL 2.32+'s
multi-rank-on-one-GPU support. It shows a non-blocking CUDA stream, explicit
`stream=` arguments, ordering of two collectives on the same stream, and a CUDA
`Event` for completion before reading results on the host.

```bash
export NCCL_MULTI_RANK_GPU_ENABLE=1
export CUDA_VISIBLE_DEVICES=0
export LD_LIBRARY_PATH=/mnt/d/venvs/xoscar-wsl/lib/python3.12/site-packages/nvidia/nccl/lib:$LD_LIBRARY_PATH
PYTHONPATH=$PWD/python /mnt/d/venvs/xoscar-wsl/bin/python python/examples/collective_demo.py --backend nccl
```

The script refuses to run without `NCCL_MULTI_RANK_GPU_ENABLE=1` (NCCL otherwise
errors with `NCCL_ERROR_INVALID_USAGE: Multiple Ranks are using the same GPU`),
and prints a clear message when CuPy/NCCL are not installed.

Notes:

* On a real multi-GPU machine give each rank its own device (`device_id` in
  `init_process_group` and `COLLECTIVE_DEVICE_ID_FOR_AN_ACTOR` in the pool
  envs) instead of the single-GPU recipe.
* This is emulated multi-rank on one physical GPU, not a multi-GPU topology;
  results only demonstrate stream/event semantics and correctness.
* Baseline NCCL code may not work with newer CuPy/NCCL (`get_unique_id`
  returns `bytes` in CuPy 14); run the NCCL demo against the integrated
  candidate build (T05/T10/T12).  See `notes/evidence-nccl-lifecycle.md`.

For performance measurement see [`python/benchmarks/README.md`](../benchmarks/README.md).
For the full task report see [`COLLECTIVE_HANDOFF_REPORT.md`](../../COLLECTIVE_HANDOFF_REPORT.md).
