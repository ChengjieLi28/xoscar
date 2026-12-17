#!/usr/bin/env python3
# Copyright 2026 XProbe Inc.
# Licensed under the Apache License, Version 2.0.
"""Reproducible benchmark for xoscar collective communications (T20).

Standalone CLI (importable as a module too).  It measures the same operations
through three layers:

``api``     public async API (``xoscar.collective.allreduce`` ...) executed by a
            real local ``RankActor`` inside an ``Actor`` pool (one pool per
            rank process, public entry point called from the actor process);
``pg``      direct synchronous ``ProcessGroupGloo`` / ``ProcessGroupNCCL``;
``native``  raw ``xoscar_pygloo`` bindings (Gloo only; NCCL has no public raw
            binding that does not require re-implementing the store/ID exchange).

Quick start (from the repository root, with ``PYTHONPATH`` pointing at the
build under test)::

    python python/benchmarks/benchmark_collective.py --ops allreduce,allgather \\
        --ranks 2,3 --sizes 16B,4KiB,1MiB --layers pg,native --repeats 10 \\
        --warmup 3 --json python/benchmarks/results/smoke.json

    # full sweep (all 7 ops, ranks 2/3/4/8, sizes up to 256MiB, 3 layers)
    python python/benchmarks/benchmark_collective.py --full --output-dir results/

    # overlap / communication-computation overlap mode (Gloo pg/native)
    python python/benchmarks/benchmark_collective.py --mode overlap --ops allreduce \\
        --ranks 2 --sizes 64KiB --layers pg,native --json overlap.json

    # compare a candidate run against a baseline JSON (delta table)
    python python/benchmarks/compare_collective.py --baseline baseline.json \\
        --candidate candidate.json --markdown delta.md --json delta.json

Design notes
------------
* Every rank is a fresh subprocess.  ``--ranks`` is the world size.
* A *size* in ``--sizes`` is the **per-rank input payload** in bytes for
  allreduce/reduce/broadcast/gather/allgather/alltoall and the **per-rank
  receive chunk** for scatter (the root's total input is ``P * size``).  For
  reduce_scatter/alltoall the input length is adjusted to a multiple of the
  group size; the actual bytes are always recorded as ``size_bytes``.
* ``bandwidth_gbps = P * size_bytes / (slowest-rank same-round P50 ms / 1000)
  / 1e9``: the numerator is the aggregate input bytes across ranks (per-rank
  input bytes times P), the denominator is the worst rank's same-round median.
  ``bandwidth_gbps_per_rank = size_bytes / p50`` is reported too.  It is an
  *algorithm-level* effective bandwidth, not a bus bandwidth.
* Latency P50/P95 are computed over the per-round **slowest rank** (same-round
  max), giving an end-to-end collective latency.  Per-rank P50/P95 and raw
  ``samples_ms[round][rank]`` arrays are kept in the JSON.
* Correctness is verified outside the timed region against an independent
  NumPy reference using position/rank-encoded float inputs (values are exact in
  float32: ``(rank+1)*1024 + index % 1024``).  For scatter, buffers are
  guard-backed views (payload = first N elements of a P*N allocation) so the
  pre-fix ProcessGroupGloo.scatter (T01) cannot touch out-of-bounds memory;
  ``guard_intact`` records whether the guards survived.  Rows with
  ``valid == false`` (baseline scatter through pg/api) are reported but excluded
  from baseline/candidate deltas: they must not be used as a performance
  baseline.
* NCCL: on a single-GPU machine use the multi-rank-on-one-GPU recipe
  (``NCCL_MULTI_RANK_GPU_ENABLE=1``).  Results are labelled with that env in
  ``meta.env``; they are emulated multi-rank on one physical GPU.  Latency for
  NCCL is measured with CUDA events on the null stream after one synchronize at
  the end of the timed loop (completion latency); CPU enqueue cost is recorded
  separately as ``enqueue_samples_ms``.  No per-iteration synchronize.
* CPU allocations: one extra call is measured with ``tracemalloc`` outside the
  timed region (``cpu.alloc_peak_bytes``); RSS before/after is recorded.
  GPU memory: CuPy pool used/total and ``memGetInfo`` device bytes.
* Actor ping latency and ``actor_ref`` acquisition cost are measured in the
  ``api`` layer by the rank driver process against the local ``RankActor``.
* ``--mode overlap`` measures comm-only, compute-only and overlapped wall time
  for a delayed-peer allreduce; it is available for Gloo ``pg``/``native``.
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import copy
import datetime
import gc
import json
import os
import platform
import shutil
import socket
import statistics
import subprocess
import sys
import tempfile
import time
import traceback
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

SCHEMA = "xoscar-collective-benchmark/v1"
COMPARE_SCHEMA = "xoscar-collective-compare/v1"
OPS = (
    "allreduce",
    "allgather",
    "reduce_scatter",
    "alltoall",
    "broadcast",
    "scatter",
    "reduce",
)
LAYERS = ("api", "pg", "native")
SIZE_TOKENS = {
    "16B": 16,
    "4KiB": 4 * 1024,
    "64KiB": 64 * 1024,
    "1MiB": 1024 * 1024,
    "16MiB": 16 * 1024 * 1024,
    "256MiB": 256 * 1024 * 1024,
}
FULL_SIZES = ",".join(SIZE_TOKENS)
FAST_SIZES = "16B,4KiB,64KiB,1MiB"
FULL_RANKS = "2,3,4,8"
FAST_RANKS = "2,4"
DEFAULT_OPS = ",".join(OPS)
DEFAULT_LAYERS = "api,pg,native"
GUARD_SEND = -777.0
GUARD_RECV = -12345.0
RECV_SENTINEL = -12345.0
_CHUNK = 1 << 22  # comparison chunk (elements) to bound verification memory


# ---------------------------------------------------------------------------
# Small CLI / environment helpers
# ---------------------------------------------------------------------------


def parse_size(token: str) -> int:
    token = token.strip()
    if token.isdigit():
        return int(token)
    suffixes = {
        "kib": 1024,
        "kb": 1000,
        "mib": 1024**2,
        "mb": 1000**2,
        "gib": 1024**3,
        "gb": 1000**3,
        "b": 1,
    }
    low = token.lower()
    for suffix in sorted(suffixes, key=len, reverse=True):
        if low.endswith(suffix):
            value = float(token[: -len(suffix)])
            return int(value * suffixes[suffix])
    raise ValueError(f"cannot parse size {token!r}; use e.g. 16B,4KiB,1MiB")


def parse_csv(value: Optional[str], cast=str, default: Optional[str] = None) -> List[Any]:
    if value is None:
        value = default
    if value is None:
        return []
    return [cast(item.strip()) for item in value.split(",") if item.strip()]


def find_free_port(host: str = "127.0.0.1") -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind((host, 0))
        return int(sock.getsockname()[1])


def _git(repo: Optional[str], *args: str) -> Optional[str]:
    if not repo:
        return None
    try:
        proc = subprocess.run(
            ["git", "-C", repo, *args],
            capture_output=True,
            text=True,
            timeout=15,
        )
        if proc.returncode == 0:
            return proc.stdout.strip()
    except Exception:
        pass
    return None


def _package_info() -> Dict[str, Any]:
    """Import xoscar (under test) and return path/version/git info."""
    info: Dict[str, Any] = {}
    try:
        import xoscar

        info["xoscar_file"] = str(Path(xoscar.__file__).resolve())
        info["xoscar_version"] = getattr(xoscar, "__version__", None)
        repo_root = str(Path(xoscar.__file__).resolve().parents[2])
        info["repo_root"] = repo_root
        info["commit"] = _git(repo_root, "rev-parse", "HEAD")
        info["branch"] = _git(repo_root, "rev-parse", "--abbrev-ref", "HEAD")
        porcelain = _git(repo_root, "status", "--porcelain")
        info["git_dirty"] = bool(porcelain) if porcelain is not None else None
        info["git_status_lines"] = len(porcelain.splitlines()) if porcelain else 0
    except Exception as exc:  # pragma: no cover - environment dependent
        info["import_error"] = repr(exc)
    try:
        from xoscar.collective import xoscar_pygloo as xp

        info["xoscar_pygloo_file"] = str(Path(xp.__file__).resolve())
        info["gloo_transport"] = (
            "tcp" if sys.platform.startswith("linux") else "uv"
        )
    except Exception as exc:  # pragma: no cover
        info["xoscar_pygloo_error"] = repr(exc)
    try:
        import cupy

        info["cupy_version"] = getattr(cupy, "__version__", None)
        try:
            info["gpu_count"] = int(cupy.cuda.runtime.getDeviceCount())
        except Exception:
            info["gpu_count"] = 0
        try:
            from cupy.cuda import nccl as _nccl

            info["nccl_version"] = int(_nccl.get_version())
        except Exception:
            info["nccl_version"] = None
        try:
            info["cuda_runtime_version"] = int(cupy.cuda.runtime.runtimeGetVersion())
        except Exception:
            pass
    except Exception:
        info["cupy_version"] = None
        info["gpu_count"] = 0
        info["nccl_version"] = None
    return info


def _environment_meta(label: Optional[str], plan: Dict[str, Any]) -> Dict[str, Any]:
    pkg = _package_info()
    return {
        "schema": SCHEMA,
        "label": label or "run",
        "created_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "argv": sys.argv,
        "python": sys.version,
        "python_executable": sys.executable,
        "platform": platform.platform(),
        "system": platform.system(),
        "release": platform.release(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "cpu_count": os.cpu_count(),
        "hostname": socket.gethostname(),
        "pid": os.getpid(),
        "dtype": plan.get("dtype"),
        "backend": plan.get("backend"),
        "transport": "tcp" if sys.platform.startswith("linux") else "uv",
        "algorithm": plan.get("algorithm"),
        "env": {
            key: os.environ.get(key)
            for key in (
                "NCCL_MULTI_RANK_GPU_ENABLE",
                "CUDA_VISIBLE_DEVICES",
                "NCCL_DEBUG",
                "OMP_NUM_THREADS",
                "COLLECTIVE_MASTER_IP",
                "COLLECTIVE_MASTER_PORT",
                "COLLECTIVE_RANK_ADDRESS",
            )
        },
        **pkg,
        "plan": plan,
        "notes": [],
    }


def _rss_bytes() -> Optional[int]:
    try:
        import psutil  # type: ignore

        return int(psutil.Process().memory_info().rss)
    except Exception:
        pass
    if sys.platform.startswith("linux"):
        try:
            with open("/proc/self/statm", "r") as handle:
                pages = int(handle.read().split()[1])
            return int(pages * os.sysconf("SC_PAGE_SIZE"))
        except Exception:
            return None
    if sys.platform.startswith("win"):
        try:
            import ctypes
            from ctypes import wintypes

            class _PMC(ctypes.Structure):
                _fields_ = [
                    ("cb", wintypes.DWORD),
                    ("PageFaultCount", wintypes.DWORD),
                    ("PeakWorkingSetSize", ctypes.c_size_t),
                    ("WorkingSetSize", ctypes.c_size_t),
                    ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                    ("PagefileUsage", ctypes.c_size_t),
                    ("PeakPagefileUsage", ctypes.c_size_t),
                ]

            counters = _PMC()
            counters.cb = ctypes.sizeof(_PMC)
            psapi = ctypes.windll.psapi
            kernel32 = ctypes.windll.kernel32
            if psapi.GetProcessMemoryInfo(
                kernel32.GetCurrentProcess(), ctypes.byref(counters), counters.cb
            ):
                return int(counters.WorkingSetSize)
        except Exception:
            return None
    return None


def _gpu_mem() -> Optional[Dict[str, int]]:
    try:
        import cupy as cp
    except Exception:
        return None
    try:
        pool = cp.get_default_memory_pool()
        free, total = cp.cuda.runtime.memGetInfo()
        return {
            "pool_used_bytes": int(pool.used_bytes()),
            "pool_total_bytes": int(pool.total_bytes()),
            "device_used_bytes": int(total - free),
            "device_free_bytes": int(free),
            "device_total_bytes": int(total),
        }
    except Exception:
        return None


# ---------------------------------------------------------------------------
# Buffer construction and independent verification
# ---------------------------------------------------------------------------


@dataclass
class Case:
    op: str
    rank: int
    world: int
    dtype_name: str
    backend: str
    requested_bytes: int
    count: int
    size_bytes: int
    recv_bytes: int
    root_send_bytes: int
    aggregate_input_bytes: int
    send: Any
    recv: Any
    send_list: Any = None
    recv_backing: Any = None
    send_backings: Any = None
    counts: Optional[List[int]] = None
    chunk: int = 0
    total: int = 0
    payload_definition: str = ""


def _dtype_of(dtype_name: str):
    return {"float32": np.float32, "float64": np.float64, "int32": np.int32, "int64": np.int64}[
        dtype_name
    ]


def _sentinel(dtype_name: str, value: float):
    dtype = np.dtype(dtype_name)
    return dtype.type(value)


def _as_device(array: np.ndarray, backend: str):
    if backend == "nccl":
        import cupy as cp

        return cp.asarray(array)
    return array


def _to_numpy(array: Any) -> np.ndarray:
    if hasattr(array, "get") and type(array).__module__.startswith("cupy"):
        return array.get()
    return np.asarray(array)


def _alloc_scatter_guard_bytes(world: int, chunk_bytes: int) -> int:
    # Root: P backings of P*chunk + recv backing P*chunk; non-root: P placeholders + P*chunk.
    return (world * world + world) * chunk_bytes


def build_case(
    op: str,
    requested_bytes: int,
    rank: int,
    world: int,
    dtype_name: str,
    backend: str,
) -> Case:
    """Allocate rank-local buffers for one (op, size) case.

    Inputs encode rank and position: base value = ``(rank+1)*1024 + index % 1024``
    (float inputs are exact for all sizes used here).
    """
    dtype = _dtype_of(dtype_name)
    itemsize = np.dtype(dtype_name).itemsize
    count = max(1, int(requested_bytes // itemsize))
    P = world

    def base_values(n: int, offset: int = 0) -> np.ndarray:
        idx = np.arange(offset, offset + n, dtype=np.int64)
        return ((rank + 1) * 1024 + (idx % 1024)).astype(dtype)

    def zeros(n: int) -> np.ndarray:
        return np.zeros(n, dtype=dtype)

    sentinel = _sentinel(dtype_name, RECV_SENTINEL)

    if op in ("allreduce", "reduce"):
        n = count
        send_np = base_values(n)
        recv_np = np.full(n, sentinel, dtype=dtype)
        case = Case(op, rank, P, dtype_name, backend, requested_bytes, n, n * itemsize, n * itemsize, n * itemsize, P * n * itemsize, _as_device(send_np, backend), _as_device(recv_np, backend))
        case.payload_definition = "per-rank send bytes"
        return case

    if op == "broadcast":
        n = count
        send_np = base_values(n) if rank == 0 else zeros(n)
        recv_np = np.full(n, sentinel, dtype=dtype)
        case = Case(op, rank, P, dtype_name, backend, requested_bytes, n, n * itemsize, n * itemsize, n * itemsize, P * n * itemsize, _as_device(send_np, backend), _as_device(recv_np, backend))
        case.payload_definition = "per-rank buffer bytes"
        return case

    if op in ("gather", "allgather"):
        n = count
        send_np = base_values(n)
        recv_np = np.full(P * n, sentinel, dtype=dtype)
        case = Case(op, rank, P, dtype_name, backend, requested_bytes, n, n * itemsize, P * n * itemsize, n * itemsize, P * n * itemsize, _as_device(send_np, backend), _as_device(recv_np, backend))
        case.payload_definition = "per-rank send bytes (receive buffer is P*size)"
        return case

    if op in ("alltoall", "reduce_scatter"):
        chunk = max(1, count // P)
        total = chunk * P
        send_np = base_values(total)
        # alltoall: every rank receives one chunk from every peer -> P*chunk.
        # reduce_scatter: every rank receives only its own reduced chunk.
        recv_elems = total if op == "alltoall" else chunk
        recv_np = np.full(recv_elems, sentinel, dtype=dtype)
        case = Case(
            op, rank, P, dtype_name, backend, requested_bytes, total, total * itemsize,
            recv_elems * itemsize, total * itemsize, P * total * itemsize,
            _as_device(send_np, backend), _as_device(recv_np, backend),
            counts=[chunk] * P if op == "reduce_scatter" else None,
            chunk=chunk, total=total,
        )
        case.payload_definition = "per-rank send bytes (adjusted to a multiple of P for partition ops)"
        return case

    if op == "scatter":
        chunk = count
        guard_send = _sentinel(dtype_name, GUARD_SEND)
        guard_recv = _sentinel(dtype_name, GUARD_RECV)
        recv_backing_np = np.full(P * chunk, guard_recv, dtype=dtype)
        recv_backing = _as_device(recv_backing_np, backend)
        recv = recv_backing[:chunk]
        if rank == 0:
            backings_np = []
            for peer in range(P):
                backing = np.full(P * chunk, guard_send, dtype=dtype)
                backing[:chunk] = (
                    (peer + 1) * 1024 + np.arange(chunk, dtype=np.int64) % 1024
                ).astype(dtype)
                backings_np.append(backing)
            send_backings = _as_device(np.stack(backings_np), backend)
            send_list = [send_backings[i, :chunk] for i in range(P)]
        else:
            send_backings = None
            # Legacy placeholder list; non-root send data is ignored by both the
            # fixed implementation and (at the native layer) Gloo itself.
            placeholder = _as_device(np.zeros((P, chunk), dtype=dtype), backend)
            send_list = [placeholder[i] for i in range(P)]
        case = Case(
            "scatter", rank, P, dtype_name, backend, requested_bytes, chunk,
            chunk * itemsize, chunk * itemsize, P * chunk * itemsize,
            P * chunk * itemsize, None, recv, send_list=send_list,
            recv_backing=recv_backing, send_backings=send_backings, chunk=chunk,
        )
        case.payload_definition = "per-rank receive slice bytes (root input is P*size)"
        return case

    raise ValueError(f"unsupported op {op!r}")


def _cast_values(values: np.ndarray, dtype_name: str) -> np.ndarray:
    return values.astype(_dtype_of(dtype_name), copy=False)


def _compare_sequence(actual: np.ndarray, length: int, expected_fn: Callable[[int, int], np.ndarray]) -> Tuple[bool, Optional[Dict[str, Any]]]:
    for start in range(0, length, _CHUNK):
        end = min(length, start + _CHUNK)
        expected = expected_fn(start, end)
        segment = actual[start:end]
        if segment.shape != expected.shape or not np.array_equal(segment, expected):
            try:
                mismatch = np.flatnonzero(segment.reshape(-1) != expected.reshape(-1))
                idx = int(mismatch[0]) if len(mismatch) else 0
                return False, {
                    "offset": start + idx,
                    "actual": float(segment.reshape(-1)[idx]),
                    "expected": float(expected.reshape(-1)[idx]),
                }
            except Exception as exc:  # pragma: no cover - diagnostic only
                return False, {"offset": start, "error": repr(exc)}
    return True, {}


def _constant_fn(dtype_name: str, value: float):
    def fn(start: int, end: int) -> np.ndarray:
        return np.full(end - start, _sentinel(dtype_name, value), dtype=_dtype_of(dtype_name))

    return fn


def verify_case(case: Case) -> Dict[str, Any]:
    """Verify payload/send/guards against an independent NumPy reference."""
    op, P, r = case.op, case.world, case.rank
    dtype_name = case.dtype_name

    def cast(values: np.ndarray) -> np.ndarray:
        return _cast_values(values, dtype_name)

    # --- payload verification (phase names are human-readable) ---
    payload_ok = True
    detail: Dict[str, Any] = {}
    recv_np = _to_numpy(case.recv)

    if op in ("allreduce", "reduce"):
        if op == "reduce" and r != 0:
            payload_ok, detail = _compare_sequence(
                recv_np, case.count, _constant_fn(dtype_name, RECV_SENTINEL)
            )
        else:
            payload_ok, detail = _compare_sequence(
                recv_np,
                case.count,
                lambda s, e: cast(
                    (P * (P + 1) // 2) * 1024
                    + P * (np.arange(s, e, dtype=np.int64) % 1024)
                ),
            )
    elif op == "broadcast":
        payload_ok, detail = _compare_sequence(
            recv_np,
            case.count,
            lambda s, e: cast(1024 + (np.arange(s, e, dtype=np.int64) % 1024)),
        )
    elif op in ("gather", "allgather"):
        if op == "gather" and r != 0:
            payload_ok, detail = _compare_sequence(
                recv_np, P * case.count, _constant_fn(dtype_name, RECV_SENTINEL)
            )
        else:
            for block in range(P):
                segment = recv_np[block * case.count : (block + 1) * case.count]
                ok, err = _compare_sequence(
                    segment,
                    case.count,
                    lambda s, e, b=block: cast(
                        (b + 1) * 1024 + (np.arange(s, e, dtype=np.int64) % 1024)
                    ),
                )
                if not ok:
                    payload_ok = False
                    detail = {"block": block, **(err or {})}
                    break
    elif op == "scatter":
        payload_ok, detail = _compare_sequence(
            recv_np,
            case.chunk,
            lambda s, e: cast(
                (r + 1) * 1024 + (np.arange(s, e, dtype=np.int64) % 1024)
            ),
        )
    elif op == "alltoall":
        for block in range(P):
            segment = recv_np[block * case.chunk : (block + 1) * case.chunk]
            ok, err = _compare_sequence(
                segment,
                case.chunk,
                lambda s, e, b=block: cast(
                    (b + 1) * 1024
                    + ((r * case.chunk + np.arange(s, e, dtype=np.int64)) % 1024)
                ),
            )
            if not ok:
                payload_ok = False
                detail = {"block": block, **(err or {})}
                break
    elif op == "reduce_scatter":
        payload_ok, detail = _compare_sequence(
            recv_np,
            case.chunk,
            lambda s, e: cast(
                (P * (P + 1) // 2) * 1024
                + P * ((r * case.chunk + np.arange(s, e, dtype=np.int64)) % 1024)
            ),
        )
    else:  # pragma: no cover
        raise ValueError(op)

    # --- send buffer must be unchanged (non-inplace paths) ---
    send_unchanged: Optional[bool] = None
    if op in ("allreduce", "reduce", "gather", "allgather", "alltoall", "reduce_scatter"):
        send_np = _to_numpy(case.send)
        ok, err = _compare_sequence(
            send_np,
            case.total if op in ("alltoall", "reduce_scatter") else case.count,
            lambda s, e: cast(
                (r + 1) * 1024 + (np.arange(s, e, dtype=np.int64) % 1024)
            ),
        )
        send_unchanged = ok
        if not ok:
            detail = {"send_mismatch": err}
    elif op == "scatter":
        send_unchanged = None

    # --- guard regions (scatter only; baseline-safe T01 detection) ---
    guard_intact: Optional[bool] = None
    guard_detail: Dict[str, Any] = {}
    if op == "scatter":
        guard_intact = True
        recv_backing_np = _to_numpy(case.recv_backing)
        guard_recv = _sentinel(dtype_name, GUARD_RECV)
        guard_tail = recv_backing_np[case.chunk :]
        if not np.all(guard_tail == guard_recv):
            guard_intact = False
            bad = np.flatnonzero(guard_tail != guard_recv)
            guard_detail["recv_guard_first_bad"] = int(bad[0]) if len(bad) else 0
        if r == 0 and case.send_backings is not None:
            send_backings_np = _to_numpy(case.send_backings)
            guard_send = _sentinel(dtype_name, GUARD_SEND)
            for i in range(P):
                tail = send_backings_np[i, case.chunk :]
                if not np.all(tail == guard_send):
                    guard_intact = False
                    guard_detail[f"send_guard_bad_slice_{i}"] = True
                    break
    if guard_detail:
        detail = {**detail, **guard_detail}

    correct = bool(payload_ok and send_unchanged is not False)
    valid = bool(correct and guard_intact is not False)
    return {
        "correct": correct,
        "payload_correct": bool(payload_ok),
        "send_unchanged": send_unchanged,
        "guard_intact": guard_intact,
        "valid": valid,
        "detail": detail or None,
    }


# ---------------------------------------------------------------------------
# Layer call adapters (synchronous Gloo / native; async public API)
# ---------------------------------------------------------------------------


def _gloo_dtype(xp: Any, dtype_name: str):
    return {
        "float32": xp.GlooDataType_t.glooFloat32,
        "float64": xp.GlooDataType_t.glooFloat64,
        "int32": xp.GlooDataType_t.glooInt32,
        "int64": xp.GlooDataType_t.glooInt64,
    }[dtype_name]


def _gloo_algorithm(xp: Any, algorithm: str):
    name = {"ring": "RING", "bcube": "BCUBE"}[algorithm]
    return getattr(xp.AllreduceAlgorithm, name)


def _algo_enum(algorithm: str):
    from xoscar.collective.common import AllReduceAlgorithm

    return {"ring": AllReduceAlgorithm.RING, "bcube": AllReduceAlgorithm.BCUBE}[algorithm]


def make_pg_callable(pg: Any, algorithm: str, backend: str = "gloo"):
    from xoscar.collective.common import AllReduceAlgorithm, CollectiveReduceOp

    algo_map = {
        "ring": AllReduceAlgorithm.RING,
        "bcube": AllReduceAlgorithm.BCUBE,
    }

    if backend == "nccl":
        # Baseline ProcessGroupNCCL methods do not take tag/algorithm; the
        # fixed backend keeps the same positional/keyword compatibility.  NCCL
        # picks its own algorithm for RING/UNSPECIFIED.
        def nccl_call(op: str, case: Case) -> None:
            if op == "allreduce":
                pg.allreduce(case.send, case.recv, op=CollectiveReduceOp.SUM, stream=None)
            elif op == "reduce":
                pg.reduce(case.send, case.recv, op=CollectiveReduceOp.SUM, root=0, stream=None)
            elif op == "gather":
                pg.gather(case.send, case.recv, root=0, stream=None)
            elif op == "allgather":
                pg.allgather(case.send, case.recv, stream=None)
            elif op == "scatter":
                pg.scatter(case.send_list, case.recv, root=0, stream=None)
            elif op == "reduce_scatter":
                pg.reduce_scatter(
                    case.send, case.recv, list(case.counts),
                    op=CollectiveReduceOp.SUM, stream=None,
                )
            elif op == "alltoall":
                pg.alltoall(case.send, case.recv, stream=None)
            elif op == "broadcast":
                pg.broadcast(case.send, case.recv, root=0, stream=None)
            else:  # pragma: no cover
                raise ValueError(op)

        return nccl_call

    def call(op: str, case: Case) -> None:
        if op == "allreduce":
            pg.allreduce(
                case.send, case.recv, op=CollectiveReduceOp.SUM,
                algorithm=algo_map[algorithm], tag=0,
            )
        elif op == "reduce":
            pg.reduce(case.send, case.recv, op=CollectiveReduceOp.SUM, root=0, tag=0)
        elif op == "gather":
            pg.gather(case.send, case.recv, root=0, tag=0)
        elif op == "allgather":
            pg.allgather(case.send, case.recv, tag=0)
        elif op == "scatter":
            pg.scatter(case.send_list, case.recv, root=0, tag=0)
        elif op == "reduce_scatter":
            pg.reduce_scatter(
                case.send, case.recv, list(case.counts), op=CollectiveReduceOp.SUM
            )
        elif op == "alltoall":
            pg.alltoall(case.send, case.recv, tag=0)
        elif op == "broadcast":
            pg.broadcast(case.send, case.recv, root=0, tag=0)
        else:  # pragma: no cover
            raise ValueError(op)

    return call


def make_native_callable(xp: Any, context: Any, algorithm: str):
    dt = None

    def call(op: str, case: Case) -> None:
        nonlocal dt
        if dt is None:
            dt = _gloo_dtype(xp, case.dtype_name)
        send = case.send
        recv = case.recv
        sp = send.ctypes.data if send is not None else 0
        rp = recv.ctypes.data
        if op == "allreduce":
            xp.allreduce(
                context, sp, rp, case.count, dt, xp.ReduceOp.SUM,
                _gloo_algorithm(xp, algorithm), 0,
            )
        elif op == "reduce":
            xp.reduce(context, sp, rp, case.count, dt, xp.ReduceOp.SUM, 0, 0)
        elif op == "gather":
            xp.gather(context, sp, rp, case.count, dt, 0, 0)
        elif op == "allgather":
            xp.allgather(context, sp, rp, case.count, dt, 0)
        elif op == "scatter":
            if case.rank == 0:
                ptrs = [buf.ctypes.data for buf in case.send_list]
            else:
                ptrs = []
            xp.scatter(context, ptrs, rp, case.chunk, dt, 0, 0)
        elif op == "reduce_scatter":
            xp.reduce_scatter(
                context, sp, rp, case.total, list(case.counts), dt, xp.ReduceOp.SUM
            )
        elif op == "alltoall":
            xp.all_to_all(context, sp, rp, case.total, dt, 0)
        elif op == "broadcast":
            xp.broadcast(context, sp, rp, case.count, dt, 0, 0)
        else:  # pragma: no cover
            raise ValueError(op)

    return call


def make_api_callable(core: Any, algorithm: str):
    from xoscar.collective.common import AllReduceAlgorithm, CollectiveReduceOp

    supports_algorithm = False
    try:
        import inspect

        supports_algorithm = "algorithm" in inspect.signature(core.allreduce).parameters
    except Exception:
        supports_algorithm = False
    supports_destroy = hasattr(core, "destroy_process_group")

    async def call(op: str, case: Case) -> None:
        if op == "allreduce":
            kwargs: Dict[str, Any] = {
                "op": CollectiveReduceOp.SUM,
                "group_name": "default",
            }
            if algorithm == "bcube":
                if not supports_algorithm:
                    raise _SkipCase(
                        "public API in this build has no algorithm keyword (T07 not merged); "
                        "bcube not benchmarked through the api layer"
                    )
                kwargs["algorithm"] = AllReduceAlgorithm.BCUBE
            await core.allreduce(case.send, case.recv, **kwargs)
        elif op == "reduce":
            await core.reduce(
                case.send, case.recv, op=CollectiveReduceOp.SUM, root=0,
                group_name="default",
            )
        elif op == "gather":
            await core.gather(case.send, case.recv, root=0, group_name="default")
        elif op == "allgather":
            await core.allgather(case.send, case.recv, group_name="default")
        elif op == "scatter":
            await core.scatter(case.send_list, case.recv, root=0, group_name="default")
        elif op == "reduce_scatter":
            await core.reduce_scatter(
                case.send, case.recv, list(case.counts), op=CollectiveReduceOp.SUM,
                group_name="default",
            )
        elif op == "alltoall":
            await core.alltoall(case.send, case.recv, group_name="default")
        elif op == "broadcast":
            await core.broadcast(case.send, case.recv, root=0, group_name="default")
        else:  # pragma: no cover
            raise ValueError(op)

    return call, supports_destroy


class _SkipCase(Exception):
    """Raised by a layer when a specific (op, size) combination is unsupported."""


# ---------------------------------------------------------------------------
# Benchmark core loop (runs inside each rank process)
# ---------------------------------------------------------------------------


def repeats_for_size(size_bytes: int, base_repeats: int, warmup: int) -> Tuple[int, int]:
    if size_bytes >= 64 * 1024 * 1024:
        return min(base_repeats, 3), min(warmup, 1)
    if size_bytes >= 16 * 1024 * 1024:
        return min(base_repeats, 6), min(warmup, 2)
    return base_repeats, warmup


def _plans_for_rank(plan: Dict[str, Any], rank: int) -> List[Dict[str, Any]]:
    """Return ordered list of work items: (op, size, skip_reason|None)."""
    items: List[Dict[str, Any]] = []
    backend = plan["backend"]
    layer = plan["layer"]
    world = plan["ranks"]
    for op in plan["ops"]:
        for requested in plan["sizes"]:
            reason = None
            if op == "reduce_scatter" and not sys.platform.startswith("linux"):
                reason = "gloo reduce_scatter is Linux-only (Gloo libuv has no implementation)"
            if backend == "nccl" and layer == "native":
                reason = "native NCCL layer is not benchmarked (requires re-implementing store/ID exchange); use pg/api"
            if backend == "nccl" and requested > plan["nccl_max_bytes"]:
                reason = (
                    f"NCCL single-GPU memory budget: requested {requested} B > "
                    f"nccl_max_bytes={plan['nccl_max_bytes']} (emulated multi-rank on 1 GPU)"
                )
            if op == "scatter" and requested > 0:
                guard_bytes = _alloc_scatter_guard_bytes(world, requested)
                budget = int(plan["scatter_guard_budget_mb"] * 1024 * 1024)
                if guard_bytes > budget:
                    reason = (
                        "baseline-safe guarded scatter buffers need "
                        f"{guard_bytes} B > scatter_guard_budget={budget} B "
                        "(T01 guard-backed slices; raise --scatter-guard-budget-mb to run)"
                    )
            if op == "scatter" and reason is not None:
                pass
            items.append({"op": op, "requested_bytes": requested, "skip": reason})
    return items


def _run_case_sync(
    plan: Dict[str, Any],
    call: Callable[[str, Case], None],
    op: str,
    requested_bytes: int,
    rank: int,
    world: int,
    backend: str,
    dtype_name: str,
) -> Dict[str, Any]:
    case = build_case(op, requested_bytes, rank, world, dtype_name, backend)
    base_repeats = int(plan["repeats"])
    repeats, warmup = repeats_for_size(case.size_bytes, base_repeats, int(plan["warmup"]))
    use_events = backend == "nccl"
    cp = None
    if use_events:
        import cupy as cp  # type: ignore

    # Warmup (not timed)
    for _ in range(warmup):
        call(op, case)
    if use_events:
        cp.cuda.Stream.null.synchronize()

    samples: List[float] = []
    enqueue: List[float] = []
    events = []
    rss_before = _rss_bytes()
    gpu_before = _gpu_mem() if backend == "nccl" else None
    for _ in range(repeats):
        if use_events:
            start_ev = cp.cuda.Event()
            end_ev = cp.cuda.Event()
            start_ev.record()
            t0 = time.perf_counter_ns()
            call(op, case)
            t1 = time.perf_counter_ns()
            end_ev.record()
            enqueue.append((t1 - t0) / 1e6)
            events.append((start_ev, end_ev))
        else:
            t0 = time.perf_counter_ns()
            call(op, case)
            t1 = time.perf_counter_ns()
            samples.append((t1 - t0) / 1e6)
    if use_events:
        cp.cuda.Stream.null.synchronize()
        samples = [float(start.elapsed_time(end)) for start, end in events]
    rss_after = _rss_bytes()
    gpu_after = _gpu_mem() if backend == "nccl" else None

    verification = verify_case(case)

    # CPU allocation probe: one additional call under tracemalloc, outside the
    # timed region.  (All ranks still issue the matching collective.)
    alloc_peak = None
    try:
        import tracemalloc

        tracemalloc.start()
        call(op, case)
        _, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        alloc_peak = int(peak)
    except _SkipCase:
        if tracemalloc.is_tracing():
            tracemalloc.stop()
        raise
    except Exception:
        with contextlib.suppress(Exception):
            if tracemalloc.is_tracing():
                tracemalloc.stop()
    if use_events:
        cp.cuda.Stream.null.synchronize()

    result = {
        "op": op,
        "requested_bytes": int(requested_bytes),
        "size_bytes": int(case.size_bytes),
        "count": int(case.count if op not in ("alltoall", "reduce_scatter") else case.total),
        "recv_bytes_per_rank": int(case.recv_bytes),
        "root_send_bytes": int(case.root_send_bytes),
        "aggregate_input_bytes": int(case.aggregate_input_bytes),
        "payload_definition": case.payload_definition,
        "dtype": dtype_name,
        "warmup": warmup,
        "repeats": repeats,
        "samples_ms": samples,
        "enqueue_samples_ms": enqueue if use_events else None,
        "correct": verification["correct"],
        "payload_correct": verification["payload_correct"],
        "send_unchanged": verification["send_unchanged"],
        "guard_intact": verification["guard_intact"],
        "valid": verification["valid"],
        "verification_detail": verification["detail"],
        "cpu": {
            "alloc_peak_bytes": alloc_peak,
            "rss_before_bytes": rss_before,
            "rss_after_bytes": rss_after,
        },
        "gpu": None,
    }
    if use_events:
        result["gpu"] = {
            "before": gpu_before,
            "after": gpu_after,
            "pool_used_delta_bytes": (
                (gpu_after or {}).get("pool_used_bytes", 0)
                - (gpu_before or {}).get("pool_used_bytes", 0)
                if gpu_before and gpu_after
                else None
            ),
            "device_used_delta_bytes": (
                (gpu_after or {}).get("device_used_bytes", 0)
                - (gpu_before or {}).get("device_used_bytes", 0)
                if gpu_before and gpu_after
                else None
            ),
        }
    # Release buffers so large sweeps do not accumulate memory.
    del case
    gc.collect()
    if backend == "nccl":
        with contextlib.suppress(Exception):
            cp.get_default_memory_pool().free_all_blocks()
    return result


def _latency_summary(samples: List[float]) -> Dict[str, Any]:
    if not samples:
        return {}
    arr = np.asarray(samples, dtype=float)
    return {
        "p50_ms": float(np.percentile(arr, 50)),
        "p95_ms": float(np.percentile(arr, 95)),
        "mean_ms": float(arr.mean()),
        "min_ms": float(arr.min()),
        "max_ms": float(arr.max()),
    }


def _run_sweep_sync(
    plan: Dict[str, Any],
    rank: int,
    world: int,
    backend: str,
    layer: str,
    call: Callable[[str, Case], None],
    init_ms: float,
    aux: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    items = _plans_for_rank(plan, rank)
    results: List[Dict[str, Any]] = []
    skips: List[Dict[str, Any]] = []
    for item in items:
        if item["skip"] is not None:
            skips.append(
                {
                    "op": item["op"],
                    "requested_bytes": item["requested_bytes"],
                    "reason": item["skip"],
                }
            )
            continue
        try:
            res = _run_case_sync(
                plan, call, item["op"], item["requested_bytes"], rank, world,
                backend, plan["dtype"],
            )
        except _SkipCase as exc:
            skips.append(
                {
                    "op": item["op"],
                    "requested_bytes": item["requested_bytes"],
                    "reason": str(exc),
                }
            )
            continue
        results.append(res)
    return {
        "rank": rank,
        "layer": layer,
        "backend": backend,
        "world": world,
        "init_ms": float(init_ms),
        "results": results,
        "skips": skips,
        "aux": aux or {},
        "transport": "tcp" if sys.platform.startswith("linux") else "uv",
    }


# ---------------------------------------------------------------------------
# Overlap (communication / computation) measurement — Gloo pg/native
# ---------------------------------------------------------------------------


def _busy_compute(iterations: int = 250000) -> float:
    """Pure-Python CPU work; holds the GIL unless a blocking call releases it."""
    x = 123456789
    for _ in range(iterations):
        x = (1103515245 * x + 12345) & 0x7FFFFFFF
    return float(x)


def run_overlap(
    plan: Dict[str, Any],
    rank: int,
    world: int,
    call: Callable[[str, Case], None],
) -> Dict[str, Any]:
    """Delayed-peer allreduce: comm-only, compute-only, overlapped wall time.

    Rank 0 does the compute; rank 1 delays ``delay_ms`` before entering the
    matching allreduce.  If the blocking Gloo call releases the GIL (T03) the
    Python compute thread progresses during the wait and ``overlap_gain_ms`` is
    close to ``min(comm, compute)``; if the GIL is held, compute only starts
    after the collective returns and the gain is ~0.
    """
    import threading

    size = int(plan.get("overlap_size_bytes", 64 * 1024))
    rounds = int(plan.get("overlap_rounds", 5))
    delay_ms = float(plan.get("overlap_delay_ms", 300.0))
    iterations = int(plan.get("overlap_compute_iterations", 1000000))

    # Synchronise the two ranks by doing one allreduce first.
    sync_case = build_case("allreduce", size, rank, world, plan["dtype"], "gloo")
    call("allreduce", sync_case)

    comm_only: List[float] = []
    compute_only: List[float] = []
    overlap_wall: List[float] = []
    overlap_comm: List[float] = []
    overlap_compute: List[float] = []
    overlap_gain: List[float] = []
    for _ in range(rounds):
        # comm-only with delayed peer
        if rank == 1:
            time.sleep(delay_ms / 1000.0)
            t0 = time.perf_counter_ns()
            call("allreduce", sync_case)
            comm_only.append((time.perf_counter_ns() - t0) / 1e6)
        else:
            t0 = time.perf_counter_ns()
            call("allreduce", sync_case)
            comm_only.append((time.perf_counter_ns() - t0) / 1e6)

        # compute-only on rank 0; rank 1 waits at the next matching allreduce
        if rank == 0:
            t0 = time.perf_counter_ns()
            _busy_compute(iterations)
            compute_only.append((time.perf_counter_ns() - t0) / 1e6)
            call("allreduce", sync_case)
        else:
            time.sleep(delay_ms / 1000.0)
            call("allreduce", sync_case)

        # overlap: rank 0 runs compute in a thread while calling allreduce
        if rank == 0:
            thread_result: Dict[str, float] = {}
            compute_start = threading.Event()

            def worker() -> None:
                # Wait until the main thread is about to enter the native call so
                # pre-comm CPU time does not masquerade as overlap.
                compute_start.wait()
                t0 = time.perf_counter_ns()
                _busy_compute(iterations)
                thread_result["compute_ms"] = (time.perf_counter_ns() - t0) / 1e6

            thread = threading.Thread(target=worker, name="overlap-compute")
            t_wall0 = time.perf_counter_ns()
            thread.start()
            compute_start.set()
            t0 = time.perf_counter_ns()
            call("allreduce", sync_case)
            comm_ms = (time.perf_counter_ns() - t0) / 1e6
            thread.join()
            wall_ms = (time.perf_counter_ns() - t_wall0) / 1e6
            overlap_wall.append(wall_ms)
            overlap_comm.append(comm_ms)
            overlap_compute.append(thread_result.get("compute_ms", float("nan")))
            overlap_gain.append(
                comm_only[-1] + compute_only[-1] - wall_ms
            )
        else:
            time.sleep(delay_ms / 1000.0)
            call("allreduce", sync_case)
        # Re-align both ranks after the overlap round: if the GIL was held, the
        # rank-0 compute thread finishes after its allreduce returned, which
        # would otherwise shift the start of the next comm-only measurement.
        call("allreduce", sync_case)

    result: Dict[str, Any] = {
        "op": "allreduce",
        "size_bytes": size,
        "ranks": world,
        "delay_ms": delay_ms,
        "rounds": rounds,
        "comm_only_ms": comm_only,
        "compute_only_ms": compute_only,
    }
    if rank == 0:
        result.update(
            {
                "overlap_wall_ms": overlap_wall,
                "overlap_comm_ms": overlap_comm,
                "overlap_compute_ms": overlap_compute,
                "overlap_gain_ms": overlap_gain,
                "summary": {
                    "comm_only_p50_ms": float(np.percentile(comm_only, 50)),
                    "compute_only_p50_ms": float(np.percentile(compute_only, 50)),
                    "overlap_wall_p50_ms": float(np.percentile(overlap_wall, 50)),
                    "overlap_comm_p50_ms": float(np.percentile(overlap_comm, 50)),
                    "overlap_compute_p50_ms": float(
                        np.nanpercentile(overlap_compute, 50)
                    ),
                    "overlap_gain_p50_ms": float(np.percentile(overlap_gain, 50)),
                },
            }
        )
        s = result["summary"]
        denom = min(s["comm_only_p50_ms"], s["compute_only_p50_ms"])
        s["overlap_efficiency"] = (
            float(s["overlap_gain_p50_ms"] / denom) if denom > 0 else None
        )
        s["definition"] = (
            "overlap_gain = comm_only + compute_only - overlap_wall; "
            "efficiency = gain / min(comm_only, compute_only); "
            "~1 means full overlap (GIL released), ~0 means serialized."
        )
    return result


# ---------------------------------------------------------------------------
# Worker entry points
# ---------------------------------------------------------------------------


def _setup_master_env(port: int) -> None:
    os.environ["COLLECTIVE_MASTER_IP"] = "127.0.0.1"
    os.environ["COLLECTIVE_MASTER_PORT"] = str(port)
    if os.environ.get("NCCL_MULTI_RANK_GPU_ENABLE") == "1":
        os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")


def _run_pg_worker(plan: Dict[str, Any], rank: int, port: int) -> Dict[str, Any]:
    _setup_master_env(port)
    world = plan["ranks"]
    backend = plan["backend"]
    layer = "pg"
    t0 = time.perf_counter()
    if backend == "gloo":
        from xoscar.collective.process_group import ProcessGroupGloo

        pg = ProcessGroupGloo("127.0.0.1", rank, world, group_name="default")
    elif backend == "nccl":
        from xoscar.collective.process_group import ProcessGroupNCCL

        pg = ProcessGroupNCCL(
            "127.0.0.1", rank, int(plan.get("device_id", 0)), world,
            group_name="default",
        )
    else:  # pragma: no cover
        raise ValueError(backend)
    init_ms = (time.perf_counter() - t0) * 1000.0

    call = make_pg_callable(pg, plan["algorithm"], backend)
    aux: Dict[str, Any] = {}
    if plan["mode"] in ("overlap", "all") and backend == "gloo":
        aux["overlap"] = run_overlap(plan, rank, world, call)
    if plan["mode"] == "overlap":
        result = {
            "rank": rank,
            "layer": layer,
            "backend": backend,
            "world": world,
            "init_ms": float(init_ms),
            "results": [],
            "skips": [],
            "aux": aux,
            "transport": "tcp" if sys.platform.startswith("linux") else "uv",
        }
    else:
        result = _run_sweep_sync(plan, rank, world, backend, layer, call, init_ms, aux)

    sync_fn = getattr(pg, "synchronize", None)
    if sync_fn is not None and backend == "nccl":
        with contextlib.suppress(Exception):
            sync_fn()
    close_fn = getattr(pg, "close", None)
    if close_fn is not None:
        with contextlib.suppress(Exception):
            close_fn()
    return result


def _run_native_worker(plan: Dict[str, Any], rank: int, port: int) -> Dict[str, Any]:
    _setup_master_env(port)
    world = plan["ranks"]
    backend = "gloo"
    layer = "native"

    from xoscar.collective import xoscar_pygloo as xp

    t0 = time.perf_counter()
    # The benchmark stays standalone against baseline worktrees where
    # ``tests/_helpers.py`` may not exist, so build store/context locally.
    from datetime import timedelta

    options = xp.rendezvous.TCPStoreOptions()
    options.port = int(port)
    options.isServer = rank == 0
    options.numWorkers = int(world)
    options.timeout = timedelta(seconds=float(plan.get("timeout", 120.0)))
    store = xp.rendezvous.TCPStore("127.0.0.1", options)
    prefix = xp.rendezvous.PrefixStore(str(world), store)
    transport = xp.transport.tcp if sys.platform.startswith("linux") else xp.transport.uv
    device = transport.CreateDevice(transport.attr("127.0.0.1"))
    context = xp.rendezvous.Context(rank, world)
    with contextlib.suppress(Exception):
        context.setTimeout(timedelta(seconds=float(plan.get("timeout", 120.0))))
    context.connectFullMesh(prefix, device)
    init_ms = (time.perf_counter() - t0) * 1000.0

    call = make_native_callable(xp, context, plan["algorithm"])
    aux: Dict[str, Any] = {}
    if plan["mode"] in ("overlap", "all"):
        aux["overlap"] = run_overlap(plan, rank, world, call)
    if plan["mode"] == "overlap":
        result = {
            "rank": rank,
            "layer": layer,
            "backend": backend,
            "world": world,
            "init_ms": float(init_ms),
            "results": [],
            "skips": [],
            "aux": aux,
            "transport": "tcp" if sys.platform.startswith("linux") else "uv",
        }
    else:
        result = _run_sweep_sync(plan, rank, world, backend, layer, call, init_ms, aux)
    with contextlib.suppress(Exception):
        context.closeConnections()
    return result


def _make_bench_actor_class():
    from xoscar import Actor

    class BenchWorkerActor(Actor):
        """Runs the full public-API benchmark inside a real actor-pool worker."""

        def __init__(self, rank, world, plan, out_path):
            self._rank = int(rank)
            self._world = int(world)
            self._plan = plan
            self._out_path = out_path

        async def run(self):
            import os as _os
            import time as _time

            from xoscar.collective import core as collective_core
            from xoscar.collective.common import RANK_ADDRESS_ENV_KEY

            self._os_env_snapshot = _os.environ.get(RANK_ADDRESS_ENV_KEY)
            _os.environ[RANK_ADDRESS_ENV_KEY] = self.address
            backend = self._plan["backend"]
            layer = "api"
            t0 = _time.perf_counter()
            if backend == "gloo":
                await collective_core.init_process_group(self._rank, self._world, "gloo")
            else:
                await collective_core.init_process_group(
                    self._rank, self._world, "nccl", device_id=int(self._plan.get("device_id", 0))
                )
            init_ms = (_time.perf_counter() - t0) * 1000.0

            call, supports_destroy = make_api_callable(collective_core, self._plan["algorithm"])
            aux: Dict[str, Any] = {"supports_destroy_process_group": supports_destroy}
            if self._plan["mode"] in ("overlap", "all"):
                aux["overlap_note"] = (
                    "communication/computation overlap is measured on the Gloo pg/native "
                    "layers; the api layer's event-loop scheduling is covered by the T11 "
                    "async actor-response tests"
                )

            async def async_call(op: str, case: Case) -> None:
                await call(op, case)

            # Async mirror of _run_sweep_sync (same allocations, timing and checks).
            items = _plans_for_rank(self._plan, self._rank)
            results: List[Dict[str, Any]] = []
            skips: List[Dict[str, Any]] = []
            for item in items:
                op = item["op"]
                requested = item["requested_bytes"]
                if item["skip"] is not None:
                    skips.append({"op": op, "requested_bytes": requested, "reason": item["skip"]})
                    continue
                case = build_case(
                    op, requested, self._rank, self._world, self._plan["dtype"], backend
                )
                repeats, warmup = repeats_for_size(
                    case.size_bytes, int(self._plan["repeats"]), int(self._plan["warmup"])
                )
                use_events = backend == "nccl"
                cp = None
                if use_events:
                    import cupy as cp  # type: ignore

                try:
                    for _ in range(warmup):
                        await async_call(op, case)
                    if use_events:
                        cp.cuda.Stream.null.synchronize()
                    samples: List[float] = []
                    enqueue: List[float] = []
                    events = []
                    rss_before = _rss_bytes()
                    gpu_before = _gpu_mem() if use_events else None
                    for _ in range(repeats):
                        if use_events:
                            start_ev = cp.cuda.Event()
                            end_ev = cp.cuda.Event()
                            start_ev.record()
                            tt0 = _time.perf_counter_ns()
                            await async_call(op, case)
                            tt1 = _time.perf_counter_ns()
                            end_ev.record()
                            enqueue.append((tt1 - tt0) / 1e6)
                            events.append((start_ev, end_ev))
                        else:
                            tt0 = _time.perf_counter_ns()
                            await async_call(op, case)
                            tt1 = _time.perf_counter_ns()
                            samples.append((tt1 - tt0) / 1e6)
                    if use_events:
                        cp.cuda.Stream.null.synchronize()
                        samples = [float(s.elapsed_time(e)) for s, e in events]
                    rss_after = _rss_bytes()
                    gpu_after = _gpu_mem() if use_events else None
                    verification = verify_case(case)
                    alloc_peak = None
                    try:
                        import tracemalloc

                        tracemalloc.start()
                        await async_call(op, case)
                        _, peak = tracemalloc.get_traced_memory()
                        tracemalloc.stop()
                        alloc_peak = int(peak)
                    except _SkipCase:
                        if tracemalloc.is_tracing():
                            tracemalloc.stop()
                        raise
                    except Exception:
                        with contextlib.suppress(Exception):
                            if tracemalloc.is_tracing():
                                tracemalloc.stop()
                    if use_events:
                        cp.cuda.Stream.null.synchronize()
                except _SkipCase as exc:
                    skips.append({"op": op, "requested_bytes": requested, "reason": str(exc)})
                    continue
                entry = {
                    "op": op,
                    "requested_bytes": int(requested),
                    "size_bytes": int(case.size_bytes),
                    "count": int(case.count if op not in ("alltoall", "reduce_scatter") else case.total),
                    "recv_bytes_per_rank": int(case.recv_bytes),
                    "root_send_bytes": int(case.root_send_bytes),
                    "aggregate_input_bytes": int(case.aggregate_input_bytes),
                    "payload_definition": case.payload_definition,
                    "dtype": self._plan["dtype"],
                    "warmup": warmup,
                    "repeats": repeats,
                    "samples_ms": samples,
                    "enqueue_samples_ms": enqueue if use_events else None,
                    "correct": verification["correct"],
                    "payload_correct": verification["payload_correct"],
                    "send_unchanged": verification["send_unchanged"],
                    "guard_intact": verification["guard_intact"],
                    "valid": verification["valid"],
                    "verification_detail": verification["detail"],
                    "cpu": {
                        "alloc_peak_bytes": alloc_peak,
                        "rss_before_bytes": rss_before,
                        "rss_after_bytes": rss_after,
                    },
                    "gpu": None,
                }
                if use_events:
                    entry["gpu"] = {
                        "before": gpu_before,
                        "after": gpu_after,
                        "pool_used_delta_bytes": (
                            (gpu_after or {}).get("pool_used_bytes", 0)
                            - (gpu_before or {}).get("pool_used_bytes", 0)
                            if gpu_before and gpu_after
                            else None
                        ),
                        "device_used_delta_bytes": (
                            (gpu_after or {}).get("device_used_bytes", 0)
                            - (gpu_before or {}).get("device_used_bytes", 0)
                            if gpu_before and gpu_after
                            else None
                        ),
                    }
                results.append(entry)
                del case
                gc.collect()
                if use_events:
                    with contextlib.suppress(Exception):
                        cp.get_default_memory_pool().free_all_blocks()

            if supports_destroy:
                with contextlib.suppress(Exception):
                    await collective_core.destroy_process_group()
            payload = {
                "rank": self._rank,
                "layer": layer,
                "backend": backend,
                "world": self._world,
                "init_ms": float(init_ms),
                "results": results,
                "skips": skips,
                "aux": aux,
                "transport": "tcp" if sys.platform.startswith("linux") else "uv",
            }
            with open(self._out_path, "w", encoding="utf-8") as handle:
                json.dump(payload, handle, indent=2)
            return payload

    return BenchWorkerActor


def _run_api_worker(plan: Dict[str, Any], rank: int, port: int) -> Dict[str, Any]:
    """Per-rank driver: one-process actor pool + BenchWorkerActor + ping probe."""
    from xoscar import actor_ref, create_actor_pool, get_pool_config
    from xoscar.context import get_context

    world = plan["ranks"]
    backend = plan["backend"]
    out_path = plan["out_dir"] if "out_dir" in plan else plan["_out_path"]
    env = {
        "COLLECTIVE_MASTER_IP": "127.0.0.1",
        "COLLECTIVE_MASTER_PORT": str(port),
    }
    if backend == "nccl":
        env["COLLECTIVE_DEVICE_ID_FOR_AN_ACTOR"] = str(plan.get("device_id", 0))
        if os.environ.get("NCCL_MULTI_RANK_GPU_ENABLE") == "1":
            env["NCCL_MULTI_RANK_GPU_ENABLE"] = "1"

    async def _main() -> Dict[str, Any]:
        t0 = time.perf_counter()
        pool = await create_actor_pool(
            "127.0.0.1",
            n_process=1,
            envs=[env],
        )
        setup_ms = 0.0
        try:
            config = (await get_pool_config(pool.external_address)).as_dict()
            all_addrs = list(config["mapping"].keys())
            all_addrs.remove(pool.external_address)
            worker_addr = all_addrs[0]
            BenchActor = _make_bench_actor_class()
            t_actor0 = time.perf_counter()
            actor = await get_context().create_actor(
                BenchActor, rank, world, plan, out_path, address=worker_addr
            )
            setup_ms = (time.perf_counter() - t0) * 1000.0
            actor_payload = await actor.run()
            actor_payload["setup_ms"] = float(setup_ms)

            # --- actor ping / actor_ref acquisition (T18 entry layers) ---
            aux = actor_payload.setdefault("aux", {})
            ping_samples: List[float] = []
            acquire_samples: List[float] = []
            try:
                # Let the actor finish its final messages before probing.
                for _ in range(5):
                    ref = await actor_ref(address=worker_addr, uid="RankActor")
                    await ref.rank()
                for _ in range(40):
                    ta = time.perf_counter_ns()
                    ref = await actor_ref(address=worker_addr, uid="RankActor")
                    tb = time.perf_counter_ns()
                    await ref.rank()
                    tc = time.perf_counter_ns()
                    acquire_samples.append((tb - ta) / 1e6)
                    ping_samples.append((tc - tb) / 1e6)
                aux["actor_ref_acquire_ms"] = _latency_summary(acquire_samples)
                aux["actor_ping_ms"] = _latency_summary(ping_samples)
                aux["actor_ping_definition"] = (
                    "actor_ref(RankActor) acquire + await rank() RPC from the rank driver process"
                )
            except Exception as exc:
                aux["actor_ping_error"] = repr(exc)

            try:
                from xoscar.collective import core as _core

                aux["has_destroy_process_group"] = hasattr(_core, "destroy_process_group")
            except Exception:
                pass
            return actor_payload
        finally:
            with contextlib.suppress(Exception):
                await pool.stop()

    payload = asyncio.run(_main())
    with open(out_path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)
    return payload


def worker_main(args: argparse.Namespace) -> int:
    plan = json.loads(Path(args.plan).read_text(encoding="utf-8"))
    plan["layer"] = args.worker_layer or plan["layer"]
    rank = int(args.rank)
    world = int(plan["ranks"])
    port = int(args.port)
    outdir = Path(args.out)
    outdir.mkdir(parents=True, exist_ok=True)
    out_path = outdir / f"rank-{rank}.json"
    layer = plan["layer"]
    backend = plan["backend"]
    try:
        if layer == "pg":
            payload = _run_pg_worker(plan, rank, port)
        elif layer == "native":
            payload = _run_native_worker(plan, rank, port)
        elif layer == "api":
            plan["_out_path"] = str(out_path)
            payload = _run_api_worker(plan, rank, port)
        else:  # pragma: no cover
            raise ValueError(f"unknown layer {layer!r}")
        payload.setdefault("rank", rank)
        payload["layer"] = layer
        payload["backend"] = backend
        payload["world"] = world
        payload["pid"] = os.getpid()
        payload["python"] = sys.version
        if not (layer == "api"):
            with open(out_path, "w", encoding="utf-8") as handle:
                json.dump(payload, handle, indent=2)
        return 0
    except BaseException:
        tb = traceback.format_exc()
        with open(out_path, "w", encoding="utf-8") as handle:
            json.dump(
                {
                    "rank": rank,
                    "layer": layer,
                    "backend": backend,
                    "world": world,
                    "fatal": tb,
                    "pid": os.getpid(),
                },
                handle,
                indent=2,
            )
        traceback.print_exc()
        return 1


# ---------------------------------------------------------------------------
# Driver: run one (layer, ranks) group and aggregate
# ---------------------------------------------------------------------------


def _pct(values: Sequence[float], q: float) -> Optional[float]:
    if not values:
        return None
    return float(np.percentile(np.asarray(values, dtype=float), q))


def aggregate_group(
    plan: Dict[str, Any],
    layer: str,
    ranks: int,
    rank_payloads: List[Dict[str, Any]],
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Merge per-rank raw samples into per-(op,size) summary rows."""
    if plan.get("mode") == "overlap":
        return [], []
    backend = plan["backend"]
    dtype_name = plan["dtype"]
    transport = rank_payloads[0].get("transport", "unknown") if rank_payloads else "unknown"
    by_rank: List[Dict[Tuple[str, int], Dict[str, Any]]] = []
    skip_by_rank: List[Dict[Tuple[str, int], str]] = []
    for payload in rank_payloads:
        mapping = {}
        for item in payload.get("results", []):
            mapping[(item["op"], int(item["requested_bytes"]))] = item
        by_rank.append(mapping)
        smap = {}
        for skip in payload.get("skips", []):
            smap[(skip["op"], int(skip["requested_bytes"]))] = skip["reason"]
        skip_by_rank.append(smap)

    results: List[Dict[str, Any]] = []
    skipped: List[Dict[str, Any]] = []
    for op in plan["ops"]:
        for requested in plan["sizes"]:
            key = (op, int(requested))
            items = [mapping.get(key) for mapping in by_rank]
            if all(item is None for item in items):
                reasons = [
                    smap.get(key) for smap in skip_by_rank if smap.get(key) is not None
                ]
                reason = reasons[0] if reasons else "not reported by any rank"
                skipped.append(
                    {
                        "layer": layer,
                        "backend": backend,
                        "op": op,
                        "requested_bytes": int(requested),
                        "reason": reason,
                        "ranks": ranks,
                    }
                )
                continue
            if any(item is None for item in items):
                missing = [r for r, item in enumerate(items) if item is None]
                skipped.append(
                    {
                        "layer": layer,
                        "backend": backend,
                        "op": op,
                        "requested_bytes": int(requested),
                        "reason": f"only some ranks reported results; missing ranks={missing}",
                        "ranks": ranks,
                    }
                )
                continue
            assert all(item is not None for item in items)
            good = [item for item in items if item is not None]
            P = ranks
            n_iters = min(len(item["samples_ms"]) for item in good)
            samples_ms = [
                [float(good[r]["samples_ms"][i]) for r in range(P)]
                for i in range(n_iters)
            ]
            slowest = [max(row) for row in samples_ms]
            per_rank = []
            for r in range(P):
                own = [row[r] for row in samples_ms]
                per_rank.append(
                    {
                        "rank": r,
                        "p50_ms": _pct(own, 50),
                        "p95_ms": _pct(own, 95),
                        "mean_ms": float(np.mean(own)) if own else None,
                    }
                )
            slowest_rank = max(per_rank, key=lambda row: row["p50_ms"] or 0.0)["rank"]
            p50 = _pct(slowest, 50)
            p95 = _pct(slowest, 95)
            size_bytes = int(good[0]["size_bytes"])
            agg_bytes = int(good[0]["aggregate_input_bytes"])
            bw = (agg_bytes / (p50 / 1000.0) / 1e9) if p50 else None
            bw_rank = (size_bytes / (p50 / 1000.0) / 1e9) if p50 else None

            enqueue_samples = None
            enqueue_summary = None
            if any(item.get("enqueue_samples_ms") for item in good):
                raw_enq = [item.get("enqueue_samples_ms") or [] for item in good]
                n_enq = min(len(x) for x in raw_enq)
                enqueue_samples = [
                    [float(raw_enq[r][i]) for r in range(P)] for i in range(n_enq)
                ]
                flat_enq = [x for row in enqueue_samples for x in row]
                enqueue_summary = _latency_summary(flat_enq)

            correct = all(bool(item.get("correct")) for item in good)
            guard_values = [item.get("guard_intact") for item in good]
            guard_intact = (
                all(bool(v) for v in guard_values) if any(v is not None for v in guard_values) else None
            )
            valid = bool(correct and guard_intact is not False)
            detail = [
                {"rank": r, "detail": good[r].get("verification_detail")}
                for r in range(P)
                if good[r].get("verification_detail")
            ]
            notes: List[str] = []
            if op == "scatter" and guard_intact is False:
                notes.append(
                    "baseline T01: ProcessGroupGloo.scatter used sum(slice sizes) as "
                    "per-slice size; payload first N elements is correct but guard "
                    "regions were overwritten, so latency is NOT a valid baseline"
                )
            if layer == "api" and not good[0].get("correct", True):
                notes.append("verification failed")
            init_ms_values = [p.get("init_ms") for p in rank_payloads]
            init_ms = max(v for v in init_ms_values if v is not None) if any(v is not None for v in init_ms_values) else None
            setup_values = [p.get("setup_ms") for p in rank_payloads]
            setup_ms = max(v for v in setup_values if v is not None) if any(v is not None for v in setup_values) else None
            total_init_ms = (init_ms or 0.0) + (setup_ms or 0.0)
            alloc_peaks = [
                (item.get("cpu") or {}).get("alloc_peak_bytes") for item in good
            ]
            alloc_peaks = [v for v in alloc_peaks if v is not None]
            rss_deltas = []
            for item in good:
                cpu = item.get("cpu") or {}
                if cpu.get("rss_before_bytes") and cpu.get("rss_after_bytes"):
                    rss_deltas.append(cpu["rss_after_bytes"] - cpu["rss_before_bytes"])
            gpu_before = [((item.get("gpu") or {}).get("before")) for item in good]
            gpu_after = [((item.get("gpu") or {}).get("after")) for item in good]
            gpu_summary = None
            if any(g is not None for g in gpu_before + gpu_after):
                def _max_field(entries, field):
                    vals = [e.get(field) for e in entries if e and e.get(field) is not None]
                    return max(vals) if vals else None

                gpu_summary = {
                    "per_rank_before": gpu_before,
                    "per_rank_after": gpu_after,
                    "max_pool_used_before_bytes": _max_field(gpu_before, "pool_used_bytes"),
                    "max_pool_used_after_bytes": _max_field(gpu_after, "pool_used_bytes"),
                    "max_device_used_before_bytes": _max_field(gpu_before, "device_used_bytes"),
                    "max_device_used_after_bytes": _max_field(gpu_after, "device_used_bytes"),
                    "max_pool_used_delta_bytes": max(
                        [((item.get("gpu") or {}).get("pool_used_delta_bytes") or 0) for item in good] or [0]
                    ),
                    "max_device_used_delta_bytes": max(
                        [((item.get("gpu") or {}).get("device_used_delta_bytes") or 0) for item in good] or [0]
                    ),
                }

            result = {
                "layer": layer,
                "backend": backend,
                "transport": transport,
                "op": op,
                "ranks": P,
                "dtype": dtype_name,
                "algorithm": plan["algorithm"] if op == "allreduce" else None,
                "requested_size_bytes": int(requested),
                "size_bytes": size_bytes,
                "count": int(good[0]["count"]),
                "recv_bytes_per_rank": int(good[0]["recv_bytes_per_rank"]),
                "root_send_bytes": int(good[0]["root_send_bytes"]),
                "aggregate_input_bytes": agg_bytes,
                "payload_definition": good[0].get("payload_definition", ""),
                "warmup": good[0].get("warmup"),
                "repeats": n_iters,
                "init_ms": init_ms,
                "setup_ms": setup_ms,
                "total_init_ms": total_init_ms,
                "init_ms_per_rank": [p.get("init_ms") for p in rank_payloads],
                "samples_ms": samples_ms,
                "enqueue_samples_ms": enqueue_samples,
                "slowest_rank_per_round_ms": slowest,
                "summary": {
                    "p50_ms": p50,
                    "p95_ms": p95,
                    "mean_ms": float(np.mean(slowest)) if slowest else None,
                    "min_ms": float(np.min(slowest)) if slowest else None,
                    "max_ms": float(np.max(slowest)) if slowest else None,
                    "slowest_rank": slowest_rank,
                    "slowest_rank_p50_ms": per_rank[slowest_rank]["p50_ms"],
                    "per_rank": per_rank,
                    "bandwidth_gbps": bw,
                    "bandwidth_gbps_per_rank": bw_rank,
                    "bandwidth_formula": "P * size_bytes / (p50_ms / 1000) / 1e9 (aggregate input bytes / slowest-rank same-round P50)",
                    "enqueue": enqueue_summary,
                },
                "correct": bool(correct),
                "guard_intact": guard_intact,
                "valid": valid,
                "verification_detail": detail or None,
                "cpu": {
                    "alloc_peak_bytes_max": max(alloc_peaks) if alloc_peaks else None,
                    "rss_delta_bytes_max": max(rss_deltas) if rss_deltas else None,
                },
                "gpu": gpu_summary,
                "notes": notes,
            }
            results.append(result)
    return results, skipped


def _plan_for_group(plan: Dict[str, Any], layer: str, ranks: int) -> Dict[str, Any]:
    p = copy.deepcopy(plan)
    p["layer"] = layer
    p["ranks"] = ranks
    return p


def run_group(
    plan: Dict[str, Any],
    layer: str,
    ranks: int,
    *,
    timeout: float,
    env_extra: Optional[Dict[str, str]] = None,
    verbose: bool = True,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]], Optional[Dict[str, Any]]]:
    """Spawn ``ranks`` worker processes for one (layer, ranks) group."""
    group_plan = _plan_for_group(plan, layer, ranks)
    port = find_free_port("127.0.0.1")
    script = os.path.abspath(__file__)
    workdir = Path(tempfile.mkdtemp(prefix=f"xoscar-bench-{layer}-{ranks}-"))
    plan_path = workdir / "plan.json"
    plan_path.write_text(json.dumps(group_plan), encoding="utf-8")
    outdir = workdir / "out"
    outdir.mkdir()
    env = dict(os.environ)
    if env_extra:
        env.update(env_extra)
    env.setdefault("PYTHONUNBUFFERED", "1")
    # Make sure the benchmark module's directory is importable by actor-pool
    # children started from the worker process.
    extra_path = os.path.dirname(script)
    env["PYTHONPATH"] = (
        extra_path + os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else extra_path
    )
    procs = []
    log_files = []
    try:
        for rank in range(ranks):
            log_path = workdir / f"rank-{rank}.log"
            log_file = open(log_path, "w", encoding="utf-8", errors="replace")
            log_files.append(log_file)
            cmd = [
                sys.executable,
                script,
                "--worker",
                "--worker-layer",
                layer,
                "--plan",
                str(plan_path),
                "--rank",
                str(rank),
                "--port",
                str(port),
                "--out",
                str(outdir),
            ]
            proc = subprocess.Popen(cmd, env=env, stdout=log_file, stderr=subprocess.STDOUT)
            procs.append((rank, proc, log_path))
        deadline = time.monotonic() + timeout
        for rank, proc, _ in procs:
            proc.wait(timeout=max(0.0, deadline - time.monotonic()))
        timed_out = False
    except subprocess.TimeoutExpired:
        timed_out = True
    finally:
        for _, proc, _ in procs:
            if proc.poll() is None:
                with contextlib.suppress(Exception):
                    proc.kill()
        for _, proc, _ in procs:
            with contextlib.suppress(Exception):
                proc.wait(timeout=10)
        for handle in log_files:
            with contextlib.suppress(Exception):
                handle.close()

    payloads: List[Dict[str, Any]] = []
    errors: List[Dict[str, Any]] = []
    for rank, proc, log_path in procs:
        out_path = outdir / f"rank-{rank}.json"
        log_tail = ""
        with contextlib.suppress(Exception):
            if log_path.exists() and log_path.stat().st_size:
                log_tail = "\n".join(
                    log_path.read_text(encoding="utf-8", errors="replace").splitlines()[-25:]
                )
        if out_path.exists():
            with contextlib.suppress(Exception):
                data = json.loads(out_path.read_text(encoding="utf-8"))
                if "fatal" in data:
                    errors.append(
                        {
                            "layer": layer,
                            "ranks": ranks,
                            "rank": rank,
                            "error": data["fatal"],
                            "log_tail": log_tail,
                            "log_path": str(log_path),
                        }
                    )
                else:
                    payloads.append(data)
        if proc.returncode not in (0, None):
            if not any(e.get("rank") == rank for e in errors):
                errors.append(
                    {
                        "layer": layer,
                        "ranks": ranks,
                        "rank": rank,
                        "error": f"exit code {proc.returncode}",
                        "log_tail": log_tail,
                        "log_path": str(log_path),
                    }
                )
    if timed_out:
        errors.append(
            {
                "layer": layer,
                "ranks": ranks,
                "rank": None,
                "error": f"group exceeded timeout={timeout}s; killed",
                "log_tail": "",
                "log_path": str(workdir),
            }
        )

    if errors or len(payloads) != ranks:
        if verbose:
            print(
                f"[warn] layer={layer} ranks={ranks}: {len(errors)} error(s), "
                f"{len(payloads)}/{ranks} rank result(s); logs in {workdir}",
                file=sys.stderr,
            )
        # Never leave the caller without an explanation; keep logs for diagnosis.
        return [], [], errors, {"workdir": str(workdir)}
    results, skipped = aggregate_group(group_plan, layer, ranks, payloads)

    aux_group: Dict[str, Any] = {}
    # collect rank-0 aux (overlap, actor ping, ...)
    for payload in payloads:
        if payload.get("rank") == 0:
            aux_group.update(payload.get("aux") or {})
    # aggregate overlap from rank 0
    if "overlap" in aux_group:
        aux_group["overlap"] = dict(aux_group["overlap"])
        aux_group["overlap"]["layer"] = layer
    setup_ms = None
    init_values = [p.get("init_ms") for p in payloads if p.get("init_ms") is not None]
    if init_values:
        setup_ms = {
            "init_ms_max": max(init_values),
            "init_ms_per_rank": [p.get("init_ms") for p in payloads],
            "setup_ms_max": max(
                [p.get("setup_ms") for p in payloads if p.get("setup_ms") is not None] or [0]
            )
            or None,
            "driver_init_wall_ms_max": max(
                [p.get("driver_init_wall_ms") for p in payloads if p.get("driver_init_wall_ms") is not None]
                or [0]
            )
            or None,
            "note": "init_ms measured inside each rank process (store/connectFullMesh, PG construction or init_process_group); setup_ms is the api layer pool+actor creation before init; driver_init_wall includes pool creation, actor creation and init_process_group",
        }
    else:
        setup_ms = None
    summary = {"group": {"layer": layer, "ranks": ranks}, "init": setup_ms, "aux": aux_group} if (setup_ms or aux_group) else None
    shutil.rmtree(workdir, ignore_errors=True)
    return results, skipped, [], summary


# ---------------------------------------------------------------------------
# Report comparison helpers
# ---------------------------------------------------------------------------


def load_report(path: str) -> Dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _row_key(row: Dict[str, Any]) -> Tuple[Any, ...]:
    return (
        row.get("layer"),
        row.get("backend"),
        row.get("op"),
        int(row.get("ranks")),
        int(row.get("size_bytes")),
        row.get("algorithm"),
        row.get("dtype"),
    )


def _brief(row: Dict[str, Any]) -> Dict[str, Any]:
    s = row.get("summary") or {}
    return {
        "p50_ms": s.get("p50_ms"),
        "p95_ms": s.get("p95_ms"),
        "bandwidth_gbps": s.get("bandwidth_gbps"),
        "slowest_rank": s.get("slowest_rank"),
        "valid": row.get("valid"),
        "correct": row.get("correct"),
        "guard_intact": row.get("guard_intact"),
        "init_ms": row.get("init_ms"),
        "repeats": row.get("repeats"),
    }


def compare_reports(baseline: Dict[str, Any], candidate: Dict[str, Any]) -> Dict[str, Any]:
    """Build a baseline-vs-candidate delta table (JSON-serialisable)."""
    base_map = {_row_key(r): r for r in baseline.get("results", [])}
    cand_map = {_row_key(r): r for r in candidate.get("results", [])}
    rows: List[Dict[str, Any]] = []
    for key in sorted(set(base_map) | set(cand_map), key=str):
        b = base_map.get(key)
        c = cand_map.get(key)
        row: Dict[str, Any] = {
            "layer": key[0],
            "backend": key[1],
            "op": key[2],
            "ranks": key[3],
            "size_bytes": key[4],
            "algorithm": key[5],
            "dtype": key[6],
        }
        if b is not None:
            row["baseline"] = _brief(b)
        if c is not None:
            row["candidate"] = _brief(c)
        if b is not None and c is not None:
            bvalid = bool(b.get("valid", True))
            cvalid = bool(c.get("valid", True))
            row["baseline_valid"] = bvalid
            row["candidate_valid"] = cvalid
            bs = b.get("summary") or {}
            cs = c.get("summary") or {}
            if bvalid and cvalid and bs.get("p50_ms") and cs.get("p50_ms"):
                bp50, cp50 = bs["p50_ms"], cs["p50_ms"]
                bp95, cp95 = bs.get("p95_ms"), cs.get("p95_ms")
                bbw, cbw = bs.get("bandwidth_gbps"), cs.get("bandwidth_gbps")
                d50 = (cp50 - bp50) / bp50 * 100.0 if bp50 else None
                d95 = (cp95 - bp95) / bp95 * 100.0 if bp95 and bp95 != 0 else None
                dbw = (cbw - bbw) / bbw * 100.0 if bbw else None
                row["delta_p50_ms_pct"] = round(d50, 2) if d50 is not None else None
                row["delta_p95_ms_pct"] = round(d95, 2) if d95 is not None else None
                row["delta_bandwidth_pct"] = round(dbw, 2) if dbw is not None else None
                if d50 is not None:
                    if d50 > 10.0:
                        row["status"] = "regression"
                    elif d50 < -10.0:
                        row["status"] = "improvement"
                    else:
                        row["status"] = "same"
                else:
                    row["status"] = "n/a"
            else:
                row["delta_p50_ms_pct"] = None
                row["delta_p95_ms_pct"] = None
                row["delta_bandwidth_pct"] = None
                if not bvalid and not cvalid:
                    row["status"] = "both-invalid"
                elif not bvalid:
                    row["status"] = "baseline-invalid"
                    row["note"] = (
                        "baseline row failed correctness/guard checks (e.g. T01 scatter "
                        "through pg/api); excluded from deltas — do not use as baseline"
                    )
                else:
                    row["status"] = "candidate-invalid"
                    row["note"] = "candidate row failed correctness/guard checks"
        elif b is not None:
            row["status"] = "removed-in-candidate"
        else:
            row["status"] = "new-in-candidate"
        rows.append(row)
    counts: Dict[str, int] = {}
    for row in rows:
        counts[row["status"]] = counts.get(row["status"], 0) + 1
    return {
        "schema": COMPARE_SCHEMA,
        "baseline": {
            "label": (baseline.get("meta") or {}).get("label"),
            "commit": (baseline.get("meta") or {}).get("commit"),
            "created_at_utc": (baseline.get("meta") or {}).get("created_at_utc"),
        },
        "candidate": {
            "label": (candidate.get("meta") or {}).get("label"),
            "commit": (candidate.get("meta") or {}).get("commit"),
            "created_at_utc": (candidate.get("meta") or {}).get("created_at_utc"),
        },
        "rows": rows,
        "status_counts": counts,
        "rules": {
            "delta": "(candidate - baseline) / baseline * 100",
            "latency": "slowest-rank same-round P50/P95; lower is better",
            "bandwidth": "aggregate input bytes / slowest-rank same-round P50; higher is better",
            "status_thresholds_pct": {"regression": "> +10% p50", "improvement": "< -10% p50"},
            "invalid_baseline": "rows with valid=false are excluded from deltas",
        },
    }


def _fmt_num(value: Optional[float], digits: int = 3) -> str:
    if value is None:
        return "—"
    if abs(value) >= 1000:
        return f"{value:.1f}"
    if abs(value) >= 10:
        return f"{value:.2f}"
    return f"{value:.{digits}f}"


def _fmt_size(size: int) -> str:
    for unit, div in (("GiB", 1024**3), ("MiB", 1024**2), ("KiB", 1024)):
        if size >= div:
            return f"{size / div:g} {unit}"
    return f"{size} B"


def format_comparison_markdown(cmp: Dict[str, Any]) -> str:
    lines = [
        "# Collective benchmark comparison",
        "",
        f"- baseline: {cmp['baseline'].get('label')} @ {cmp['baseline'].get('commit')} ({cmp['baseline'].get('created_at_utc')})",
        f"- candidate: {cmp['candidate'].get('label')} @ {cmp['candidate'].get('commit')} ({cmp['candidate'].get('created_at_utc')})",
        f"- status counts: {cmp.get('status_counts')}",
        "",
        "Delta = (candidate - baseline) / baseline × 100. Latency / bandwidth are P50 over the "
        "slowest rank per round. Rows with invalid baseline or candidate are excluded from deltas.",
        "",
        "| Layer | Backend | Op | Ranks | Size | Base P50 ms | Cand P50 ms | ΔP50 % | Base P95 ms | Cand P95 ms | ΔBW % | Status |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for row in cmp["rows"]:
        b = row.get("baseline") or {}
        c = row.get("candidate") or {}
        def pct(v):
            return "—" if v is None else f"{v:+.1f}%"
        lines.append(
            "| {layer} | {backend} | {op} | {ranks} | {size} | {bp50} | {cp50} | {dp50} | {bp95} | {cp95} | {dbw} | {status} |".format(
                layer=row["layer"],
                backend=row["backend"],
                op=row["op"],
                ranks=row["ranks"],
                size=_fmt_size(row["size_bytes"]),
                bp50=_fmt_num(b.get("p50_ms")),
                cp50=_fmt_num(c.get("p50_ms")),
                dp50=pct(row.get("delta_p50_ms_pct")),
                bp95=_fmt_num(b.get("p95_ms")),
                cp95=_fmt_num(c.get("p95_ms")),
                dbw=pct(row.get("delta_bandwidth_pct")),
                status=row["status"],
            )
        )
    invalid = [r for r in cmp["rows"] if r["status"] in ("baseline-invalid", "candidate-invalid", "both-invalid")]
    if invalid:
        lines += ["", "## Invalid rows (excluded from delta)", ""]
        for row in invalid:
            lines.append(
                f"- `{row['layer']}/{row['op']} ranks={row['ranks']} size={_fmt_size(row['size_bytes'])}`: "
                f"{row['status']} — {row.get('note', '')}"
            )
    return "\n".join(lines) + "\n"


def format_summary_markdown(report: Dict[str, Any]) -> str:
    meta = report.get("meta", {})
    lines = [
        f"# Collective benchmark — {meta.get('label', 'run')}",
        "",
        f"- commit: `{meta.get('commit')}` (dirty={meta.get('git_dirty')}), python {platform.python_version()}, {meta.get('platform')}",
        f"- xoscar: `{meta.get('xoscar_file')}`",
        f"- backend: {meta.get('backend')}, transport: {meta.get('transport')}, dtype: {meta.get('dtype')}, algorithm: {meta.get('algorithm')}",
        f"- env: {meta.get('env')}",
        "",
        "| Layer | Op | Ranks | Size | P50 ms | P95 ms | Bw GB/s | Slowest rank | Valid | Init ms |",
        "|---|---|---:|---:|---:|---:|---:|---:|---|---:|",
    ]
    for r in report.get("results", []):
        s = r["summary"]
        lines.append(
            "| {layer} | {op} | {ranks} | {size} | {p50} | {p95} | {bw} | {sr} | {valid} | {init} |".format(
                layer=r["layer"],
                op=r["op"],
                ranks=r["ranks"],
                size=_fmt_size(r["size_bytes"]),
                p50=_fmt_num(s.get("p50_ms")),
                p95=_fmt_num(s.get("p95_ms")),
                bw=_fmt_num(s.get("bandwidth_gbps"), 4),
                sr=s.get("slowest_rank"),
                valid=r.get("valid"),
                init=_fmt_num(r.get("total_init_ms", r.get("init_ms")), 2),
            )
        )
    if report.get("skipped"):
        lines += ["", "## Skipped", ""]
        seen = set()
        for s in report["skipped"]:
            req = s.get("requested_bytes")
            size_text = _fmt_size(int(req)) if req is not None else "all sizes"
            text = f"- `{s.get('layer')}/{s.get('op')} ranks={s.get('ranks')} size={size_text}`: {s.get('reason')}"
            if text not in seen:
                lines.append(text)
                seen.add(text)
    if report.get("errors"):
        lines += ["", "## Errors", ""]
        for e in report["errors"]:
            lines.append(f"- `{e.get('layer')} ranks={e.get('ranks')} rank={e.get('rank')}`: {e.get('error')}")
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--mode", choices=["sweep", "overlap", "all"], default="sweep")
    parser.add_argument("--ops", default=None, help=f"comma list, default all: {DEFAULT_OPS}")
    parser.add_argument("--ranks", default=None, help="comma list of world sizes")
    parser.add_argument("--sizes", default=None, help="comma list e.g. 16B,4KiB,64KiB,1MiB,16MiB,256MiB")
    parser.add_argument("--layers", "--layer", dest="layers", default=None, help="api,pg,native")
    parser.add_argument("--backend", choices=["gloo", "nccl"], default="gloo")
    parser.add_argument("--dtype", choices=["float32", "float64", "int32", "int64"], default="float32")
    parser.add_argument("--algorithm", choices=["ring", "bcube"], default="ring")
    parser.add_argument("--repeats", type=int, default=None)
    parser.add_argument("--warmup", type=int, default=None)
    parser.add_argument("--full", action="store_true", help="all ops/ranks/sizes with larger repeat counts")
    parser.add_argument("--json", default=None, help="write result JSON to this path")
    parser.add_argument("--output-dir", default=None, help="write results.json + summary.md here")
    parser.add_argument("--label", default=None, help="label stored in meta (e.g. baseline / candidate)")
    parser.add_argument("--timeout", type=float, default=None, help="per (layer, ranks) group timeout seconds")
    parser.add_argument("--compare-to", default=None, help="baseline JSON; print/write delta tables")
    parser.add_argument("--markdown", default=None, help="path for comparison markdown (with --compare-to)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--scatter-guard-budget-mb", type=float, default=768.0)
    parser.add_argument("--nccl-max-ranks", type=int, default=3)
    parser.add_argument("--nccl-max-bytes", type=int, default=16 * 1024 * 1024)
    parser.add_argument("--overlap-size", default="64KiB")
    parser.add_argument("--overlap-rounds", type=int, default=5)
    parser.add_argument("--overlap-delay-ms", type=float, default=300.0)
    parser.add_argument("--overlap-compute-iterations", type=int, default=1000000)
    parser.add_argument("--quiet", action="store_true")
    # internal worker flags
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--worker-layer", default=None, help=argparse.SUPPRESS)
    parser.add_argument("--plan", default=None, help=argparse.SUPPRESS)
    parser.add_argument("--rank", type=int, default=None, help=argparse.SUPPRESS)
    parser.add_argument("--port", type=int, default=None, help=argparse.SUPPRESS)
    parser.add_argument("--out", default=None, help=argparse.SUPPRESS)
    return parser


def build_plan(args: argparse.Namespace) -> Dict[str, Any]:
    if args.full:
        default_sizes, default_ranks = FULL_SIZES, FULL_RANKS
        default_repeats, default_warmup = 20, 3
        default_layers = "api,pg,native"
    else:
        default_sizes, default_ranks = FAST_SIZES, FAST_RANKS
        default_repeats, default_warmup = 8, 2
        default_layers = "api,pg,native"
    if args.backend == "nccl":
        if args.layers is None:
            default_layers = "pg,api"
        if args.sizes is None and not args.full:
            default_sizes = "16B,4KiB,64KiB,1MiB,16MiB"
        if args.ranks is None and not args.full:
            default_ranks = "2,3"
    ops = parse_csv(args.ops, str, DEFAULT_OPS)
    ranks = parse_csv(args.ranks, int, default_ranks)
    sizes = [parse_size(x) for x in parse_csv(args.sizes, str, default_sizes)]
    layers = parse_csv(args.layers, str, default_layers)
    for op in ops:
        if op not in OPS:
            raise SystemExit(f"unknown op {op!r}; choices: {', '.join(OPS)}")
    for layer in layers:
        if layer not in LAYERS:
            raise SystemExit(f"unknown layer {layer!r}; choices: {', '.join(LAYERS)}")
    repeats = args.repeats if args.repeats is not None else default_repeats
    warmup = args.warmup if args.warmup is not None else default_warmup
    timeout = args.timeout if args.timeout is not None else (600.0 if args.full else 240.0)
    return {
        "ops": ops,
        "ranks": ranks,
        "sizes": sizes,
        "layers": layers,
        "backend": args.backend,
        "dtype": args.dtype,
        "algorithm": args.algorithm,
        "repeats": int(repeats),
        "warmup": int(warmup),
        "mode": args.mode,
        "timeout": float(timeout),
        "device_id": 0,
        "scatter_guard_budget_mb": float(args.scatter_guard_budget_mb),
        "nccl_max_ranks": int(args.nccl_max_ranks),
        "nccl_max_bytes": int(args.nccl_max_bytes),
        "overlap_size_bytes": parse_size(args.overlap_size),
        "overlap_rounds": int(args.overlap_rounds),
        "overlap_delay_ms": float(args.overlap_delay_ms),
        "overlap_compute_iterations": int(args.overlap_compute_iterations),
        "seed": int(args.seed),
        "full": bool(args.full),
    }


def run_driver(args: argparse.Namespace) -> int:
    plan = build_plan(args)
    meta = _environment_meta(args.label, plan)
    # xoscar import is needed for meta and the run.
    results: List[Dict[str, Any]] = []
    skipped: List[Dict[str, Any]] = []
    errors: List[Dict[str, Any]] = []
    groups: List[Dict[str, Any]] = []

    env_extra: Dict[str, str] = {}
    if plan["backend"] == "nccl":
        # Single physical GPU emulation recipe (see notes/gpu-env.md).
        if os.environ.get("NCCL_MULTI_RANK_GPU_ENABLE") == "1":
            env_extra["NCCL_MULTI_RANK_GPU_ENABLE"] = "1"
            env_extra.setdefault("CUDA_VISIBLE_DEVICES", "0")

    for layer in plan["layers"]:
        for ranks in plan["ranks"]:
            if plan["mode"] == "overlap" and (layer == "api" or plan["backend"] != "gloo"):
                skipped.append(
                    {
                        "layer": layer,
                        "backend": plan["backend"],
                        "op": "*",
                        "requested_bytes": None,
                        "ranks": ranks,
                        "reason": (
                            "overlap mode is implemented for Gloo pg/native layers only; "
                            "api event-loop response is covered by the T11 tests"
                        ),
                    }
                )
                continue
            if layer == "native" and plan["backend"] == "nccl":
                skipped.append(
                    {
                        "layer": layer,
                        "backend": plan["backend"],
                        "op": "*",
                        "requested_bytes": None,
                        "ranks": ranks,
                        "reason": "native NCCL layer is not benchmarked; use pg/api",
                    }
                )
                continue
            if plan["backend"] == "nccl" and ranks > plan["nccl_max_ranks"]:
                skipped.append(
                    {
                        "layer": layer,
                        "backend": plan["backend"],
                        "op": "*",
                        "requested_bytes": None,
                        "ranks": ranks,
                        "reason": (
                            f"NCCL single-GPU emulation budget verified up to {plan['nccl_max_ranks']} ranks; "
                            f"ranks={ranks} skipped (raise --nccl-max-ranks to override)"
                        ),
                    }
                )
                continue
            if plan["backend"] == "nccl" and not (meta.get("cupy_version") and meta.get("nccl_version")):
                skipped.append(
                    {
                        "layer": layer,
                        "backend": plan["backend"],
                        "op": "*",
                        "requested_bytes": None,
                        "ranks": ranks,
                        "reason": f"NCCL unavailable: cupy={meta.get('cupy_version')} nccl={meta.get('nccl_version')}",
                    }
                )
                continue
            if not args.quiet:
                print(
                    f"[run] layer={layer} backend={plan['backend']} ranks={ranks} "
                    f"ops={','.join(plan['ops'])} sizes={plan['sizes']}",
                    flush=True,
                )
            try:
                r, s, e, aux = run_group(
                    plan,
                    layer,
                    ranks,
                    timeout=float(plan["timeout"]),
                    env_extra=env_extra or None,
                    verbose=not args.quiet,
                )
            except Exception:
                errors.append(
                    {
                        "layer": layer,
                        "ranks": ranks,
                        "rank": None,
                        "error": traceback.format_exc(),
                    }
                )
                continue
            results.extend(r)
            skipped.extend(s)
            errors.extend(e)
            if aux:
                groups.append(aux)

    # merge group-level overlap/aux into meta
    aux_entries = [g for g in groups if g.get("aux")]
    meta["groups"] = groups
    meta["overlap"] = [g["aux"]["overlap"] for g in aux_entries if "overlap" in g.get("aux", {})]
    ping = [g["aux"].get("actor_ping_ms") for g in aux_entries if g["aux"].get("actor_ping_ms")]
    if ping:
        meta["actor_ping_ms"] = ping

    # merge repeated (layer,ranks) groups if any: one group per pair.
    report = {
        "schema": SCHEMA,
        "meta": meta,
        "results": results,
        "skipped": skipped,
        "errors": errors,
    }

    # Compare against baseline, if requested.
    if args.compare_to:
        baseline = load_report(args.compare_to)
        cmp = compare_reports(baseline, report)
        cmp_path = None
        if args.markdown:
            Path(args.markdown).parent.mkdir(parents=True, exist_ok=True)
            Path(args.markdown).write_text(format_comparison_markdown(cmp), encoding="utf-8")
            cmp_path = args.markdown
        if args.json:
            # also write a side-by-side companion next to the run JSON
            cpath = str(Path(args.json).with_suffix(".compare.json"))
            Path(cpath).parent.mkdir(parents=True, exist_ok=True)
            Path(cpath).write_text(json.dumps(cmp, indent=2), encoding="utf-8")
            cmp_path = cmp_path or cpath
        if not args.quiet:
            print(format_comparison_markdown(cmp))
        report["comparison"] = {
            "baseline": args.compare_to,
            "status_counts": cmp["status_counts"],
            "markdown": cmp_path,
        }
        # store full comparison JSON under a compact key
        report["comparison"]["rows"] = cmp["rows"]

    # Output paths
    json_path = args.json
    if args.output_dir:
        outdir = Path(args.output_dir)
        outdir.mkdir(parents=True, exist_ok=True)
        if json_path is None:
            json_path = outdir / "results.json"
        (outdir / "summary.md").write_text(format_summary_markdown(report), encoding="utf-8")
        (outdir / "raw_results.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    if json_path:
        Path(json_path).parent.mkdir(parents=True, exist_ok=True)
        Path(json_path).write_text(json.dumps(report, indent=2), encoding="utf-8")
        if not args.quiet:
            print(f"[saved] {json_path}")
    if args.output_dir:
        with contextlib.suppress(Exception):
            # do not duplicate huge raw results in summary; summary.md already written
            pass

    if not args.quiet:
        print(format_summary_markdown(report))
    return 0 if not errors else 2


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.worker:
        return worker_main(args)
    return run_driver(args)


if __name__ == "__main__":
    sys.exit(main())
