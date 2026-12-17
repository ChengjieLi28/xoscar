#!/usr/bin/env python3
# Copyright 2026 XProbe Inc.
# Licensed under the Apache License, Version 2.0.
"""Profiler evidence for the NCCL collective fixes (T06, T09, T12, T14).

Runs NCCL collectives through ``ProcessGroupNCCL`` on a multi-rank process group
(2 ranks on the single physical GPU via ``NCCL_MULTI_RANK_GPU_ENABLE=1``) and
records:

* ``torch.profiler`` CUDA/CPU events (when torch with CUDA is importable):
  kernels, ``Memcpy DtoH``, ``cudaDeviceSynchronize``/``cudaStreamSynchronize``;
  suspicious events are classified for T06 (broadcast must not compare/any/
  D2H-sync), T09 (no concatenate), T12 (no per-call device sync) and T14
  (alltoall native binding vs grouped path);
* runtime spies independent of torch: ``cupy.concatenate`` calls,
  ``cupy.cuda.nccl.groupStart/groupEnd`` calls and ``NcclCommunicator.allToAll``
  calls;
* a per-op allocation probe: CuPy pool total/used delta after one call
  (T09: non-root scatter must not allocate a P*N concatenation buffer);
* correctness verification of the profiled op (outside the timed region).

Typical WSL invocation (torch lives in the vllm venv; CuPy/NCCL in xoscar-wsl)::

    export NCCL_MULTI_RANK_GPU_ENABLE=1 CUDA_VISIBLE_DEVICES=0 TMPDIR=/mnt/d/tmp
    export LD_LIBRARY_PATH=/mnt/d/venvs/xoscar-wsl/lib/python3.12/site-packages/nvidia/nccl/lib:$LD_LIBRARY_PATH
    PYTHONPATH=$PWD/python:/mnt/d/venvs/xoscar-wsl/lib/python3.12/site-packages \\
      /home/lichengjie/venv-vllm035/bin/python python/benchmarks/profile_collective.py \\
      --ops broadcast,scatter,alltoall,allreduce --ranks 2 --size 4MiB \\
      --json results/profile-baseline.json --trace-dir results/profile-traces

If torch is not importable the script still runs the spies + allocation probe
and records ``profiler.available=false`` with the reason (the JSON states this
explicitly; no profiler claims are made without a trace).

Baseline expectations (08f5771): broadcast shows ``cupy_not_equal`` /
``cupy_cub_any_*`` / ``Memcpy DtoH`` / extra synchronize; scatter calls
``cupy.concatenate`` and allocates ~P*N extra bytes on non-root ranks; alltoall
uses the grouped send/recv path.  Candidate expectations: none of those, and
alltoall uses native ``allToAll`` when the CuPy/NCCL binding exposes it (or the
grouped path with balanced groupStart/groupEnd as the documented fallback).
"""

from __future__ import annotations

import argparse
import contextlib
import datetime
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import tempfile
import time
import traceback
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import benchmark_collective as bc  # noqa: E402

PROFILE_SCHEMA = "xoscar-collective-profile/v1"

SPY: Dict[str, Any] = {}


def install_spies() -> None:
    """Patch CuPy/NCCL entry points *before* xoscar imports the process group."""
    SPY.update(
        {
            "concatenate_calls": 0,
            "group_start_calls": 0,
            "group_end_calls": 0,
            "native_alltoall_calls": 0,
            "native_alltoall_capable": None,
            "errors": [],
        }
    )
    try:
        import cupy as cp

        original_concatenate = cp.concatenate

        def counted_concatenate(*args, **kwargs):
            SPY["concatenate_calls"] += 1
            return original_concatenate(*args, **kwargs)

        cp.concatenate = counted_concatenate
    except Exception as exc:  # pragma: no cover
        SPY["errors"].append(f"cupy.concatenate spy: {exc!r}")
    try:
        from cupy.cuda import nccl

        SPY["native_alltoall_capable"] = hasattr(nccl.NcclCommunicator, "allToAll")
        original_start = nccl.groupStart
        original_end = nccl.groupEnd

        def counted_start(*args, **kwargs):
            SPY["group_start_calls"] += 1
            return original_start(*args, **kwargs)

        def counted_end(*args, **kwargs):
            SPY["group_end_calls"] += 1
            return original_end(*args, **kwargs)

        nccl.groupStart = counted_start
        nccl.groupEnd = counted_end
        if SPY["native_alltoall_capable"]:
            try:
                original_alltoall = nccl.NcclCommunicator.allToAll

                def counted_alltoall(self, *args, **kwargs):
                    SPY["native_alltoall_calls"] += 1
                    return original_alltoall(self, *args, **kwargs)

                nccl.NcclCommunicator.allToAll = counted_alltoall
            except Exception as exc:  # pybind types may be immutable
                SPY["errors"].append(f"NcclCommunicator.allToAll spy: {exc!r}")
    except Exception as exc:  # pragma: no cover
        SPY["errors"].append(f"cupy.cuda.nccl spy: {exc!r}")


def read_spies() -> Dict[str, Any]:
    return {k: v for k, v in SPY.items() if k != "errors"} | {"errors": list(SPY.get("errors", []))}


def _delta(before: Dict[str, Any], after: Dict[str, Any], key: str) -> int:
    return int((after or {}).get(key, 0) - (before or {}).get(key, 0))


def probe_torch() -> Dict[str, Any]:
    info: Dict[str, Any] = {"available": False, "version": None, "cuda": False, "error": None}
    try:
        import torch

        info["available"] = True
        info["version"] = torch.__version__
        info["cuda"] = bool(torch.cuda.is_available())
        if info["cuda"]:
            info["cuda_version"] = getattr(torch.version, "cuda", None)
            info["device_name"] = torch.cuda.get_device_name(0)
    except Exception as exc:
        info["error"] = repr(exc)
    return info


_COMPARE_RE = re.compile(
    r"(?i)(not_equal|cupy_equal|__eq__|cupy_.*any|cub.*any|any_pass|compare)"
)
_D2H_RE = re.compile(r"(?i)(memcpy dtoh|dtoh|memcpy.*device.*host|cudaMemcpy(?!Async|Within))")
_SYNC_RE = re.compile(
    r"(?i)(cudaDeviceSynchronize|cudaStreamSynchronize|cudaEventSynchronize|"
    r"cudaStreamWaitEvent|cudaDeviceReset)"
)
_KERNEL_RE = re.compile(r"(?i)(cupy_|nccl|kernel|reduce|elementwise|memcpy|copy|fill|convert)")


def _classify_events(events: List[Dict[str, Any]]) -> Dict[str, Any]:
    compare = []
    d2h = []
    sync = []
    kernels = []
    for event in events:
        name = str(event.get("name", ""))
        count = int(event.get("count", 1) or 1)
        entry = {"name": name, "count": count}
        if _COMPARE_RE.search(name):
            compare.append(entry)
        if _D2H_RE.search(name):
            d2h.append(entry)
        if _SYNC_RE.search(name):
            sync.append(entry)
        if _KERNEL_RE.search(name):
            kernels.append(entry)
    return {
        "compare_any": compare,
        "d2h": d2h,
        "sync": sync,
        "kernels": kernels,
        "compare_any_count": sum(e["count"] for e in compare),
        "d2h_count": sum(e["count"] for e in d2h),
        "sync_count": sum(e["count"] for e in sync),
        "kernel_count": sum(e["count"] for e in kernels),
    }


def profiled_calls(
    call,
    op: str,
    case,
    repeats: int,
    torch_info: Dict[str, Any],
    trace_path: Optional[str],
) -> Dict[str, Any]:
    """Run ``repeats`` calls under torch.profiler (or plain, if unavailable)."""
    cp = None
    try:
        import cupy as cp  # type: ignore
    except Exception:
        pass
    if not (torch_info.get("available") and torch_info.get("cuda")):
        for _ in range(repeats):
            call(op, case)
        if cp is not None:
            cp.cuda.Stream.null.synchronize()
        return {
            "available": False,
            "reason": torch_info.get("error") or "torch with CUDA not available",
            "events": [],
            "classification": None,
            "trace_path": None,
        }
    import torch
    from torch.profiler import ProfilerActivity, profile

    with profile(
        activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
        record_shapes=False,
        profile_memory=False,
    ) as prof:
        for _ in range(repeats):
            call(op, case)
        # One final synchronize after the whole loop (needed so CUPTI completes;
        # not a per-iteration sync).  It shows up as 1-2 sync events in the
        # trace and is accounted for when interpreting T12.
        if cp is not None:
            cp.cuda.Stream.null.synchronize()
        else:  # pragma: no cover
            torch.cuda.synchronize()
    events: List[Dict[str, Any]] = []
    for evt in prof.key_averages():
        self_cuda = getattr(evt, "self_cuda_time_total", None)
        self_cpu = getattr(evt, "self_cpu_time_total", None)
        events.append(
            {
                "name": str(evt.key),
                "count": int(getattr(evt, "count", 1) or 1),
                "self_cuda_time_us": float(self_cuda) if self_cuda is not None else None,
                "self_cpu_time_us": float(self_cpu) if self_cpu is not None else None,
            }
        )
    events.sort(key=lambda e: (e["self_cuda_time_us"] or 0.0), reverse=True)
    trace_saved = None
    trace_bytes = None
    if trace_path:
        try:
            Path(trace_path).parent.mkdir(parents=True, exist_ok=True)
            prof.export_chrome_trace(trace_path)
            trace_saved = trace_path
            trace_bytes = os.path.getsize(trace_path)
        except Exception:
            trace_saved = None
    return {
        "available": True,
        "events": events,
        "classification": _classify_events(events),
        "trace_path": trace_saved,
        "trace_bytes": trace_bytes,
        "final_sync_note": (
            "the profiled loop ends with one extra cupy.cuda.Stream.null.synchronize(); "
            "a clean implementation should show only that final sync (1-2 events), "
            "no DtoH copy and no compare/any kernel"
        ),
    }


def worker_main(args: argparse.Namespace) -> int:
    outdir = Path(args.out)
    outdir.mkdir(parents=True, exist_ok=True)
    out_path = outdir / f"rank-{args.rank}.json"
    # Install spies BEFORE importing xoscar.collective.process_group.
    install_spies()
    try:
        os.environ["COLLECTIVE_MASTER_IP"] = "127.0.0.1"
        os.environ["COLLECTIVE_MASTER_PORT"] = str(args.port)
        os.environ.setdefault("NCCL_MULTI_RANK_GPU_ENABLE", "1")
        os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
        import cupy as cp

        from xoscar.collective.process_group import ProcessGroupNCCL
        from xoscar.collective import xoscar_pygloo as xp

        torch_info = probe_torch()
        t0 = time.perf_counter()
        pg = ProcessGroupNCCL("127.0.0.1", args.rank, 0, args.world, group_name="default")
        init_ms = (time.perf_counter() - t0) * 1000.0
        call = bc.make_pg_callable(pg, "ring", "nccl")
        ops = [x.strip() for x in args.ops.split(",") if x.strip()]
        reports = []
        for op in ops:
            case = bc.build_case(op, args.size_bytes, args.rank, args.world, "float32", "nccl")
            for _ in range(args.warmup):
                call(op, case)
            cp.cuda.Stream.null.synchronize()

            # --- allocation probe (T09): pool growth for one additional call ---
            cp.get_default_memory_pool().free_all_blocks()
            cp.cuda.Stream.null.synchronize()
            mem_before = bc._gpu_mem()
            spies_before = read_spies()
            call(op, case)
            cp.cuda.Stream.null.synchronize()
            mem_after = bc._gpu_mem()
            spies_after = read_spies()
            verify = bc.verify_case(case)

            trace_path = None
            if args.trace_dir:
                trace_path = os.path.join(
                    args.trace_dir, f"{args.label}-{op}-w{args.world}-rank{args.rank}.json"
                )
            prof = profiled_calls(
                call, op, case, int(args.repeats), torch_info, trace_path
            )

            reports.append(
                {
                    "op": op,
                    "rank": args.rank,
                    "size_bytes": int(case.size_bytes),
                    "count": int(case.count),
                    "aggregate_input_bytes": int(case.aggregate_input_bytes),
                    "verification": {
                        "correct": verify["correct"],
                        "payload_correct": verify["payload_correct"],
                        "guard_intact": verify["guard_intact"],
                        "valid": verify["valid"],
                        "detail": verify["detail"],
                    },
                    "allocation_probe": {
                        "pool_used_before_bytes": (mem_before or {}).get("pool_used_bytes"),
                        "pool_used_after_bytes": (mem_after or {}).get("pool_used_bytes"),
                        "pool_total_before_bytes": (mem_before or {}).get("pool_total_bytes"),
                        "pool_total_after_bytes": (mem_after or {}).get("pool_total_bytes"),
                        "pool_used_delta_bytes": _delta(mem_before, mem_after, "pool_used_bytes"),
                        "pool_total_delta_bytes": _delta(mem_before, mem_after, "pool_total_bytes"),
                        "device_used_delta_bytes": _delta(mem_before, mem_after, "device_used_bytes"),
                        "note": "one call after free_all_blocks(); baseline non-root scatter concatenates a P*N buffer",
                    },
                    "spies": {
                        "concatenate_calls": int(
                            spies_after["concatenate_calls"] - spies_before["concatenate_calls"]
                        ),
                        "group_start_calls": int(
                            spies_after["group_start_calls"] - spies_before["group_start_calls"]
                        ),
                        "group_end_calls": int(
                            spies_after["group_end_calls"] - spies_before["group_end_calls"]
                        ),
                        "native_alltoall_calls": int(
                            spies_after["native_alltoall_calls"]
                            - spies_before["native_alltoall_calls"]
                        ),
                        "native_alltoall_capable": spies_after.get("native_alltoall_capable"),
                        "errors": spies_after.get("errors", []),
                    },
                    "profiler": prof,
                }
            )
            del case
            cp.get_default_memory_pool().free_all_blocks()
        close_fn = getattr(pg, "close", None)
        if close_fn is not None:
            with contextlib.suppress(Exception):
                close_fn()
        payload = {
            "rank": args.rank,
            "world": args.world,
            "layer": args.layer,
            "backend": "nccl",
            "init_ms": init_ms,
            "torch": torch_info,
            "cupy_version": getattr(cp, "__version__", None),
            "nccl_version": int(cp.cuda.nccl.get_version()),
            "reports": reports,
        }
        out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return 0
    except BaseException:
        tb = traceback.format_exc()
        out_path.write_text(
            json.dumps({"rank": args.rank, "fatal": tb}, indent=2), encoding="utf-8"
        )
        traceback.print_exc()
        return 1


def _merge(rank_payloads: List[Dict[str, Any]], world: int) -> List[Dict[str, Any]]:
    by_op: Dict[str, List[Dict[str, Any]]] = {}
    for payload in rank_payloads:
        for report in payload.get("reports", []):
            by_op.setdefault(report["op"], []).append(report)
    result = []
    for op, reports in by_op.items():
        reports = sorted(reports, key=lambda r: r["rank"])
        sizes = {r["size_bytes"] for r in reports}
        checks = {}
        for r in reports:
            prof = r["profiler"]
            cls = prof.get("classification") or {}
            checks.setdefault("concatenate_calls", []).append(r["spies"]["concatenate_calls"])
            checks.setdefault("group_start_calls", []).append(r["spies"]["group_start_calls"])
            checks.setdefault("group_end_calls", []).append(r["spies"]["group_end_calls"])
            checks.setdefault("native_alltoall_calls", []).append(r["spies"]["native_alltoall_calls"])
            checks.setdefault("pool_total_delta_bytes", []).append(
                r["allocation_probe"]["pool_total_delta_bytes"]
            )
            checks.setdefault("pool_used_delta_bytes", []).append(
                r["allocation_probe"]["pool_used_delta_bytes"]
            )
            checks.setdefault("compare_any_count", []).append(cls.get("compare_any_count", 0))
            checks.setdefault("d2h_count", []).append(cls.get("d2h_count", 0))
            checks.setdefault("sync_count", []).append(cls.get("sync_count", 0))
            checks.setdefault("correct", []).append(r["verification"]["correct"])
        prof_available = any(r["profiler"].get("available") for r in reports)
        flags = {}
        if op == "broadcast":
            flags["t06_no_compare_any"] = max(checks.get("compare_any_count", [0])) == 0
            flags["t06_no_d2h"] = max(checks.get("d2h_count", [0])) == 0
        if op == "scatter":
            flags["t09_no_concatenate"] = max(checks.get("concatenate_calls", [0])) == 0
            nonroot = [
                r for r in reports if r["rank"] != 0
            ]
            flags["t09_nonroot_pool_total_delta_bytes"] = max(
                [r["allocation_probe"]["pool_total_delta_bytes"] for r in nonroot] or [0]
            )
        if op == "alltoall":
            flags["t14_native_alltoall_capable"] = bool(
                reports[0]["spies"].get("native_alltoall_capable")
            )
            flags["t14_native_alltoall_calls"] = sum(checks.get("native_alltoall_calls", [0]))
            flags["t14_group_start_calls"] = sum(checks.get("group_start_calls", [0]))
            flags["t14_group_end_calls"] = sum(checks.get("group_end_calls", [0]))
            flags["t14_path"] = (
                "native"
                if flags["t14_native_alltoall_calls"] > 0
                else "grouped"
                if flags["t14_group_start_calls"] > 0
                else "unknown/uninstrumented"
            )
        if prof_available:
            flags["t12_sync_count_max"] = max(checks.get("sync_count", [0]))
            flags["t12_d2h_count_max"] = max(checks.get("d2h_count", [0]))
            flags["t12_no_extra_sync_or_d2h"] = (
                flags["t12_sync_count_max"] <= 2 and flags["t12_d2h_count_max"] == 0
            )
        result.append(
            {
                "op": op,
                "world": world,
                "size_bytes": next(iter(sizes)) if sizes else None,
                "per_rank": reports,
                "summary": {
                    "spies": {
                        k: v
                        for k, v in checks.items()
                        if k
                        in (
                            "concatenate_calls",
                            "group_start_calls",
                            "group_end_calls",
                            "native_alltoall_calls",
                            "pool_total_delta_bytes",
                            "pool_used_delta_bytes",
                            "compare_any_count",
                            "d2h_count",
                            "sync_count",
                        )
                    },
                    "correct_all": all(checks.get("correct", [])),
                    "profiler_available": prof_available,
                    "profiler_flag_note": (
                        "profiler flags are only meaningful when profiler_available is true; "
                        "t12 allows the one deliberate final synchronize (<=2 events)"
                    ),
                    "flags": flags,
                },
            }
        )
    return result


def _check_prereqs() -> Optional[str]:
    try:
        import cupy as cp
    except Exception as exc:
        return f"CuPy not importable in this interpreter: {exc!r}"
    try:
        count = int(cp.cuda.runtime.getDeviceCount())
    except Exception as exc:
        return f"CUDA unavailable: {exc!r}"
    if count < 1:
        return "no GPU visible"
    try:
        from cupy.cuda import nccl

        if not hasattr(nccl, "NcclCommunicator"):
            return "cupy.cuda.nccl.NcclCommunicator missing"
    except Exception as exc:
        return f"NCCL not importable via cupy.cuda.nccl: {exc!r}"
    return None


def run_parent(args: argparse.Namespace) -> int:
    reason = _check_prereqs()
    meta = {
        "schema": PROFILE_SCHEMA,
        "label": args.label,
        "created_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "argv": sys.argv,
        "python": sys.version,
        "python_executable": sys.executable,
        "platform": platform.platform(),
        "ops": [x.strip() for x in args.ops.split(",") if x.strip()],
        "ranks": args.ranks,
        "size_bytes": args.size_bytes,
        "repeats": args.repeats,
        "layer": args.layer,
        "env": {
            k: os.environ.get(k)
            for k in (
                "NCCL_MULTI_RANK_GPU_ENABLE",
                "CUDA_VISIBLE_DEVICES",
                "LD_LIBRARY_PATH",
                "NCCL_DEBUG",
            )
        },
    }
    meta.update(bc._package_info())
    if reason is not None:
        report = {
            "schema": PROFILE_SCHEMA,
            "meta": {**meta, "skipped": True, "skip_reason": reason},
            "results": [],
            "skipped": True,
            "reason": reason,
        }
        if args.json:
            Path(args.json).parent.mkdir(parents=True, exist_ok=True)
            Path(args.json).write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"[profile] skipped: {reason}")
        return 0
    if args.layer != "pg":
        print(
            "[profile] note: only the pg layer is profiled; the api layer routes through "
            "the same ProcessGroupNCCL data path after T10",
            file=sys.stderr,
        )
    workdir = Path(tempfile.mkdtemp(prefix="xoscar-profile-"))
    outdir = workdir / "out"
    outdir.mkdir()
    port = bc.find_free_port()
    env = dict(os.environ)
    env.setdefault("NCCL_MULTI_RANK_GPU_ENABLE", "1")
    env.setdefault("CUDA_VISIBLE_DEVICES", "0")
    env.setdefault("PYTHONUNBUFFERED", "1")
    script_dir = os.path.dirname(os.path.abspath(__file__))
    env["PYTHONPATH"] = (
        script_dir + os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else script_dir
    )
    procs = []
    handles = []
    timed_out = False
    try:
        for rank in range(args.ranks):
            log_path = workdir / f"rank-{rank}.log"
            handle = open(log_path, "w", encoding="utf-8", errors="replace")
            handles.append(handle)
            cmd = [
                sys.executable,
                os.path.abspath(__file__),
                "--worker",
                "--rank",
                str(rank),
                "--port",
                str(port),
                "--world",
                str(args.ranks),
                "--ops",
                args.ops,
                "--size-bytes",
                str(args.size_bytes),
                "--repeats",
                str(args.repeats),
                "--warmup",
                str(args.warmup),
                "--layer",
                args.layer,
                "--out",
                str(outdir),
                "--label",
                args.label,
                "--trace-dir",
                args.trace_dir or "",
            ]
            procs.append(
                (rank, subprocess.Popen(cmd, env=env, stdout=handle, stderr=subprocess.STDOUT), log_path)
            )
        deadline = time.monotonic() + args.timeout
        for _, proc, _ in procs:
            try:
                proc.wait(timeout=max(0.0, deadline - time.monotonic()))
            except subprocess.TimeoutExpired:
                timed_out = True
                break
    finally:
        for _, proc, _ in procs:
            if proc.poll() is None:
                with contextlib.suppress(Exception):
                    proc.kill()
                with contextlib.suppress(Exception):
                    proc.wait(timeout=10)
        for handle in handles:
            with contextlib.suppress(Exception):
                handle.close()
    payloads = []
    logs = {}
    for rank, proc, log_path in procs:
        p = outdir / f"rank-{rank}.json"
        logs[rank] = (
            "\n".join(log_path.read_text(encoding="utf-8", errors="replace").splitlines()[-30:])
            if log_path.exists()
            else ""
        )
        if p.exists():
            data = json.loads(p.read_text(encoding="utf-8"))
            if "fatal" not in data:
                payloads.append(data)
            else:
                logs[rank] = data["fatal"] + "\n" + logs.get(rank, "")
    report = {
        "schema": PROFILE_SCHEMA,
        "meta": {
            **meta,
            "skipped": False,
            "torch": payloads[0].get("torch") if payloads else None,
            "gpu_note": (
                "multi-rank NCCL on one physical GPU via NCCL_MULTI_RANK_GPU_ENABLE=1; "
                "emulated topology, not multi-GPU"
            ),
        },
        "results": _merge(payloads, args.ranks) if len(payloads) == args.ranks else [],
        "errors": [] if len(payloads) == args.ranks else [
            {"timed_out": timed_out, "exitcodes": [p.returncode for _, p, _ in procs], "logs": logs}
        ],
    }
    if report["errors"]:
        report["logs"] = logs
    if args.json:
        Path(args.json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json).write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"[profile] saved {args.json}")
    # Concise stdout summary
    for entry in report["results"]:
        s = entry["summary"]
        flags = s["flags"]
        print(
            f"[profile] op={entry['op']} world={entry['world']} size={entry['size_bytes']} "
            f"correct={s['correct_all']} profiler={s['profiler_available']} "
            f"flags={flags} spies={s['spies']}"
        )
    if report["errors"]:
        print(f"[profile] errors: {report['errors']}", file=sys.stderr)
        for rank, log in logs.items():
            if log:
                print(f"--- rank {rank} ---\n{log}", file=sys.stderr)
        return 2
    shutil.rmtree(workdir, ignore_errors=True)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--ops", default="broadcast,scatter,alltoall,allreduce")
    parser.add_argument("--ranks", type=int, default=2)
    parser.add_argument("--size", default="4MiB")
    parser.add_argument("--layer", default="pg", choices=["pg"])
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--label", default="run")
    parser.add_argument("--json", default=None)
    parser.add_argument("--trace-dir", default=None)
    parser.add_argument("--timeout", type=float, default=300.0)
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--rank", type=int, default=None, help=argparse.SUPPRESS)
    parser.add_argument("--port", type=int, default=None, help=argparse.SUPPRESS)
    parser.add_argument("--world", type=int, default=None, help=argparse.SUPPRESS)
    parser.add_argument("--size-bytes", type=int, default=None, help=argparse.SUPPRESS)
    parser.add_argument("--out", default=None, help=argparse.SUPPRESS)
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.size_bytes is None:
        args.size_bytes = bc.parse_size(args.size)
    if args.worker:
        return worker_main(args)
    return run_parent(args)


if __name__ == "__main__":
    sys.exit(main())
