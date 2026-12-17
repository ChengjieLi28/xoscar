#!/usr/bin/env python3
# Copyright 2026 XProbe Inc.
# Licensed under the Apache License, Version 2.0.
"""Runnable xoscar collective-communication examples.

Gloo demo (default, works on Windows/libuv and Linux/TCP)::

    python python/examples/collective_demo.py

It starts a 3-process actor pool, initialises the default process group, runs a
default-group ``allreduce`` and ``broadcast``, creates a 2-rank subgroup
(``[0, 2]``) and runs ``allreduce`` / non-zero-root ``broadcast`` on it, then
tears the session down with ``destroy_process_group`` when the build exposes it
(T15).  Every rank prints its verified results.

NCCL stream/event demo (Linux + CuPy + NCCL; single GPU with the
multi-rank-on-one-GPU recipe)::

    NCCL_MULTI_RANK_GPU_ENABLE=1 CUDA_VISIBLE_DEVICES=0 \\
    LD_LIBRARY_PATH=/path/to/nvidia/nccl/lib:$LD_LIBRARY_PATH \\
    python python/examples/collective_demo.py --backend nccl

This shows a non-blocking CUDA stream, a CUDA event establishing completion
before the host reads results, and a broadcast on the same stream.

Notes
-----
* Public ``init_process_group(rank, world_size, backend="gloo", device_id=None)``
  creates a ``RankActor`` in the current actor-pool process; the worker actor
  sets ``COLLECTIVE_RANK_ADDRESS`` to its own address first (the handler also
  does this on fixed builds).
* ``destroy_process_group`` is a T15 addition; on baseline builds the demo
  reports that it is unavailable and relies on actor/pool teardown instead.
* Subgroup roots are **group-local** ranks (0..group_size-1); the full-member
  group returns the default group handle, non-members get ``None``.
"""

from __future__ import annotations

import argparse
import asyncio
import os
import socket
import sys
from typing import Any, Dict, Optional

import numpy as np

from xoscar import Actor, create_actor_pool, get_pool_config
from xoscar.collective import (
    allreduce,
    broadcast,
    init_process_group,
    new_group,
)
from xoscar.collective.common import RANK_ADDRESS_ENV_KEY
from xoscar.context import get_context


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _destroy_available():
    from xoscar.collective import core

    fn = getattr(core, "destroy_process_group", None)
    if fn is None:
        try:
            from xoscar.collective import destroy_process_group as fn  # type: ignore
        except Exception:
            fn = None
    return fn


class GlooDemoActor(Actor):
    def __init__(self, rank: int, world: int, *args, **kwargs):
        self._rank = rank
        self._world = world

    async def init(self):
        os.environ[RANK_ADDRESS_ENV_KEY] = self.address
        await init_process_group(self._rank, self._world, "gloo")

    async def demo(self) -> Dict[str, Any]:
        report: Dict[str, Any] = {"rank": self._rank, "checks": {}}

        # --- default group: allreduce -------------------------------------
        send = np.array([self._rank + 1, self._rank + 10], dtype=np.int32)
        recv = np.zeros_like(send)
        await allreduce(send, recv, group_name="default")
        expected = np.array([sum(range(1, self._world + 1)), sum(range(10, 10 + self._world))], dtype=np.int32)
        np.testing.assert_array_equal(recv, expected)
        report["checks"]["default_allreduce"] = recv.tolist()

        # --- default group: broadcast (root is a group-local rank) --------
        bsend = np.array([7, 8, 9], dtype=np.int32) if self._rank == 0 else np.zeros(3, dtype=np.int32)
        brecv = np.zeros(3, dtype=np.int32)
        await broadcast(bsend, brecv, root=0, group_name="default")
        np.testing.assert_array_equal(brecv, np.array([7, 8, 9], dtype=np.int32))
        report["checks"]["default_broadcast"] = brecv.tolist()

        # --- 2-rank subgroup [0, 2]; rank 1 is not a member ----------------
        subgroup = await new_group([0, 2])
        report["subgroup_name"] = subgroup
        if subgroup is not None:
            group_rank = 0 if self._rank == 0 else 1
            ssend = np.array([group_rank + 1, group_rank + 100], dtype=np.int32)
            srecv = np.zeros_like(ssend)
            await allreduce(ssend, srecv, group_name=subgroup)
            np.testing.assert_array_equal(srecv, np.array([3, 201], dtype=np.int32))
            report["checks"]["subgroup_allreduce"] = srecv.tolist()

            # root=1 is group-local -> global rank 2 sends; global rank 0 receives.
            gsend = np.array([42, 43], dtype=np.int32) if group_rank == 1 else np.zeros(2, dtype=np.int32)
            grecv = np.zeros(2, dtype=np.int32)
            await broadcast(gsend, grecv, root=1, group_name=subgroup)
            np.testing.assert_array_equal(grecv, np.array([42, 43], dtype=np.int32))
            report["checks"]["subgroup_nonzero_root_broadcast"] = grecv.tolist()
        else:
            # Non-member must not call collectives on the subgroup.
            report["checks"]["subgroup_member"] = False

        return report

    async def teardown(self) -> bool:
        destroy = _destroy_available()
        if destroy is None:
            return False
        await destroy()
        return True


async def gloo_demo() -> int:
    world = 3
    port = _free_port()
    envs = [
        {
            "COLLECTIVE_MASTER_IP": "127.0.0.1",
            "COLLECTIVE_MASTER_PORT": str(port),
        }
        for _ in range(world)
    ]
    pool = await create_actor_pool("127.0.0.1", n_process=world, envs=envs)
    try:
        config = (await get_pool_config(pool.external_address)).as_dict()
        addrs = list(config["mapping"].keys())
        addrs.remove(pool.external_address)
        ctx = get_context()
        actors = [
            await ctx.create_actor(GlooDemoActor, rank, world, address=addrs[rank])
            for rank in range(world)
        ]
        await asyncio.gather(*[actor.init() for actor in actors])
        reports = await asyncio.gather(*[actor.demo() for actor in actors])
        for report in reports:
            print(f"[rank {report['rank']}] {report['checks']}")
        print("Gloo demo OK: default group, subgroup [0,2], non-zero root broadcast.")

        destroyed = await asyncio.gather(*[actor.teardown() for actor in actors])
        if any(destroyed):
            # T15: full teardown; all ranks call it from their own process so
            # COLLECTIVE_RANK_ADDRESS resolves the local RankActor.
            print("destroy_process_group() completed on all ranks.")
        else:
            print(
                "destroy_process_group() is not available in this build "
                "(T15 not merged); actor/pool teardown releases resources."
            )
        return 0
    finally:
        await pool.stop()


class NcclDemoActor(Actor):
    def __init__(self, rank: int, world: int, *args, **kwargs):
        self._rank = rank
        self._world = world

    async def init(self):
        os.environ[RANK_ADDRESS_ENV_KEY] = self.address
        await init_process_group(self._rank, self._world, "nccl", device_id=0)

    async def demo(self) -> Dict[str, Any]:
        import cupy as cp

        cp.cuda.Device(0).use()
        report: Dict[str, Any] = {"rank": self._rank}
        # Non-blocking stream; all collectives below are enqueued on it.
        stream = cp.cuda.Stream(non_blocking=True)
        # Do not hold the stream context across awaits; pass it explicitly.
        send = cp.asarray([self._rank + 1, self._rank + 2], dtype=cp.float32)
        recv = cp.zeros(2, dtype=cp.float32)
        root = 0
        bsend = cp.asarray([5.0, 6.0], dtype=cp.float32) if self._rank == root else cp.zeros(2, dtype=cp.float32)
        brecv = cp.zeros(2, dtype=cp.float32)
        # Producer work above ran on the current (null) stream.  Record an event
        # and make the communication stream wait for it, so the non-blocking
        # stream never reads the inputs before they are ready.
        ready = cp.cuda.Event()
        ready.record()
        stream.wait_event(ready)
        await allreduce(send, recv, group_name="default", stream=stream)

        # Explicit non-blocking stream on the same stream keeps ordering:
        # allreduce -> broadcast are enqueued in order.
        await broadcast(bsend, brecv, root=root, group_name="default", stream=stream)

        # CUDA event: completion is guaranteed on the host only after this
        # event is recorded on the stream (and synchronized) — no per-op
        # device-wide sync is performed by xoscar.
        done = cp.cuda.Event()
        done.record(stream)
        done.synchronize()
        expected = cp.asarray([sum(range(1, self._world + 1)), sum(range(2, 2 + self._world))], dtype=cp.float32)
        cp.testing.assert_array_equal(recv, expected)
        cp.testing.assert_array_equal(brecv, cp.asarray([5.0, 6.0], dtype=cp.float32))
        report["allreduce"] = recv.get().tolist()
        report["broadcast"] = brecv.get().tolist()
        report["stream_non_blocking"] = bool(stream.non_blocking)
        report["gpu"] = int(cp.cuda.Device().id)
        return report


async def nccl_demo() -> int:
    try:
        import cupy as cp
        from cupy.cuda import nccl
    except Exception as exc:  # pragma: no cover - environment dependent
        print(f"NCCL demo skipped: CuPy/NCCL not importable ({exc!r})")
        return 2
    try:
        count = int(cp.cuda.runtime.getDeviceCount())
    except Exception as exc:  # pragma: no cover
        print(f"NCCL demo skipped: CUDA unavailable ({exc!r})")
        return 2
    if count < 1:
        print("NCCL demo skipped: no GPU visible")
        return 2
    if os.environ.get("NCCL_MULTI_RANK_GPU_ENABLE") != "1":
        # Without this NCCL 2.32+ refuses multiple ranks on one GPU; on a real
        # multi-GPU machine give each rank its own device instead.
        print(
            "NCCL demo needs NCCL_MULTI_RANK_GPU_ENABLE=1 for multi-rank on one GPU "
            "(or a multi-GPU box); re-run with:\n"
            "  NCCL_MULTI_RANK_GPU_ENABLE=1 CUDA_VISIBLE_DEVICES=0 python ... --backend nccl"
        )
        return 2

    world = 2
    port = _free_port()
    envs = [
        {
            "COLLECTIVE_MASTER_IP": "127.0.0.1",
            "COLLECTIVE_MASTER_PORT": str(port),
            "COLLECTIVE_DEVICE_ID_FOR_AN_ACTOR": "0",
            "NCCL_MULTI_RANK_GPU_ENABLE": "1",
            "CUDA_VISIBLE_DEVICES": "0",
        }
        for _ in range(world)
    ]
    pool = await create_actor_pool("127.0.0.1", n_process=world, envs=envs)
    try:
        config = (await get_pool_config(pool.external_address)).as_dict()
        addrs = list(config["mapping"].keys())
        addrs.remove(pool.external_address)
        ctx = get_context()
        actors = [
            await ctx.create_actor(NcclDemoActor, rank, world, address=addrs[rank])
            for rank in range(world)
        ]
        await asyncio.gather(*[actor.init() for actor in actors])
        reports = await asyncio.gather(*[actor.demo() for actor in actors])
        for report in reports:
            print(f"[rank {report['rank']}] {report}")
        print(
            f"NCCL demo OK: 2 ranks emulated on one physical GPU, NCCL {int(nccl.get_version())}, "
            "non-blocking stream + CUDA event completion."
        )
        return 0
    except Exception as exc:
        print(f"NCCL demo failed: {type(exc).__name__}: {exc}")
        print(
            "Note: the baseline (pre-T05/T10/T12) NCCL code may not work on newer "
            "CuPy/NCCL (e.g. CuPy 14 returns bytes from get_unique_id).  See "
            "notes/evidence-nccl-lifecycle.md; use the integrated candidate build."
        )
        return 1
    finally:
        await pool.stop()


def main(argv: Optional[list] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--backend", choices=["gloo", "nccl"], default="gloo")
    args = parser.parse_args(argv)
    if args.backend == "nccl":
        return asyncio.run(nccl_demo())
    return asyncio.run(gloo_demo())


if __name__ == "__main__":
    sys.exit(main())
