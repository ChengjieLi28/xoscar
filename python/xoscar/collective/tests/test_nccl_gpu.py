# Copyright 2022-2023 XProbe Inc.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#      http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Real NCCL GPU tests (T05/T06/T09/T10/T12/T13/T14/T15).

All tests are marked ``cuda``.  They skip with an explicit reason when CuPy,
CUDA, or the CuPy NCCL binding is unavailable (e.g. native Windows, CPU CI).

On a single-GPU host the tests use NCCL 2.32+'s
``NCCL_MULTI_RANK_GPU_ENABLE=1`` feature (all ranks use device 0; one process
per rank, driven through real ``RankActor`` actor pools).  This is **not**
true multi-GPU: it validates identity/peer mapping, every collective's data
path, stream/event ordering and lifecycle on real NCCL communicators, but
cannot measure multi-GPU bandwidth or topology behaviour.  True multi-GPU
validation is still pending hardware (see evidence notes).
"""
from __future__ import annotations

import asyncio
import os
import time

import numpy as np
import pytest

from ... import Actor, create_actor_pool, get_pool_config
from ...context import get_context
from ..common import (
    RENDEZVOUS_MASTER_IP_ENV_KEY,
    RENDEZVOUS_MASTER_PORT_ENV_KEY,
)

pytestmark = pytest.mark.cuda


#: NCCL 2.32 is the first release with ``NCCL_MULTI_RANK_GPU_ENABLE`` (needed
#: when several ranks share one physical GPU).  Used as a conservative gate
#: for the single-GPU multi-rank tests; 2.30.7 in the vllm venv lacked it.
_MULTI_RANK_ONE_GPU_MIN_NCCL_VERSION = 23200


def _nccl_get_version(nccl_mod):
    get_version = getattr(nccl_mod, "get_version", None)
    if callable(get_version):
        try:
            return int(get_version())
        except Exception:  # pragma: no cover - broken binding
            return None
    return None


def _require_cupy_nccl(min_ranks=2):
    """Skip with an explicit runtime-capability reason when GPU/NCCL is absent.

    The tests need ``min_ranks`` devices (true multi-GPU), OR a single GPU with
    an NCCL that supports ``NCCL_MULTI_RANK_GPU_ENABLE`` (``get_version() >=
    23200``; never inferred from a package/compile-time version alone).
    """
    try:
        import cupy
        import cupy.cuda.nccl as nccl_mod
    except Exception as e:  # ImportError, OSError, ...
        pytest.skip(f"CuPy/NCCL is not available: {type(e).__name__}: {e}")
    try:
        available = getattr(nccl_mod, "available", True)
        if available is False:
            raise RuntimeError("cupy.cuda.nccl.available is False")
        if not hasattr(nccl_mod, "NcclCommunicator"):
            raise RuntimeError("cupy.cuda.nccl has no NcclCommunicator")
        count = int(cupy.cuda.runtime.getDeviceCount())
    except Exception as e:
        pytest.skip(f"CUDA/NCCL runtime unavailable: {type(e).__name__}: {e}")
    if count < 1:
        pytest.skip("No CUDA device available for real NCCL tests")
    version = _nccl_get_version(nccl_mod)
    if count >= min_ranks or (
        version is not None and version >= _MULTI_RANK_ONE_GPU_MIN_NCCL_VERSION
    ):
        return cupy
    pytest.skip(
        f"needs >= {min_ranks} CUDA devices for multi-GPU NCCL, or a single GPU "
        f"with NCCL >= 2.32 (NCCL_MULTI_RANK_GPU_ENABLE; runtime get_version() >= "
        f"{_MULTI_RANK_ONE_GPU_MIN_NCCL_VERSION}, e.g. 2.22.3 on gpu-t4 does not); "
        f"found {count} device(s), NCCL get_version()={version}"
    )


def _devices_for_ranks(cupy, world):
    """Rank i -> device id: distinct GPUs when available, else all device 0."""
    count = int(cupy.cuda.runtime.getDeviceCount())
    return [i if count >= world else 0 for i in range(world)]


def _free_port():
    import socket

    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])
    finally:
        s.close()


class NcclGpuWorker(Actor):
    """Per-rank worker actor: real RankActor session + real NCCL communicators."""

    def __init__(self, rank, world, device=None):
        self._rank = rank
        self._world = world
        self._device = None if device is None else int(device)

    def _activate_device(self):
        """Make this rank's CUDA device current on the actor's event-loop thread.

        Multi-GPU: rank i uses device i.  Single-GPU multi-rank: every rank uses
        device 0 with NCCL_MULTI_RANK_GPU_ENABLE=1.
        """
        import cupy as cp

        if self._device is None:
            count = int(cp.cuda.runtime.getDeviceCount())
            self._device = self._rank if count >= self._world else 0
        cp.cuda.Device(self._device).use()
        return cp

    async def init(self, port, timeout=240.0):
        os.environ[RENDEZVOUS_MASTER_IP_ENV_KEY] = "127.0.0.1"
        os.environ[RENDEZVOUS_MASTER_PORT_ENV_KEY] = str(port)
        os.environ["NCCL_MULTI_RANK_GPU_ENABLE"] = "1"
        cp = self._activate_device()
        from ..core import init_process_group

        await init_process_group(
            self._rank,
            self._world,
            "nccl",
            device_id=self._device,
            address=self.address,
            timeout=timeout,
        )
        return "ok"

    async def teardown(self, group_name=None):
        from ..core import destroy_process_group

        return await destroy_process_group(group_name, address=self.address)

    async def new_group(self, ranks, timeout=None):
        from ..core import new_group
        from ..process_group import ProcessGroup

        opts = None
        if timeout is not None:
            opts = ProcessGroup.Options()
            opts.timeout = timeout
        return await new_group(ranks, opts)

    async def allreduce_smoke(self):
        cp = self._activate_device()

        from ..core import allreduce

        send = cp.full((8,), self._rank + 1, dtype=cp.int32)
        recv = cp.zeros((8,), dtype=cp.int32)
        await allreduce(send, recv)
        got = cp.asnumpy(recv)
        expected = self._world * (self._world + 1) // 2
        assert np.array_equal(got, np.full(8, expected, dtype=np.int32)), (
            self._rank,
            got,
            expected,
        )
        return int(got[0])

    async def default_suite(self):
        """All eight public collectives on the default group (world = self._world)."""
        cp = self._activate_device()

        from ..core import (
            allgather,
            allreduce,
            alltoall,
            broadcast,
            gather,
            reduce,
            reduce_scatter,
            scatter,
        )

        P = self._world
        r = self._rank
        root = 1 if P > 1 else 0  # non-zero root where possible
        sum_ranks = P * (P + 1) // 2
        int32 = cp.int32
        f32 = cp.float32

        # --- allreduce (separate buffers, then exact in-place alias) ---
        send = cp.full((8,), r + 1, dtype=int32)
        recv = cp.zeros((8,), dtype=int32)
        await allreduce(send, recv)
        assert np.array_equal(cp.asnumpy(recv), np.full(8, sum_ranks, dtype=np.int32))
        buf = cp.full((5,), r + 1, dtype=int32)
        await allreduce(buf, buf)
        assert np.array_equal(cp.asnumpy(buf), np.full(5, sum_ranks, dtype=np.int32))

        # --- reduce (root = group-local 1); non-root recv is ignored/untouched.
        # Every rank must issue the same number of matched collectives, so the
        # short-recv and None-recv cases are two separate matched rounds.
        send = cp.full((4,), r + 1, dtype=int32)
        if r == root:
            recv = cp.full((4,), -7, dtype=int32)
            await reduce(send, recv, root=root)
            assert np.array_equal(cp.asnumpy(recv), np.full(4, sum_ranks, dtype=np.int32))
        else:
            ignored = cp.full((1,), -5, dtype=int32)  # short buffer must stay untouched
            await reduce(send, ignored, root=root)
            assert np.array_equal(cp.asnumpy(ignored), np.array([-5], dtype=np.int32))
        # round 2: non-root passes recv_data=None
        if r == root:
            recv_none = cp.full((4,), -8, dtype=int32)
            await reduce(send, recv_none, root=root)
            assert np.array_equal(cp.asnumpy(recv_none), np.full(4, sum_ranks, dtype=np.int32))
        else:
            await reduce(send, None, root=root)  # None allowed on non-root

        # --- allgather ---
        send = cp.arange(3, dtype=int32) + 10 * r
        recv = cp.zeros((3 * P,), dtype=int32)
        await allgather(send, recv)
        expected = np.concatenate(
            [np.arange(3, dtype=np.int32) + 10 * i for i in range(P)]
        )
        assert np.array_equal(cp.asnumpy(recv), expected)

        # --- gather (root = group-local 1; non-root recv ignored) ---
        send = cp.arange(3, dtype=int32) + 100 * r
        if r == root:
            recv = cp.full((3 * P,), -1, dtype=int32)
            await gather(send, recv, root=root)
            expected = np.concatenate(
                [np.arange(3, dtype=np.int32) + 100 * i for i in range(P)]
            )
            assert np.array_equal(cp.asnumpy(recv), expected)
        else:
            await gather(send, None, root=root)

        # --- broadcast: distinct buffers, bit patterns incl. -0.0 / NaN payload,
        #     non-zero root, and root send_data=None (recv as source) ---
        bits = np.array(
            [0x80000000, 0x7FC00001, 0x3FC00000, 0x00000000, 0x7F7FFFFF],
            dtype=np.uint32,
        )
        bits_f = bits.view(np.float32)
        src = cp.asarray(bits_f)
        recv = cp.zeros((5,), dtype=f32)
        pool = cp.get_default_memory_pool()
        before = pool.used_bytes()
        if r == root:
            await broadcast(src, recv, root=root)
        else:
            await broadcast(None, recv, root=root)
        after = pool.used_bytes()
        assert after == before, (
            f"broadcast allocated device memory on rank {r}: {after - before} bytes"
        )
        assert np.array_equal(cp.asnumpy(recv).view(np.uint32), bits), r

        src2_np = np.array([1.0, -2.5, 3.25, 0.0], dtype=np.float32)
        if r == root:
            recv2 = cp.asarray(src2_np)
            await broadcast(None, recv2, root=root)
        else:
            recv2 = cp.zeros((4,), dtype=f32)
            await broadcast(None, recv2, root=root)
        assert np.array_equal(cp.asnumpy(recv2), src2_np), r

        # --- scatter: list form and contiguous block form (root = 1) ---
        pool = cp.get_default_memory_pool()
        if r == root:
            send_list = [cp.arange(4, dtype=int32) + 100 * i for i in range(P)]
        else:
            send_list = None
        recv = cp.full((4,), -1, dtype=int32)
        before = pool.used_bytes()  # after user buffers are allocated
        await scatter(send_list, recv, root=root)
        after = pool.used_bytes()
        expected = np.arange(4, dtype=np.int32) + 100 * r
        assert np.array_equal(cp.asnumpy(recv), expected), r
        assert after == before, (
            f"scatter list allocated device memory on rank {r}: {after - before} bytes"
        )

        block_np = (
            np.arange(P * 4, dtype=np.int32).reshape(P, 4) + 1000
        )
        if r == root:
            block = cp.asarray(block_np)
        else:
            block = None
        recv = cp.full((4,), -1, dtype=int32)
        before = pool.used_bytes()
        await scatter(block, recv, root=root)
        after = pool.used_bytes()
        assert after == before, (
            f"scatter block allocated device memory on rank {r}: {after - before} bytes"
        )
        assert np.array_equal(cp.asnumpy(recv), block_np[r]), r

        # --- reduce_scatter: equal counts [2] * P ---
        send_np = np.arange(2 * P, dtype=np.int32)
        send = cp.asarray(send_np) + 100 * r
        recv = cp.zeros((2,), dtype=int32)
        await reduce_scatter(send, recv, [2] * P)
        total = sum(np.arange(2 * P, dtype=np.int32) + 100 * src for src in range(P))
        expected = total[2 * r : 2 * r + 2]
        assert np.array_equal(cp.asnumpy(recv), expected), r

        # T13: unequal counts are rejected before any enqueue
        try:
            await reduce_scatter(send, cp.zeros((2,), dtype=int32), [2] * (P - 1) + [3])
            raise AssertionError("reduce_scatter accepted unequal counts on NCCL")
        except ValueError as e:
            assert "counts" in str(e)
        # inplace=True is Gloo-only
        try:
            await reduce_scatter(
                send, cp.zeros((2,), dtype=int32), [2] * P, inplace=True
            )
            raise AssertionError("reduce_scatter accepted inplace=True on NCCL")
        except NotImplementedError:
            pass

        # --- alltoall: flat 2-D and 3-D blocks, distinctive source/destination data ---
        send_np = np.empty((P, 2), dtype=np.int32)
        for dst in range(P):
            send_np[dst, 0] = 1000 * r + 10 * dst
            send_np[dst, 1] = 1000 * r + 10 * dst + 1
        send = cp.asarray(send_np)
        recv = cp.zeros((P, 2), dtype=int32)
        await alltoall(send, recv)
        got = cp.asnumpy(recv)
        for src in range(P):
            assert got[src, 0] == 1000 * src + 10 * r, (r, src, got)
            assert got[src, 1] == 1000 * src + 10 * r + 1, (r, src, got)

        send3_np = np.empty((P, 2, 2), dtype=np.int32)
        for dst in range(P):
            for j in range(2):
                for k in range(2):
                    send3_np[dst, j, k] = 1000 * r + 10 * dst + 4 * j + k
        send3 = cp.asarray(send3_np)
        recv3 = cp.zeros((P, 2, 2), dtype=int32)
        await alltoall(send3, recv3)
        got3 = cp.asnumpy(recv3)
        for src in range(P):
            for j in range(2):
                for k in range(2):
                    assert got3[src, j, k] == 1000 * src + 10 * r + 4 * j + k, (
                        r,
                        src,
                        got3,
                    )
        cp.cuda.Device(self._device).synchronize()
        return {"rank": r, "world": P, "ops": 8}

    async def stream_suite(self):
        """T12: non-blocking stream + CUDA event dependency chain (input -> comm -> consumer)."""
        cp = self._activate_device()

        from ..core import allreduce, broadcast

        P = self._world
        r = self._rank
        prod = cp.cuda.Stream(non_blocking=True)
        comm = cp.cuda.Stream(non_blocking=True)
        cons = cp.cuda.Stream(non_blocking=True)
        ev_in = cp.cuda.Event()
        ev_out = cp.cuda.Event()

        # Producer work on its own stream; communication waits on the event.
        with prod:
            send = cp.full((16,), r + 1, dtype=cp.float32)
            send = send * 2.0
            ev_in.record()
        comm.wait_event(ev_in)

        recv = cp.zeros((16,), dtype=cp.float32)
        await allreduce(send, recv, stream=comm)
        ev_out.record(comm)

        cons.wait_event(ev_out)
        with cons:
            out = cp.asnumpy(recv)
        expected = float(P * (P + 1))  # 2 * sum(rank+1)
        assert np.allclose(out, expected), (r, out, expected)

        # Broadcast on an explicit non-blocking stream with event dependencies.
        root = 1 if P > 1 else 0
        bits = np.array([0x80000000, 0x7FC00001, 0x3FC00000], dtype=np.uint32)
        ev_b_in = cp.cuda.Event()
        ev_b_out = cp.cuda.Event()
        with prod:
            if r == root:
                bsrc = cp.asarray(bits.view(np.float32))
                bsend = bsrc
            else:
                bsend = None
            ev_b_in.record()
        comm.wait_event(ev_b_in)
        brecv = cp.zeros((3,), dtype=cp.float32)
        await broadcast(bsend if r == root else None, brecv, root=root, stream=comm)
        ev_b_out.record(comm)
        cons.wait_event(ev_b_out)
        with cons:
            bgot = cp.asnumpy(brecv).view(np.uint32)
        assert np.array_equal(bgot, bits), (r, bgot)

        # Invalid stream object is rejected before enqueue (TypeError).
        try:
            await allreduce(send, recv, stream=object())
            raise AssertionError("accepted a non-Stream object as stream")
        except TypeError:
            pass
        cp.cuda.Device(self._device).synchronize()
        return "stream-ok"

    async def subgroup_suite(self, group_name, members, root):
        """Collectives on a real subgroup (group-local ranks/root; non-prefix global ranks)."""
        cp = self._activate_device()

        from ..core import allgather, allreduce, alltoall, broadcast, reduce_scatter

        members = sorted(members)
        grank = members.index(self._rank)
        P = len(members)
        int32 = cp.int32

        # allreduce
        send = cp.full((6,), grank + 1, dtype=int32)
        recv = cp.zeros((6,), dtype=int32)
        await allreduce(send, recv, group_name=group_name)
        expected_sum = P * (P + 1) // 2
        assert np.array_equal(cp.asnumpy(recv), np.full(6, expected_sum, dtype=np.int32)), (
            self._rank,
            grank,
            group_name,
        )

        # broadcast with group-local root (root=1 -> a different global rank)
        bits = np.array([0x80000000, 0x7FC00001, 0x40490FDB, 0x00000000], dtype=np.uint32)
        src = cp.asarray(bits.view(np.float32))
        recv_b = cp.zeros((4,), dtype=cp.float32)
        await broadcast(src if grank == root else None, recv_b, root=root, group_name=group_name)
        assert np.array_equal(cp.asnumpy(recv_b).view(np.uint32), bits), (
            self._rank,
            grank,
            group_name,
        )

        # allgather
        send_a = cp.arange(2, dtype=int32) + 10 * grank
        recv_a = cp.zeros((2 * P,), dtype=int32)
        await allgather(send_a, recv_a, group_name=group_name)
        expected = np.concatenate(
            [np.arange(2, dtype=np.int32) + 10 * i for i in range(P)]
        )
        assert np.array_equal(cp.asnumpy(recv_a), expected)

        # alltoall (flat, group-rank encoded)
        send_np = np.empty((P, 2), dtype=np.int32)
        for dst in range(P):
            send_np[dst, 0] = 1000 * grank + 10 * dst
            send_np[dst, 1] = 1000 * grank + 10 * dst + 1
        recv_t = cp.zeros((P, 2), dtype=int32)
        await alltoall(cp.asarray(send_np), recv_t, group_name=group_name)
        got = cp.asnumpy(recv_t)
        for src_rank in range(P):
            assert got[src_rank, 0] == 1000 * src_rank + 10 * grank, (
                self._rank,
                grank,
                got,
            )
            assert got[src_rank, 1] == 1000 * src_rank + 10 * grank + 1, (
                self._rank,
                grank,
                got,
            )

        # reduce_scatter (equal counts)
        send_rs = cp.asarray(np.arange(2 * P, dtype=np.int32)) + 100 * grank
        recv_rs = cp.zeros((2,), dtype=int32)
        await reduce_scatter(send_rs, recv_rs, [2] * P, group_name=group_name)
        total = sum(
            np.arange(2 * P, dtype=np.int32) + 100 * src for src in range(P)
        )
        assert np.array_equal(cp.asnumpy(recv_rs), total[2 * grank : 2 * grank + 2])
        cp.cuda.Device(self._device).synchronize()
        return {"rank": self._rank, "grank": grank, "group": group_name}


async def _setup_gpu_pool(n, port):
    envs = [
        {
            RENDEZVOUS_MASTER_IP_ENV_KEY: "127.0.0.1",
            RENDEZVOUS_MASTER_PORT_ENV_KEY: str(port),
            "COLLECTIVE_TIMEOUT": "240",
            "NCCL_MULTI_RANK_GPU_ENABLE": "1",
        }
        for _ in range(n)
    ]
    pool = await create_actor_pool("127.0.0.1", n_process=n, envs=envs)
    main_addr = pool.external_address
    config = (await get_pool_config(pool.external_address)).as_dict()
    addrs = [a for a in config["mapping"].keys() if a != main_addr]
    assert len(addrs) >= n, f"expected >= {n} worker addresses, got {addrs}"
    return pool, addrs[:n]


async def _make_gpu_workers(ctx, addrs, world, devices=None):
    return [
        await ctx.create_actor(
            NcclGpuWorker,
            i,
            world,
            None if devices is None else devices[i],
            address=addrs[i],
        )
        for i in range(world)
    ]


@pytest.mark.asyncio
async def test_nccl_gpu_2rank_default_eight_ops_stream_and_reinit():
    cupy = _require_cupy_nccl(2)
    devices = _devices_for_ranks(cupy, 2)
    port = _free_port()
    pool, addrs = await _setup_gpu_pool(2, port)
    async with pool:
        ctx = get_context()
        workers = await _make_gpu_workers(ctx, addrs, 2, devices)
        assert await asyncio.gather(*[w.init(port, timeout=240) for w in workers]) == [
            "ok",
            "ok",
        ]
        results = await asyncio.gather(*[w.default_suite() for w in workers])
        assert [res["ops"] for res in results] == [8, 8]
        assert await asyncio.gather(*[w.stream_suite() for w in workers]) == [
            "stream-ok",
            "stream-ok",
        ]
        # T15 on real NCCL: full destroy, re-init on the same port, reuse works
        assert await asyncio.gather(*[w.teardown() for w in workers]) == [True, True]
        assert await asyncio.gather(*[w.init(port, timeout=240) for w in workers]) == [
            "ok",
            "ok",
        ]
        assert await asyncio.gather(*[w.allreduce_smoke() for w in workers]) == [3, 3]
        assert await asyncio.gather(*[w.teardown() for w in workers]) == [True, True]


@pytest.mark.asyncio
async def test_nccl_gpu_3rank_subgroups_overlap_and_recreate():
    cupy = _require_cupy_nccl(3)
    devices = _devices_for_ranks(cupy, 3)
    port = _free_port()
    pool, addrs = await _setup_gpu_pool(3, port)
    async with pool:
        ctx = get_context()
        workers = await _make_gpu_workers(ctx, addrs, 3, devices)
        assert await asyncio.gather(*[w.init(port, timeout=240) for w in workers]) == [
            "ok",
            "ok",
            "ok",
        ]
        # default 3-rank suite first
        assert await asyncio.gather(*[w.default_suite() for w in workers]) == [
            {"rank": i, "world": 3, "ops": 8} for i in range(3)
        ]

        # subgroup [1, 2]: global 1 -> group rank 0, global 2 -> group rank 1
        names_12 = await asyncio.gather(*[w.new_group([1, 2]) for w in workers])
        name_12 = names_12[1]
        assert names_12[0] is None and names_12[1] == name_12 and names_12[2] == name_12
        res = await asyncio.gather(
            *[workers[i].subgroup_suite(name_12, [1, 2], 1) for i in (1, 2)]
        )
        assert sorted(r["grank"] for r in res) == [0, 1]
        assert all(r["group"] == name_12 for r in res)
        # non-member is not part of the subgroup; next global communication works
        assert await asyncio.gather(*[w.allreduce_smoke() for w in workers]) == [
            6,
            6,
            6,
        ]

        # overlapping subgroup [0, 2]: global 0 -> group rank 0, global 2 -> rank 1
        names_02 = await asyncio.gather(*[w.new_group([0, 2]) for w in workers])
        name_02 = names_02[0]
        assert names_02[1] is None and names_02[2] == name_02 and name_02 != name_12
        res = await asyncio.gather(
            *[workers[i].subgroup_suite(name_02, [0, 2], 1) for i in (0, 2)]
        )
        assert sorted(r["grank"] for r in res) == [0, 1]
        assert await asyncio.gather(*[w.allreduce_smoke() for w in workers]) == [
            6,
            6,
            6,
        ]

        # destroy [1,2] only; [0,2] and the default group keep working
        assert await asyncio.gather(*[w.teardown(name_12) for w in workers]) == [
            False,
            True,
            True,
        ]
        res = await asyncio.gather(
            *[workers[i].subgroup_suite(name_02, [0, 2], 1) for i in (0, 2)]
        )
        assert sorted(r["grank"] for r in res) == [0, 1]
        assert await asyncio.gather(*[w.allreduce_smoke() for w in workers]) == [
            6,
            6,
            6,
        ]

        # recreate the same member set [1,2] -> fresh communicator, works again
        names_12b = await asyncio.gather(*[w.new_group([1, 2]) for w in workers])
        name_12b = names_12b[1]
        assert names_12b[0] is None and names_12b[2] == name_12b
        res = await asyncio.gather(
            *[workers[i].subgroup_suite(name_12b, [1, 2], 1) for i in (1, 2)]
        )
        assert sorted(r["grank"] for r in res) == [0, 1]
        assert await asyncio.gather(*[w.allreduce_smoke() for w in workers]) == [
            6,
            6,
            6,
        ]

        assert await asyncio.gather(*[w.teardown() for w in workers]) == [
            True,
            True,
            True,
        ]
