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
import contextlib
import datetime
import logging
import numbers
import os
import threading
import time
from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional, Sequence, Tuple

from . import xoscar_pygloo as xp
from .backend.nccl_backend import (
    NCCLCommunicatorAdapter,
    _resolve_cupy_module,
    _resolve_nccl_module,
    encode_nccl_id,
)
from .common import (
    AllReduceAlgorithm,
    AllReduceAlgorithmMappingGloo,
    CollectiveReduceOp,
    ReduceOpMappingGloo,
    TypeMappingGloo,
)
from .execution import SerialExecutor
from .session import (
    CollectiveSession,
    resolve_master_address,
    resolve_timeout,
    store_get_bytes,
    store_set_bytes,
    store_wait,
)
from .utils import (
    convert_data_to_np_array,
    is_noop,
    validate_allgather,
    validate_allgatherv,
    validate_allreduce,
    validate_alltoall,
    validate_broadcast,
    validate_gather,
    validate_reduce,
    validate_reduce_scatter,
    validate_scatter,
    validate_stream,
    validate_tag,
)

logger = logging.getLogger(__name__)

NCCL_ALLTOALL_MODE_ENV_KEY = "XOSCAR_NCCL_ALLTOALL"
_NCCL_ALLTOALL_MODES = ("auto", "native", "grouped")


def _xp_allgatherv_accepts_counts() -> bool:
    """Whether the loaded gloo binding exposes the T17a ``counts`` argument."""
    doc = getattr(xp.allgatherv, "__doc__", None) or ""
    return "counts" in doc


def _is_int(value: Any) -> bool:
    return isinstance(value, numbers.Integral) and not isinstance(value, bool)


# Branch A (T08) capability probes: the integrated binding exposes ``Workspace``
# plus ``workspace=`` on reduce/reduce_scatter and ``inplace=`` on
# reduce_scatter; older bindings (baseline 08f5771) do not.  Feature-detect via
# the pybind docstrings so the Python layer also works against the old wheel.
_XP_HAS_WORKSPACE = hasattr(xp, "Workspace")
_XP_REDUCE_WORKSPACE = "workspace" in (getattr(xp.reduce, "__doc__", "") or "")
_XP_REDUCE_SCATTER = getattr(xp, "reduce_scatter", None)
_XP_REDUCE_SCATTER_WORKSPACE = "workspace" in (
    getattr(_XP_REDUCE_SCATTER, "__doc__", "") or ""
)
_XP_REDUCE_SCATTER_INPLACE = "inplace" in (
    getattr(_XP_REDUCE_SCATTER, "__doc__", "") or ""
)
_WORKSPACE_STATS_KEYS = (
    "allocs",
    "reuses",
    "releases",
    "retained_bytes",
    "peak_retained_bytes",
    "peak_allocated_bytes",
    "buffers",
)


def _check_group_context(
    rank: Any, world_size: Any, global_ranks: Any, *, op: str
) -> Tuple[int, int, Tuple[int, ...]]:
    if not _is_int(world_size):
        raise TypeError(
            f"{op}: world_size must be an int >= 1; got {type(world_size).__name__} "
            f"({world_size!r})"
        )
    world_size = int(world_size)
    if world_size < 1:
        raise ValueError(f"{op}: world_size must be >= 1; got {world_size}")
    if not _is_int(rank):
        raise TypeError(
            f"{op}: rank must be an int in [0, {world_size}); got "
            f"{type(rank).__name__} ({rank!r})"
        )
    rank = int(rank)
    if not 0 <= rank < world_size:
        raise ValueError(
            f"{op}: rank must be in [0, {world_size}); got {rank}"
        )
    if global_ranks is None:
        ranks = tuple(range(world_size))
    else:
        try:
            ranks = tuple(global_ranks)
        except TypeError:
            raise TypeError(
                f"{op}: global_ranks must be a sequence of {world_size} ints; got "
                f"{type(global_ranks).__name__}"
            ) from None
        for i, r in enumerate(ranks):
            if not _is_int(r):
                raise TypeError(
                    f"{op}: global_ranks[{i}] must be an int >= 0; got {r!r}"
                )
            if int(r) < 0:
                raise ValueError(f"{op}: global_ranks[{i}] must be >= 0; got {r}")
        ranks = tuple(int(r) for r in ranks)
        if len(ranks) != world_size:
            raise ValueError(
                f"{op}: global_ranks must have length world_size = {world_size}; "
                f"got {len(ranks)}"
            )
        if len(set(ranks)) != len(ranks):
            raise ValueError(f"{op}: global_ranks must not contain duplicates: {ranks}")
        if list(ranks) != sorted(ranks):
            raise ValueError(
                f"{op}: global_ranks must be sorted in ascending order; got {ranks}"
            )
    return rank, world_size, ranks


def _connect_full_mesh(context: Any, store: Any, dev: Any) -> None:
    """Call ``connectFullMesh``, using branch A's ``release_gil=True`` when present.

    The session store is always a native ``PrefixStore`` over a C++ TCPStore, so
    releasing the GIL around the full-mesh handshake is safe.  On baseline
    (08f5771) the binding has no ``release_gil`` keyword yet: the extra keyword
    is rejected by pybind before entering C++, so retrying without it is safe.
    """
    try:
        try:
            context.connectFullMesh(store, dev, release_gil=True)
        except TypeError as first_error:
            try:
                context.connectFullMesh(store, dev)
            except TypeError:
                raise first_error
    except BaseException:
        # A retained exception traceback must not pin the session's TCPStore
        # (and therefore the server port) through this frame's locals.
        store = None
        context = None
        dev = None
        raise


class ProcessGroup(ABC):
    class Options:
        master_ip: Optional[str] = None
        master_port: Optional[int] = None
        timeout: Optional[float] = None

    def __init__(
        self,
        rank: int,
        world_size: int,
        group_name: Optional[str] = None,
        pg_options: Optional[Options] = None,
        *,
        global_ranks: Optional[Sequence[int]] = None,
        generation: int = 0,
    ):
        rank, world_size, ranks = _check_group_context(
            rank, world_size, global_ranks, op=type(self).__name__
        )
        if not _is_int(generation) or int(generation) < 0:
            raise ValueError(f"{type(self).__name__}: generation must be an int >= 0; got {generation!r}")
        self._rank = rank
        self._world_size = world_size
        self._group_name = group_name
        self._option = pg_options
        self._pg_options = pg_options
        self._global_ranks = ranks
        self._generation = int(generation)
        self._closed = False
        self._close_lock = threading.Lock()

    @property
    def rank(self) -> int:
        """Group-local rank (0 .. world_size - 1)."""
        return self._rank

    @property
    def world_size(self) -> int:
        return self._world_size

    @property
    def group_size(self) -> int:
        return self._world_size

    @property
    def global_ranks(self) -> Tuple[int, ...]:
        """Sorted global ranks of the group's members."""
        return self._global_ranks

    @property
    def global_rank(self) -> int:
        """Global rank of this process inside the group."""
        return self._global_ranks[self._rank]

    @property
    def name(self) -> Optional[str]:
        return self._group_name

    @property
    def options(self) -> Optional[Options]:
        return self._option

    @property
    def generation(self) -> int:
        return self._generation

    @property
    def closed(self) -> bool:
        return self._closed

    def _check_open(self, op: str = "collective") -> None:
        if self._closed:
            raise RuntimeError(
                f"{op}: process group {self._group_name!r} is closed; create a new "
                f"group or re-initialize the collective session"
            )

    def close(self, timeout: Optional[float] = None) -> None:
        """Close the group; idempotent.

        Marks the group closed before releasing resources so a failure in the
        backend teardown can never leave a half-open group accepting new work.
        """
        with self._close_lock:
            if self._closed:
                return
            self._closed = True
        self._close_impl(timeout)

    def _close_impl(self, timeout: Optional[float]) -> None:  # pragma: no cover
        raise NotImplementedError

    @abstractmethod
    def allreduce(self, *args, **kwargs):
        """All reduce function"""

    @abstractmethod
    def reduce(self, *args, **kwargs):
        """Reduce function"""

    @abstractmethod
    def allgather(self, *args, **kwargs):
        """All gather function"""

    @abstractmethod
    def gather(self, *args, **kwargs):
        """Gather function"""

    @abstractmethod
    def scatter(self, *args, **kwargs):
        """Scatter function"""

    @abstractmethod
    def reduce_scatter(self, *args, **kwargs):
        """Reduce scatter function"""

    @abstractmethod
    def alltoall(self, *args, **kwargs):
        """All to all function"""

    @abstractmethod
    def broadcast(self, *args, **kwargs):
        """Broadcast function"""


class ProcessGroupGloo(ProcessGroup):
    def __init__(
        self,
        ip: str,
        rank: int,
        world_size: int,
        group_name: Optional[str] = None,
        pg_options: Optional[ProcessGroup.Options] = None,
        *,
        session: Optional[CollectiveSession] = None,
        global_ranks: Optional[Sequence[int]] = None,
        generation: int = 0,
        timeout: Optional[float] = None,
    ):
        own_session = session is None
        super().__init__(
            rank,
            world_size,
            group_name,
            pg_options,
            global_ranks=global_ranks,
            generation=generation,
        )
        self._own_session = own_session
        self._session = session
        self._context = None
        self._local_ip = ip
        # T11: ordered off-loop executor, created lazily on the first async submit.
        self._executor: Optional[SerialExecutor] = None
        self._executor_lock = threading.Lock()
        # T08: scratch-space pool for reduce / reduce_scatter, created lazily.
        self._workspace: Any = None
        self._workspace_lock = threading.Lock()
        self._close_complete = False
        prefix_store = None
        context = None
        dev = None
        try:
            if own_session:
                master_ip, master_port = resolve_master_address(
                    pg_options, op="ProcessGroupGloo"
                )
                timeout_s = resolve_timeout(timeout, pg_options, op="ProcessGroupGloo")
                session = CollectiveSession(
                    master_ip=master_ip,
                    master_port=master_port,
                    rank=self._rank,
                    world_size=self._world_size,
                    backend="gloo",
                    device_id=None,
                    local_ip=ip,
                    timeout=timeout_s,
                    pg_options=pg_options,
                )
                self._session = session
            assert session is not None
            prefix_store = xp.rendezvous.PrefixStore(
                group_name or str(self._world_size), session.store
            )
            context = xp.rendezvous.Context(self._rank, self._world_size)
            # Gloo's connectFullMesh waits for missing peers with the *context*
            # timeout (default 30 s), not the store timeout.  Align it with the
            # session timeout so a missing subgroup member fails within the
            # configured bound instead of waiting for Gloo's hardcoded default.
            set_timeout = getattr(context, "setTimeout", None)
            if callable(set_timeout):
                try:
                    set_timeout(datetime.timedelta(seconds=float(session.timeout)))
                except Exception:  # pragma: no cover - defensive for old bindings
                    logger.debug("could not set Gloo context timeout", exc_info=True)
            dev = session.get_device()
            _connect_full_mesh(context, prefix_store, dev)
            self._context = context
        except BaseException:
            self._context = None
            # Drop locals that hold the store (PrefixStore/Context): a caller
            # keeping the exception/traceback alive must not pin the TCPStore
            # server socket after a failed group/init attempt.
            prefix_store = None
            context = None
            dev = None
            sess = self._session
            self._session = None
            self._closed = True
            if own_session and sess is not None:
                try:
                    sess.close()
                except Exception:  # pragma: no cover - best effort cleanup
                    logger.exception("failed to clean up standalone Gloo session")
            raise

    # -- T11: ordered off-loop executor ------------------------------------
    def _get_executor(self) -> SerialExecutor:
        executor = getattr(self, "_executor", None)
        if executor is not None:
            return executor
        lock = getattr(self, "_executor_lock", None)
        if lock is None:  # pragma: no cover - PGs built through __init__ have one
            lock = threading.Lock()
            self._executor_lock = lock
        with lock:
            executor = getattr(self, "_executor", None)
            if executor is None:
                self._check_open("executor")
                executor = SerialExecutor(
                    name=(
                        f"gloo-{self._group_name or 'default'}-"
                        f"{id(self) & 0xFFFF:04x}"
                    )
                )
                self._executor = executor
            return executor

    def submit(self, fn: Any, *args: Any, **kwargs: Any) -> Any:
        """Queue ``fn(*args, **kwargs)`` on this group's ordered Gloo worker.

        Returns the ``asyncio.Future`` created by the executor; await it for
        the result (or use :meth:`run_async`).  Callables execute on the
        dedicated worker thread in submission order, so the actor event loop
        stays responsive while Gloo blocks.  Raises ``RuntimeError`` after
        :meth:`close` and ``TypeError`` if ``fn`` is not callable.
        """
        return self._get_executor().submit(fn, *args, **kwargs)

    async def run_async(self, fn: Any, *args: Any, **kwargs: Any) -> Any:
        """Coroutine form of :meth:`submit` (``await run_async(pg.op, ...)``)."""
        return await self.submit(fn, *args, **kwargs)

    # -- T08: lazily-owned Gloo workspace ----------------------------------
    def _get_workspace(self) -> Any:
        """Return the group-owned ``xp.Workspace`` (created on first use).

        Returns ``None`` when the loaded binding has no T08 Workspace support
        or when ``xp`` is a test spy (a non-type ``Workspace`` attribute), so
        older wheels and the validation spies keep their baseline call shape.
        """
        if not _XP_HAS_WORKSPACE:
            return None
        workspace = getattr(self, "_workspace", None)
        if workspace is not None:
            return workspace
        workspace_cls = getattr(xp, "Workspace", None)
        if not isinstance(workspace_cls, type):
            return None
        lock = getattr(self, "_workspace_lock", None)
        if lock is None:  # pragma: no cover - PGs built through __init__ have one
            lock = threading.Lock()
            self._workspace_lock = lock
        with lock:
            workspace = getattr(self, "_workspace", None)
            if workspace is None:
                self._check_open("workspace")
                workspace = xp.Workspace()
                self._workspace = workspace
            return workspace

    @property
    def workspace_stats(self) -> Dict[str, int]:
        """Snapshot of the group's scratch-space pool counters (T08).

        Keys: ``allocs``, ``reuses``, ``releases``, ``retained_bytes``,
        ``peak_retained_bytes``, ``peak_allocated_bytes`` and ``buffers``.
        All zeros before the first reduce / reduce_scatter that leases space.
        """
        workspace = getattr(self, "_workspace", None)
        if workspace is None:
            return {key: 0 for key in _WORKSPACE_STATS_KEYS}
        return dict(workspace.stats())

    def close(self, timeout: Optional[float] = None) -> None:
        """Close the group; idempotent (T11/T15 ordering).

        Order: stop accepting work -> close+drain the ordered executor and join
        its worker thread -> clear the workspace -> close the Gloo context
        connections -> close a standalone session.  If the executor does not
        drain within ``timeout``, the in-flight native call still owns the
        workspace/context: they are left intact (freeing them would be a
        use-after-free) and ``TimeoutError`` is raised.  The group stays closed
        for new work and a later ``close()`` retries the teardown.
        """
        with self._close_lock:
            if getattr(self, "_close_complete", False):
                return
            self._closed = True
        self._close_impl(timeout)
        with self._close_lock:
            self._close_complete = True

    def _close_impl(self, timeout: Optional[float]) -> None:
        errors: List[BaseException] = []
        # T11: drain queued + in-flight work and join the executor thread before
        # any native resource is released.
        executor = getattr(self, "_executor", None)
        if executor is not None and hasattr(executor, "close"):
            try:
                stopped = executor.close(timeout)
            except BaseException as e:  # noqa: BLE001 - keep closing the rest
                errors.append(e)
                logger.exception("failed to close Gloo executor cleanly")
            else:
                if stopped is False:
                    # The worker thread is still inside a native call.  Do NOT
                    # clear the workspace or close the Gloo context underneath
                    # it (that would be a use-after-free); report the timeout so
                    # a later close() can retry once the call has returned.
                    raise TimeoutError(
                        f"close: process group {self._group_name!r} did not drain "
                        f"its executor within {timeout}s; the in-flight native "
                        f"call still holds the workspace/context"
                    )
        workspace = getattr(self, "_workspace", None)
        if workspace is not None and hasattr(workspace, "clear"):
            try:
                workspace.clear()
            except BaseException as e:  # noqa: BLE001
                errors.append(e)
                logger.exception("failed to clear Gloo workspace")
        context = getattr(self, "_context", None)
        self._context = None
        if context is not None:
            try:
                context.closeConnections()
            except BaseException as e:  # noqa: BLE001
                errors.append(e)
                logger.exception("failed to close Gloo context connections")
        session = self._session
        self._session = None
        if self._own_session and session is not None:
            try:
                session.close(timeout)
            except BaseException as e:  # noqa: BLE001
                errors.append(e)
                logger.exception("failed to close standalone Gloo session")
        if errors:
            raise errors[0]

    def reduce(
        self,
        send_data: Any,
        recv_data: Any,
        op: CollectiveReduceOp = CollectiveReduceOp.SUM,
        root: Optional[int] = 0,
        tag: Optional[int] = 0,
    ):
        self._check_open("reduce")
        send_buf, recv_buf, reduce_op, root = validate_reduce(
            send_data,
            recv_data,
            op=op,
            root=root,
            backend="gloo",
            rank=self.rank,
            world_size=self.world_size,
        )
        tag = validate_tag(tag, op="reduce", backend="gloo")
        if is_noop(send_buf, recv_buf):
            return
        gloo_type = TypeMappingGloo[send_buf.dtype.type]
        # T08: non-root scratch space is leased from the group's Workspace so
        # repeated calls reuse capacity instead of allocating a fresh temporary.
        workspace = self._get_workspace() if _XP_REDUCE_WORKSPACE else None
        reduce_kwargs: Dict[str, Any] = {}
        if workspace is not None:
            reduce_kwargs["workspace"] = workspace
        xp.reduce(
            self._context,
            send_buf.ptr,
            recv_buf.ptr if recv_buf is not None else 0,
            send_buf.size,
            gloo_type,
            ReduceOpMappingGloo[reduce_op],
            root,
            tag,
            **reduce_kwargs,
        )

    def allreduce(
        self,
        send_data: Any,
        recv_data: Any,
        op: CollectiveReduceOp = CollectiveReduceOp.SUM,
        algorithm: AllReduceAlgorithm = AllReduceAlgorithm.RING,
        tag: Optional[int] = 0,
    ):
        self._check_open("allreduce")
        send_buf, recv_buf, reduce_op, algorithm = validate_allreduce(
            send_data,
            recv_data,
            op=op,
            algorithm=algorithm,
            backend="gloo",
            rank=self.rank,
            world_size=self.world_size,
        )
        tag = validate_tag(tag, op="allreduce", backend="gloo")
        if is_noop(send_buf, recv_buf):
            return
        gloo_type = TypeMappingGloo[send_buf.dtype.type]
        xp.allreduce(
            self._context,
            send_buf.ptr,
            recv_buf.ptr,
            send_buf.size,
            gloo_type,
            ReduceOpMappingGloo[reduce_op],
            AllReduceAlgorithmMappingGloo[algorithm],
            tag,
        )

    def gather(
        self,
        send_data: Any,
        recv_data: Any,
        root: Optional[int] = 0,
        tag: Optional[int] = 0,
    ):
        self._check_open("gather")
        send_buf, recv_buf, root = validate_gather(
            send_data,
            recv_data,
            root=root,
            backend="gloo",
            rank=self.rank,
            world_size=self.world_size,
        )
        tag = validate_tag(tag, op="gather", backend="gloo")
        if is_noop(send_buf, recv_buf):
            return
        gloo_type = TypeMappingGloo[send_buf.dtype.type]
        xp.gather(
            self._context,
            send_buf.ptr,
            recv_buf.ptr if recv_buf is not None else 0,
            send_buf.size,
            gloo_type,
            root,
            tag,
        )

    def allgather(self, send_data: Any, recv_data: Any, tag: Optional[int] = 0):
        self._check_open("allgather")
        send_buf, recv_buf = validate_allgather(
            send_data,
            recv_data,
            backend="gloo",
            rank=self.rank,
            world_size=self.world_size,
        )
        tag = validate_tag(tag, op="allgather", backend="gloo")
        if is_noop(send_buf, recv_buf):
            return
        gloo_type = TypeMappingGloo[send_buf.dtype.type]
        xp.allgather(
            self._context, send_buf.ptr, recv_buf.ptr, send_buf.size, gloo_type, tag
        )

    def scatter(
        self,
        send_data: Optional[List[Any]],
        recv_data: Any,
        root: Optional[int] = 0,
        tag: Optional[int] = 0,
    ):
        self._check_open("scatter")
        send_plan, recv_buf, root = validate_scatter(
            send_data,
            recv_data,
            root=root,
            backend="gloo",
            rank=self.rank,
            world_size=self.world_size,
        )
        tag = validate_tag(tag, op="scatter", backend="gloo")
        if is_noop(recv_buf, *(send_plan or ())):
            return
        sendptrs = [buf.ptr for buf in send_plan] if send_plan is not None else []
        gloo_type = TypeMappingGloo[recv_buf.dtype.type]
        # T01: Gloo scatter takes the number of elements per slice, not the
        # sum over all slices. Every slice on root has recv_buf.size elements.
        xp.scatter(
            self._context,
            sendptrs,
            recv_buf.ptr,
            recv_buf.size,
            gloo_type,
            root,
            tag,
        )

    def reduce_scatter(
        self,
        send_data: Any,
        recv_data: Any,
        recv_elems: List[int],
        op: CollectiveReduceOp = CollectiveReduceOp.SUM,
        *,
        inplace: bool = False,
    ):  # pragma: no cover
        self._check_open("reduce_scatter")
        send_buf, recv_buf, counts, reduce_op = validate_reduce_scatter(
            send_data,
            recv_data,
            recv_elems,
            op=op,
            backend="gloo",
            rank=self.rank,
            world_size=self.world_size,
            inplace=inplace,
        )
        if is_noop(send_buf, recv_buf):
            return
        gloo_type = TypeMappingGloo[send_buf.dtype.type]
        # T08: ``inplace=False`` (default) never modifies send_data; the native
        # algorithm runs on a copy leased from the group's Workspace (or a RAII
        # temporary on older bindings) and copies only this rank's slice out.
        # ``inplace=True`` (validated above: recv is this rank's contiguous
        # slice of send) runs directly on send_data without a full-size copy.
        if inplace and not _XP_REDUCE_SCATTER_INPLACE:
            raise NotImplementedError(
                "reduce_scatter: inplace=True requires a Gloo binding with T08 "
                "in-place support (the loaded binding predates it)"
            )
        rs_kwargs: Dict[str, Any] = {}
        workspace = (
            self._get_workspace() if _XP_REDUCE_SCATTER_WORKSPACE and not inplace else None
        )
        if workspace is not None:
            rs_kwargs["workspace"] = workspace
        if _XP_REDUCE_SCATTER_INPLACE:
            rs_kwargs["inplace"] = bool(inplace)
        xp.reduce_scatter(
            self._context,
            send_buf.ptr,
            recv_buf.ptr,
            send_buf.size,
            list(counts),
            gloo_type,
            ReduceOpMappingGloo[reduce_op],
            **rs_kwargs,
        )

    def alltoall(self, send_data: Any, recv_data: Any, tag: Optional[int] = 0):
        self._check_open("alltoall")
        send_buf, recv_buf = validate_alltoall(
            send_data,
            recv_data,
            backend="gloo",
            rank=self.rank,
            world_size=self.world_size,
        )
        tag = validate_tag(tag, op="alltoall", backend="gloo")
        if is_noop(send_buf, recv_buf):
            return
        gloo_type = TypeMappingGloo[send_buf.dtype.type]
        xp.all_to_all(
            self._context, send_buf.ptr, recv_buf.ptr, send_buf.size, gloo_type, tag
        )

    def broadcast(
        self,
        send_data: Any,
        recv_data: Any,
        root: Optional[int] = 0,
        tag: Optional[int] = 0,
    ):
        self._check_open("broadcast")
        send_buf, recv_buf, root = validate_broadcast(
            send_data,
            recv_data,
            root=root,
            backend="gloo",
            rank=self.rank,
            world_size=self.world_size,
        )
        tag = validate_tag(tag, op="broadcast", backend="gloo")
        if is_noop(send_buf, recv_buf):
            return
        gloo_type = TypeMappingGloo[recv_buf.dtype.type]
        sendptr = send_buf.ptr if send_buf is not None else recv_buf.ptr
        xp.broadcast(
            self._context,
            sendptr,
            recv_buf.ptr,
            recv_buf.size,
            gloo_type,
            root,
            tag,
        )

    def allgatherv(
        self,
        send_data: Any,
        recv_data: Any,
        counts: List[int],
        tag: Optional[int] = 0,
    ):
        """Low-level variable-length allgather (not a top-level public API).

        ``counts[i]`` is the number of elements contributed by group rank
        ``i``; the local send buffer holds ``counts[group_rank]`` elements and
        the receive buffer holds ``sum(counts)`` elements (concatenated in
        group-rank order).  All ranks must pass identical ``counts``.
        """
        self._check_open("allgatherv")
        send_buf, recv_buf, counts = validate_allgatherv(
            send_data,
            recv_data,
            counts,
            backend="gloo",
            rank=self.rank,
            world_size=self.world_size,
        )
        tag = validate_tag(tag, op="allgatherv", backend="gloo")
        if is_noop(send_buf, recv_buf):
            return
        gloo_type = TypeMappingGloo[send_buf.dtype.type]
        if _xp_allgatherv_accepts_counts():
            xp.allgatherv(
                self._context,
                send_buf.ptr,
                recv_buf.ptr,
                send_buf.size,
                gloo_type,
                tag,
                counts=list(counts),
            )
        elif len(set(counts)) <= 1:
            # Compatibility with the pre-T17a binding, which only supports
            # equal per-rank counts through the scalar ``size`` argument.
            xp.allgatherv(
                self._context,
                send_buf.ptr,
                recv_buf.ptr,
                send_buf.size,
                gloo_type,
                tag,
            )
        else:
            raise NotImplementedError(
                "allgatherv: unequal counts require a gloo binding with counts "
                "support (T17a); the loaded binding only accepts equal per-rank "
                f"sizes (counts={list(counts)})"
            )


class ProcessGroupNCCL(ProcessGroup):
    """Unified NCCL process group: one communicator per group, one data path.

    Default groups and subgroups are constructed identically; the only
    difference is the ordered ``global_ranks`` list and the per-group host-store
    key namespace.  All eight collectives go through the shared validation layer
    and :class:`NCCLCommunicatorAdapter`; there is no ``_is_world`` branch and
    no ``cupyx.distributed`` dependency.
    """

    def __init__(
        self,
        ip: str,
        rank: int,
        device_id: int,
        world_size: int,
        group_name: Optional[str] = None,
        pg_options: Optional[ProcessGroup.Options] = None,
        *,
        session: Optional[CollectiveSession] = None,
        global_ranks: Optional[Sequence[int]] = None,
        generation: int = 0,
        cupy_module: Any = None,
        adapter_factory: Any = None,
        alltoall_mode: Optional[str] = None,
    ):
        if isinstance(device_id, bool) or not _is_int(device_id):
            raise TypeError(
                f"ProcessGroupNCCL: device_id must be a non-negative int; got "
                f"{type(device_id).__name__} ({device_id!r})"
            )
        device_id = int(device_id)
        if device_id < 0:
            raise ValueError(
                f"ProcessGroupNCCL: device_id must be >= 0; got {device_id}"
            )
        super().__init__(
            rank,
            world_size,
            group_name,
            pg_options,
            global_ranks=global_ranks,
            generation=generation,
        )
        self._device_id = device_id
        self._session = session
        self._own_session = session is None
        self._cupy_module = cupy_module
        self._adapter_factory = adapter_factory
        self._alltoall_mode = self._resolve_alltoall_mode(alltoall_mode)
        self._adapter = None
        self._cupy = None
        self._streams: Dict[int, Any] = {}
        self._streams_lock = threading.Lock()
        self._failed = False
        self._fail_reason: Optional[str] = None
        self._local_ip = ip
        try:
            if self._own_session:
                master_ip, master_port = resolve_master_address(
                    pg_options, op="ProcessGroupNCCL"
                )
                timeout_s = resolve_timeout(None, pg_options, op="ProcessGroupNCCL")
                session = CollectiveSession(
                    master_ip=master_ip,
                    master_port=master_port,
                    rank=self._rank,
                    world_size=self._world_size,
                    backend="nccl",
                    device_id=device_id,
                    local_ip=ip,
                    timeout=timeout_s,
                    pg_options=pg_options,
                )
                self._session = session
            self._init_communicator()
        except BaseException:
            self._closed = True
            self._adapter = None
            sess = self._session
            self._session = None
            if self._own_session and sess is not None:
                try:
                    sess.close()
                except Exception:  # pragma: no cover - best effort cleanup
                    logger.exception("failed to clean up standalone NCCL session")
            raise

    # -- mode / properties -------------------------------------------------
    @staticmethod
    def _resolve_alltoall_mode(mode: Optional[str]) -> str:
        if mode is None:
            mode = os.environ.get(NCCL_ALLTOALL_MODE_ENV_KEY, "auto")
        if not isinstance(mode, str):
            raise TypeError(
                f"alltoall_mode must be a str in {_NCCL_ALLTOALL_MODES}; got "
                f"{type(mode).__name__} ({mode!r})"
            )
        value = mode.strip().lower()
        if value not in _NCCL_ALLTOALL_MODES:
            raise ValueError(
                f"alltoall_mode must be one of {_NCCL_ALLTOALL_MODES}; got {mode!r}"
            )
        return value

    @property
    def device_id(self) -> int:
        return self._device_id

    @property
    def failed(self) -> bool:
        return self._failed

    @property
    def adapter(self) -> Any:
        return self._adapter

    # -- construction ------------------------------------------------------
    def _obtain_unique_id(
        self, session: CollectiveSession, nccl_mod: Any, key: str, wait_timeout: float
    ) -> bytes:
        """Exchange the NCCL unique ID through the host store (bounded wait)."""
        store = session.store
        if store is None:
            raise RuntimeError(
                f"ProcessGroupNCCL: cannot initialize group {self.name!r}: the "
                f"session host store is not available"
            )
        try:
            if self._rank == 0:
                try:
                    uid = nccl_mod.get_unique_id()
                except Exception as e:
                    raise RuntimeError(
                        f"ProcessGroupNCCL: nccl.get_unique_id() failed while creating "
                        f"group {self.name!r}: {type(e).__name__}: {e}"
                    ) from e
                try:
                    payload = encode_nccl_id(uid)
                except (TypeError, ValueError) as e:
                    raise RuntimeError(
                        f"ProcessGroupNCCL: nccl.get_unique_id() returned an invalid "
                        f"unique ID ({type(uid).__name__}, {e})"
                    ) from e
                try:
                    store_set_bytes(store, key, payload)
                except Exception as e:
                    raise RuntimeError(
                        f"ProcessGroupNCCL: failed to publish the NCCL unique ID for "
                        f"group {self.name!r} under store key {key!r}: "
                        f"{type(e).__name__}: {e}"
                    ) from e
                return payload
            store_wait(store, [key], wait_timeout)
            try:
                raw = store_get_bytes(store, key)
            except Exception as e:
                raise RuntimeError(
                    f"ProcessGroupNCCL: failed to read the NCCL unique ID for group "
                    f"{self.name!r} from store key {key!r}: {type(e).__name__}: {e}"
                ) from e
            try:
                return encode_nccl_id(raw)
            except (TypeError, ValueError) as e:
                raise RuntimeError(
                    f"ProcessGroupNCCL: invalid NCCL unique ID payload under store "
                    f"key {key!r}: {e}"
                ) from e
        except BaseException:
            # Never let a retained traceback pin the session's host store.
            store = None
            raise

    def _init_communicator(self) -> None:
        session = self._session
        if session is None or session.closed:
            raise RuntimeError(
                f"ProcessGroupNCCL: cannot initialize group {self.name!r}: the "
                f"collective session is closed"
            )
        cupy_mod = _resolve_cupy_module(self._cupy_module)
        nccl_mod = _resolve_nccl_module(cupy_mod)
        self._cupy = cupy_mod

        key = session.make_group_key(
            "nccl", self._global_ranks, self._generation, suffix="nccl_id"
        )
        opt_timeout = (
            getattr(self._pg_options, "timeout", None)
            if self._pg_options is not None
            else None
        )
        wait_timeout = (
            session.timeout
            if opt_timeout is None
            else resolve_timeout(None, self._pg_options, op="ProcessGroupNCCL")
        )

        payload = self._obtain_unique_id(session, nccl_mod, key, wait_timeout)
        factory = self._adapter_factory or NCCLCommunicatorAdapter
        cuda = getattr(cupy_mod, "cuda", None)
        device_cls = getattr(cuda, "Device", None)
        try:
            if device_cls is not None:
                with device_cls(self._device_id):
                    adapter = factory(
                        size=self._world_size,
                        rank=self._rank,
                        comm_id=payload,
                        cupy_module=cupy_mod,
                        nccl_module=nccl_mod,
                    )
            else:
                adapter = factory(
                    size=self._world_size,
                    rank=self._rank,
                    comm_id=payload,
                    cupy_module=cupy_mod,
                    nccl_module=nccl_mod,
                )
        except Exception as e:
            raise RuntimeError(
                f"ProcessGroupNCCL: failed to initialize the NCCL communicator for "
                f"group {self.name!r} (global_ranks={self._global_ranks}, "
                f"group_rank={self._rank}, device={self._device_id}): "
                f"{type(e).__name__}: {e}"
            ) from e
        self._adapter = adapter

    # -- readiness / failure state ----------------------------------------
    def _check_ready(self, op: str) -> None:
        self._check_open(op)
        if self._failed:
            raise RuntimeError(
                f"{op}: process group {self.name!r} is unusable after an earlier "
                f"partial enqueue failure ({self._fail_reason}); destroy and recreate "
                f"the group"
            )
        if self._adapter is None:
            raise RuntimeError(
                f"{op}: process group {self.name!r} has no NCCL communicator"
            )

    def _mark_failed(self, op: str, reason: str) -> None:
        if self._failed:
            return
        self._failed = True
        self._fail_reason = f"{op}: {reason}"
        adapter = self._adapter
        try:
            if adapter is not None and getattr(adapter, "supports_abort", False):
                adapter.abort()
        except Exception:  # noqa: BLE001 - best effort abort
            logger.exception(
                "NCCL abort() after partial enqueue failure in group %r failed",
                self.name,
            )

    @contextlib.contextmanager
    def _nccl_group(self, op: str):
        """groupStart/groupEnd context manager with exception safety.

        * ``groupEnd`` is called exactly once after a successful ``groupStart``.
        * If the body raises, ``groupEnd`` is still attempted once, the original
          exception is re-raised (a ``groupEnd`` failure is attached as a note),
          and the group is marked failed + aborted when possible.
        * If ``groupEnd`` fails on the success path the group is marked failed
          and the error is raised.
        """
        adapter = self._adapter
        if adapter is None or not getattr(adapter, "supports_group", False):
            yield
            return
        try:
            adapter.group_start()
        except BaseException as exc:
            self._mark_failed(op, f"groupStart failed: {exc!r}")
            raise
        try:
            yield
        except BaseException as body_exc:
            end_exc: Optional[BaseException] = None
            try:
                adapter.group_end()
            except BaseException as exc:  # noqa: BLE001 - reported via note/failure
                end_exc = exc
            reason = f"partial enqueue failure: {body_exc!r}"
            if end_exc is not None:
                reason += f"; groupEnd also failed: {end_exc!r}"
                try:
                    body_exc.add_note(
                        f"{op}: NCCL groupEnd also failed after an enqueue error: "
                        f"{type(end_exc).__name__}: {end_exc}"
                    )
                except Exception:  # pragma: no cover - exotic exception objects
                    pass
            self._mark_failed(op, reason)
            raise
        try:
            adapter.group_end()
        except BaseException as end_exc:
            self._mark_failed(op, f"groupEnd failed: {end_exc!r}")
            raise

    # -- stream / device helpers ------------------------------------------
    def _resolve_stream(self, stream: Any, op: str) -> Any:
        resolved = validate_stream(
            stream, op=op, backend="nccl", device_id=self._device_id
        )
        if resolved is None:
            cuda = getattr(self._cupy, "cuda", None)
            resolved = getattr(getattr(cuda, "Stream", None), "null", None)
            if resolved is None:
                raise RuntimeError(
                    f"{op}: CuPy Stream.null is unavailable; pass an explicit stream"
                )
        return resolved

    def _stream_ptr(self, stream: Any, op: str) -> int:
        ptr = getattr(stream, "ptr", None)
        if ptr is None:
            raise RuntimeError(
                f"{op}: resolved stream {stream!r} has no integer 'ptr' attribute"
            )
        return int(ptr)

    def _track_stream(self, stream: Any) -> None:
        with self._streams_lock:
            self._streams[id(stream)] = stream

    def _copy_async(
        self, dst_ptr: int, src_ptr: int, nbytes: int, stream: Any, op: str
    ) -> None:
        """Device-to-device copy on the selected stream (no host round trip).

        Wrapped in ``cupy.cuda.Device(self._device_id)`` so the auxiliary copy is
        always issued on the group device; the stream object itself is the one
        the caller selected (or ``Stream.null``).
        """
        cuda = getattr(self._cupy, "cuda", None)
        runtime = getattr(cuda, "runtime", None)
        memcpy = getattr(runtime, "memcpyAsync", None)
        if not callable(memcpy):
            raise RuntimeError(
                f"{op}: cupy.cuda.runtime.memcpyAsync is required for the local "
                f"self-slice copy on the selected stream"
            )
        kind = int(getattr(runtime, "memcpyDeviceToDevice", 3))
        stream_ptr = self._stream_ptr(stream, op)
        device_cls = getattr(cuda, "Device", None)
        if device_cls is not None:
            with device_cls(self._device_id):
                memcpy(int(dst_ptr), int(src_ptr), int(nbytes), kind, stream_ptr)
        else:
            memcpy(int(dst_ptr), int(src_ptr), int(nbytes), kind, stream_ptr)

    def _synchronize_stream(self, stream: Any, timeout: Optional[float]) -> None:
        """Wait for work queued on ``stream`` (bounded polling when possible)."""
        if timeout is not None and self._cupy is not None:
            cuda = getattr(self._cupy, "cuda", None)
            event_cls = getattr(cuda, "Event", None)
            if event_cls is not None:
                try:
                    event = event_cls()
                    record = getattr(event, "record", None)
                    query = getattr(event, "query", None)
                    if callable(record) and callable(query):
                        record(stream)
                        deadline = time.monotonic() + float(timeout)
                        while not query():
                            if time.monotonic() >= deadline:
                                raise TimeoutError(
                                    f"stream did not complete within "
                                    f"{float(timeout):.3f}s while closing NCCL group "
                                    f"{self.name!r}"
                                )
                            time.sleep(0.005)
                        return
                except TimeoutError:
                    raise
                except Exception:  # pragma: no cover - fall back to synchronous wait
                    logger.debug(
                        "CUDA event polling failed during group close; falling back "
                        "to stream.synchronize()",
                        exc_info=True,
                    )
        sync = getattr(stream, "synchronize", None)
        if callable(sync):
            sync()
            return
        raise RuntimeError(
            f"cannot synchronize stream {stream!r} while closing NCCL group "
            f"{self.name!r}: no synchronize()/event support"
        )

    def _use_native_alltoall(self) -> bool:
        if self._alltoall_mode == "native":
            return True
        if self._alltoall_mode == "grouped":
            return False
        return bool(getattr(self._adapter, "supports_native_alltoall", False))

    def _close_impl(self, timeout: Optional[float]) -> None:
        errors: List[BaseException] = []
        with self._streams_lock:
            streams = list(self._streams.values())
            self._streams.clear()
        for stream in streams:
            try:
                self._synchronize_stream(stream, timeout)
            except BaseException as e:  # noqa: BLE001 - keep tearing down
                errors.append(e)
                logger.exception(
                    "failed to synchronize an NCCL stream while closing group %r",
                    self.name,
                )
        adapter = self._adapter
        self._adapter = None
        if errors and adapter is not None and getattr(adapter, "supports_abort", False):
            try:
                adapter.abort()
            except Exception:  # noqa: BLE001 - best effort
                logger.exception("NCCL abort() during close of group %r failed", self.name)
        if adapter is not None:
            close = getattr(adapter, "close", None)
            if callable(close):
                try:
                    close()
                except BaseException as e:  # noqa: BLE001
                    errors.append(e)
                    logger.exception(
                        "failed to destroy the NCCL communicator of group %r", self.name
                    )
        session = self._session
        self._session = None
        if self._own_session and session is not None:
            try:
                session.close(timeout)
            except BaseException as e:  # noqa: BLE001
                errors.append(e)
                logger.exception("failed to close standalone NCCL session")
        if errors:
            raise errors[0]

    # -- collectives -------------------------------------------------------
    def reduce(
        self,
        send_buf: Any,
        recv_buf: Any,
        op: CollectiveReduceOp = CollectiveReduceOp.SUM,
        root: Optional[int] = 0,
        stream: Optional[Any] = None,
        *,
        tag: Optional[int] = 0,
    ):
        self._check_ready("reduce")
        validate_tag(tag, op="reduce", backend="nccl")
        send, recv, reduce_op, root = validate_reduce(
            send_buf,
            recv_buf,
            op=op,
            root=root,
            backend="nccl",
            rank=self._rank,
            world_size=self._world_size,
            device_id=self._device_id,
        )
        if is_noop(send, recv):
            return
        stream_obj = self._resolve_stream(stream, "reduce")
        self._track_stream(stream_obj)
        recv_ptr = recv.ptr if recv is not None else 0
        self._adapter.reduce(
            send.ptr,
            recv_ptr,
            send.size,
            send.dtype,
            reduce_op,
            root,
            self._stream_ptr(stream_obj, "reduce"),
        )

    def allreduce(
        self,
        send_buf: Any,
        recv_buf: Any,
        op: CollectiveReduceOp = CollectiveReduceOp.SUM,
        stream: Optional[Any] = None,
        *,
        algorithm: AllReduceAlgorithm = AllReduceAlgorithm.RING,
        tag: Optional[int] = 0,
    ):
        self._check_ready("allreduce")
        validate_tag(tag, op="allreduce", backend="nccl")
        send, recv, reduce_op, _algorithm = validate_allreduce(
            send_buf,
            recv_buf,
            op=op,
            algorithm=algorithm,
            backend="nccl",
            rank=self._rank,
            world_size=self._world_size,
            device_id=self._device_id,
        )
        if is_noop(send, recv):
            return
        stream_obj = self._resolve_stream(stream, "allreduce")
        self._track_stream(stream_obj)
        self._adapter.all_reduce(
            send.ptr,
            recv.ptr,
            send.size,
            send.dtype,
            reduce_op,
            self._stream_ptr(stream_obj, "allreduce"),
        )

    def gather(
        self,
        send_buf: Any,
        recv_buf: Any,
        root: Optional[int] = 0,
        stream: Optional[Any] = None,
        *,
        tag: Optional[int] = 0,
    ):
        self._check_ready("gather")
        validate_tag(tag, op="gather", backend="nccl")
        send, recv, root = validate_gather(
            send_buf,
            recv_buf,
            root=root,
            backend="nccl",
            rank=self._rank,
            world_size=self._world_size,
            device_id=self._device_id,
        )
        if is_noop(send, recv):
            return
        stream_obj = self._resolve_stream(stream, "gather")
        self._track_stream(stream_obj)
        stream_ptr = self._stream_ptr(stream_obj, "gather")
        chunk_bytes = send.nbytes
        with self._nccl_group("gather"):
            if self._rank == root:
                assert recv is not None
                for peer in range(self._world_size):
                    dst = recv.ptr + peer * chunk_bytes
                    if peer == self._rank:
                        if chunk_bytes:
                            self._copy_async(
                                dst, send.ptr, chunk_bytes, stream_obj, "gather"
                            )
                    else:
                        self._adapter.recv(dst, send.size, send.dtype, peer, stream_ptr)
            else:
                self._adapter.send(send.ptr, send.size, send.dtype, root, stream_ptr)

    def allgather(
        self,
        send_buf: Any,
        recv_buf: Any,
        stream: Optional[Any] = None,
        *,
        tag: Optional[int] = 0,
    ):
        self._check_ready("allgather")
        validate_tag(tag, op="allgather", backend="nccl")
        send, recv = validate_allgather(
            send_buf,
            recv_buf,
            backend="nccl",
            rank=self._rank,
            world_size=self._world_size,
            device_id=self._device_id,
        )
        if is_noop(send, recv):
            return
        stream_obj = self._resolve_stream(stream, "allgather")
        self._track_stream(stream_obj)
        self._adapter.all_gather(
            send.ptr,
            recv.ptr,
            send.size,
            send.dtype,
            self._stream_ptr(stream_obj, "allgather"),
        )

    def scatter(
        self,
        send_buf: Any,
        recv_buf: Any,
        root: Optional[int] = 0,
        stream: Optional[Any] = None,
        *,
        tag: Optional[int] = 0,
    ):
        self._check_ready("scatter")
        validate_tag(tag, op="scatter", backend="nccl")
        plan, recv, root = validate_scatter(
            send_buf,
            recv_buf,
            root=root,
            backend="nccl",
            rank=self._rank,
            world_size=self._world_size,
            device_id=self._device_id,
        )
        # Root plan is a tuple of P per-peer BufferInfos whose ptr is already the
        # peer's slice (list slices or block base + peer * chunk_bytes).
        if is_noop(recv, *(plan or ())):
            return
        stream_obj = self._resolve_stream(stream, "scatter")
        self._track_stream(stream_obj)
        stream_ptr = self._stream_ptr(stream_obj, "scatter")
        chunk_bytes = recv.nbytes
        with self._nccl_group("scatter"):
            if self._rank == root:
                assert plan is not None
                for peer in range(self._world_size):
                    src = plan[peer].ptr
                    if peer == self._rank:
                        if chunk_bytes:
                            self._copy_async(
                                recv.ptr, src, chunk_bytes, stream_obj, "scatter"
                            )
                    else:
                        self._adapter.send(
                            src, recv.size, recv.dtype, peer, stream_ptr
                        )
            else:
                self._adapter.recv(recv.ptr, recv.size, recv.dtype, root, stream_ptr)

    def reduce_scatter(
        self,
        send_buf: Any,
        recv_buf: Any,
        recv_elems: List[int],
        op: CollectiveReduceOp = CollectiveReduceOp.SUM,
        stream: Optional[Any] = None,
        *,
        inplace: bool = False,
    ):
        self._check_ready("reduce_scatter")
        send, recv, counts, reduce_op = validate_reduce_scatter(
            send_buf,
            recv_buf,
            recv_elems,
            op=op,
            backend="nccl",
            rank=self._rank,
            world_size=self._world_size,
            inplace=inplace,
            device_id=self._device_id,
        )
        if is_noop(send, recv):
            return
        # validate_reduce_scatter(backend="nccl") guarantees all P counts are
        # equal, send.size == P * count and recv.size == count.
        count = counts[self._rank]
        stream_obj = self._resolve_stream(stream, "reduce_scatter")
        self._track_stream(stream_obj)
        self._adapter.reduce_scatter(
            send.ptr,
            recv.ptr,
            count,
            send.dtype,
            reduce_op,
            self._stream_ptr(stream_obj, "reduce_scatter"),
        )

    def alltoall(
        self,
        send_buf: Any,
        recv_buf: Any,
        stream: Optional[Any] = None,
        *,
        tag: Optional[int] = 0,
        mode: Optional[str] = None,
    ):
        self._check_ready("alltoall")
        validate_tag(tag, op="alltoall", backend="nccl")
        send, recv = validate_alltoall(
            send_buf,
            recv_buf,
            backend="nccl",
            rank=self._rank,
            world_size=self._world_size,
            device_id=self._device_id,
        )
        if is_noop(send, recv):
            return
        stream_obj = self._resolve_stream(stream, "alltoall")
        self._track_stream(stream_obj)
        stream_ptr = self._stream_ptr(stream_obj, "alltoall")
        chunk = send.size // self._world_size
        chunk_bytes = chunk * send.dtype.itemsize

        use_native = self._use_native_alltoall()
        if mode is not None:
            mode_value = self._resolve_alltoall_mode(mode)
            if mode_value == "native":
                use_native = True
            elif mode_value == "grouped":
                use_native = False
        if use_native:
            if not getattr(self._adapter, "supports_native_alltoall", False):
                raise NotImplementedError(
                    "alltoall: native NCCL alltoall is not exposed by this "
                    "CuPy/NCCL binding; use mode='grouped' or 'auto'"
                )
            self._adapter.all_to_all(
                send.ptr, recv.ptr, chunk, send.dtype, stream_ptr
            )
            return

        with self._nccl_group("alltoall"):
            # All sends first, then all receives (canonical NCCL grouped p2p
            # pattern; self slice copied directly on the selected stream).
            for peer in range(self._world_size):
                if peer == self._rank:
                    continue
                self._adapter.send(
                    send.ptr + peer * chunk_bytes,
                    chunk,
                    send.dtype,
                    peer,
                    stream_ptr,
                )
            for peer in range(self._world_size):
                if peer == self._rank:
                    continue
                self._adapter.recv(
                    recv.ptr + peer * chunk_bytes,
                    chunk,
                    send.dtype,
                    peer,
                    stream_ptr,
                )
            if chunk_bytes:
                self._copy_async(
                    recv.ptr + self._rank * chunk_bytes,
                    send.ptr + self._rank * chunk_bytes,
                    chunk_bytes,
                    stream_obj,
                    "alltoall",
                )

    def broadcast(
        self,
        send_buf: Any,
        recv_buf: Any,
        root: Optional[int] = 0,
        stream: Optional[Any] = None,
        *,
        tag: Optional[int] = 0,
    ):
        self._check_ready("broadcast")
        validate_tag(tag, op="broadcast", backend="nccl")
        send, recv, root = validate_broadcast(
            send_buf,
            recv_buf,
            root=root,
            backend="nccl",
            rank=self._rank,
            world_size=self._world_size,
            device_id=self._device_id,
        )
        if is_noop(send, recv):
            return
        stream_obj = self._resolve_stream(stream, "broadcast")
        self._track_stream(stream_obj)
        # Single communicator call with separate send/recv pointers.  Root sends
        # from its real send buffer (or recv buffer when send_data is None);
        # non-root passes a valid recv pointer.  No content comparison, no copy,
        # so bit patterns (including -0.0/NaN) are preserved exactly.
        recv_ptr = recv.ptr
        send_ptr = send.ptr if send is not None else recv_ptr
        self._adapter.broadcast(
            send_ptr,
            recv_ptr,
            recv.size,
            recv.dtype,
            root,
            self._stream_ptr(stream_obj, "broadcast"),
        )


__all__ = [
    "NCCL_ALLTOALL_MODE_ENV_KEY",
    "ProcessGroup",
    "ProcessGroupGloo",
    "ProcessGroupNCCL",
]
