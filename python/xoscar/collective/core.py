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
"""Public asynchronous collective communication API.

Capability matrix (T17d)
------------------------
Two backends are available:

``gloo`` (default, synchronous, CPU)
    Accepts NumPy arrays and raw bytes-like buffers (``bytes``, ``bytearray``,
    ``memoryview``; treated as 1-D ``uint8``) on the host.  Supports all nine
    dtypes ``int8, uint8, int32, uint32, int64, uint64, float16, float32,
    float64`` and the reduce operations ``SUM, PRODUCT, MIN, MAX`` for every
    dtype plus ``BAND, BOR, BXOR`` for integer dtypes.  All eight operators
    work with equal-sized buffers; ``scatter`` takes a list of one buffer per
    rank; ``reduce_scatter`` accepts unequal per-rank counts; ``alltoall``
    splits flat contiguous buffers into ``group_size`` equal chunks.  The
    low-level ``ProcessGroupGloo.allgatherv`` helper adds unequal counts.
    ``reduce_scatter`` is only available on Linux (Gloo's uv transport on
    other platforms does not implement it).

``nccl`` (CUDA)
    Accepts only CuPy device arrays on the group device (no host buffers, no
    implicit host<->device copies).  Supports the same nine dtypes and only
    ``SUM, PRODUCT, MIN, MAX``.  ``reduce_scatter`` requires equal counts on
    every rank (``counts=[n]*group_size`` with ``send.size == group_size*n``
    and ``recv.size == n``); unequal counts are rejected before enqueueing.
    ``scatter`` accepts a list of per-rank buffers or one C-contiguous device
    block with ``shape[0] == group_size``.  ``inplace=True`` reduce_scatter is
    not supported.  NCCL works on Linux with CuPy + NCCL; there is no native
    NCCL backend on Windows.

For both backends: buffers must be C-contiguous, use the native byte order
and one of the nine dtypes above.  Complex, bool, float128, bfloat16 and
other dtypes raise ``TypeError``; strided/transposed views, non-native byte
order, read-only outputs, wrong sizes/dtypes/roots/counts and unsupported
overlaps are rejected with ``TypeError``/``ValueError`` before any native
call.  A normal contiguous call is zero-copy.

Argument applicability across backends:

* ``root`` is always a **group-local** rank (``0 <= root < group_size``), not
  a global rank.
* ``group_name`` defaults to ``"default"``; ``None`` is normalized to
  ``"default"``.  Groups are created with :func:`new_group`.
* ``tag`` is Gloo-only (uint32, default 0).  NCCL ignores tags; pass 0 or
  ``None`` with NCCL, a nonzero tag raises ``ValueError``.
* ``stream`` is NCCL-only.  ``None`` means the null stream.  Passing a
  non-None stream to Gloo raises ``ValueError`` (Gloo is synchronous).
* ``algorithm`` is keyword-only on :func:`allreduce`; ``inplace`` is
  keyword-only on :func:`reduce_scatter` (Gloo only).

Completion and matching:

With Gloo, ``await`` returns once the blocking collective has completed.
With NCCL, ``await`` returns once the operation has been enqueued on the
selected stream; it is not a device synchronization, so synchronize the
stream (or wait on an event) before reading results from the host.  Every
rank in the group must call the same collective with matching metadata
(group, operation, dtype, sizes, counts, root).  Local validation cannot
detect that another rank passed different metadata: a mismatch may leave
peers waiting.  Use timeouts and clean up the group on failure.  A call whose
buffers are all zero-length is validated and returns as a local no-op without
a native call; all ranks must agree on passing zero-length buffers.

See ``doc/source/user_guide/collective.rst`` for the full capability matrix
and usage notes.
"""
import logging
import numbers
import os
from collections import defaultdict
from typing import Any, Dict, List, Optional

from .. import Actor, actor_ref
from ..context import get_context
from ..errors import ActorNotExist
from .common import (
    COLLECTIVE_DEVICE_ID_ENV_KEY,
    INVOKE_ERROR_MESSAGE,
    RANK_ADDRESS_ENV_KEY,
    AllReduceAlgorithm,
    CollectiveReduceOp,
)
from .process_group import ProcessGroup, ProcessGroupGloo, ProcessGroupNCCL
from .session import CollectiveSession, resolve_master_address, resolve_timeout
from .utils import (
    get_rank_address_via_env,
    normalize_group_name,
    validate_algorithm,
    validate_inplace,
    validate_stream,
    validate_tag,
)

logger = logging.getLogger(__name__)

_MISSING = object()


# ---------------------------------------------------------------------------
# Argument helpers
# ---------------------------------------------------------------------------
def _validate_rank_world(rank: Any, world_size: Any, *, op: str):
    if isinstance(world_size, bool) or not isinstance(world_size, numbers.Integral):
        raise TypeError(
            f"{op}: argument 'world_size' must be an int >= 1; got "
            f"{type(world_size).__name__} ({world_size!r})"
        )
    world_size = int(world_size)
    if world_size < 1:
        raise ValueError(f"{op}: argument 'world_size' must be >= 1; got {world_size}")
    if isinstance(rank, bool) or not isinstance(rank, numbers.Integral):
        raise TypeError(
            f"{op}: argument 'rank' must be an int in [0, {world_size}); got "
            f"{type(rank).__name__} ({rank!r})"
        )
    rank = int(rank)
    if not 0 <= rank < world_size:
        raise ValueError(
            f"{op}: argument 'rank' must be in [0, {world_size}); got {rank}"
        )
    return rank, world_size


def _validate_backend(backend: Any, *, op: str) -> str:
    if not isinstance(backend, str):
        raise TypeError(
            f"{op}: argument 'backend' must be a str ('gloo' or 'nccl'); got "
            f"{type(backend).__name__} ({backend!r})"
        )
    if backend not in ("gloo", "nccl"):
        raise NotImplementedError(
            f"{op}: unsupported backend {backend!r}; supported backends: 'gloo', 'nccl'"
        )
    return backend


def _resolve_device_id(backend: str, device_id: Any, *, op: str) -> Optional[int]:
    env_device_id = os.environ.get(COLLECTIVE_DEVICE_ID_ENV_KEY, None)
    if device_id is None and backend == "nccl" and env_device_id is not None:
        try:
            device_id = int(env_device_id)
        except (TypeError, ValueError):
            raise ValueError(
                f"{op}: environment variable {COLLECTIVE_DEVICE_ID_ENV_KEY} must be "
                f"a non-negative int; got {env_device_id!r}"
            ) from None
    if device_id is None:
        if backend == "nccl":
            raise ValueError(
                f"{op}: argument 'device_id' must be set (>= 0) when using the nccl "
                f"backend, or set {COLLECTIVE_DEVICE_ID_ENV_KEY} in the environment"
            )
        return None
    if isinstance(device_id, bool) or not isinstance(device_id, numbers.Integral):
        raise TypeError(
            f"{op}: argument 'device_id' must be None or a non-negative int; got "
            f"{type(device_id).__name__} ({device_id!r})"
        )
    device_id = int(device_id)
    if device_id < 0:
        raise ValueError(
            f"{op}: argument 'device_id' must be >= 0; got {device_id}"
        )
    return device_id


def _validate_timeout_options(timeout: Any, pg_options: Any, *, op: str) -> None:
    # Validate eagerly so bad values fail before any actor/store work.
    resolve_timeout(timeout, pg_options, op=op)


def _check_nccl_available(op: str) -> None:
    """Fail early (before creating store/actor) when CuPy/NCCL is unusable."""
    try:
        from .backend.nccl_backend import _resolve_cupy_module, _resolve_nccl_module

        _resolve_nccl_module(_resolve_cupy_module(None))
    except Exception as e:
        raise RuntimeError(
            f"{op}: the nccl backend is unavailable in this environment: {e}"
        ) from e


class RankActor(Actor):
    def __init__(
        self,
        rank: int,
        world: int,
        backend: str = "gloo",
        device_id: Optional[int] = None,
        pg_options: Optional[ProcessGroup.Options] = None,
        timeout: Optional[float] = None,
    ):
        _validate_rank_world(rank, world, op="RankActor")
        _validate_backend(backend, op="RankActor")
        if device_id is not None:
            if isinstance(device_id, bool) or not isinstance(device_id, numbers.Integral):
                raise TypeError(
                    f"RankActor: argument 'device_id' must be None or a non-negative "
                    f"int; got {type(device_id).__name__} ({device_id!r})"
                )
            if int(device_id) < 0:
                raise ValueError(
                    f"RankActor: argument 'device_id' must be >= 0; got {device_id}"
                )
        _validate_timeout_options(timeout, pg_options, op="RankActor")
        self._rank = int(rank)
        self._device_id = None if device_id is None else int(device_id)
        self._world = int(world)
        self._backend = backend
        self.name_to_pg: Dict[str, Dict[str, "ProcessGroup"]] = defaultdict(dict)
        self._pg_options = pg_options
        self._timeout = timeout
        self._session: Optional[CollectiveSession] = None
        self._initialized = False

    @classmethod
    def default_uid(cls):
        return "RankActor"

    # -- lifecycle ---------------------------------------------------------
    def _get_ip(self) -> str:
        return self.address.rsplit(":", 1)[0]

    def _normalize_runtime_args(self) -> None:
        self._rank, self._world = _validate_rank_world(
            self._rank, self._world, op="RankActor"
        )
        self._backend = _validate_backend(self._backend, op="RankActor")
        _validate_timeout_options(self._timeout, self._pg_options, op="RankActor")
        self._device_id = _resolve_device_id(
            self._backend, self._device_id, op="RankActor"
        )
        if self._backend == "nccl":
            _check_nccl_available("RankActor")

    def _build_session(self) -> CollectiveSession:
        master_ip, master_port = resolve_master_address(
            self._pg_options, op="init_process_group"
        )
        timeout_s = resolve_timeout(
            self._timeout, self._pg_options, op="init_process_group"
        )
        return CollectiveSession(
            master_ip=master_ip,
            master_port=master_port,
            rank=self._rank,
            world_size=self._world,
            backend=self._backend,
            device_id=self._device_id,
            local_ip=self._get_ip(),
            timeout=timeout_s,
            pg_options=self._pg_options,
        )

    async def _initialize(self) -> None:
        if self._initialized or self._session is not None:
            raise RuntimeError(
                f"RankActor at {getattr(self, 'address', '?')} is already "
                f"initialized; call destroy_process_group() before initializing again"
            )
        self._normalize_runtime_args()

        written = self.address
        previous = os.environ.get(RANK_ADDRESS_ENV_KEY, None)
        os.environ[RANK_ADDRESS_ENV_KEY] = written
        session: Optional[CollectiveSession] = None
        try:
            session = self._build_session()
            session.track_env(RANK_ADDRESS_ENV_KEY, written, previous)
            default_pg = session.create_default_group(pg_options=self._pg_options)
            self._session = session
            self._initialized = True
            self.name_to_pg = defaultdict(dict)
            self.name_to_pg[self._backend]["default"] = default_pg
        except BaseException:
            # Roll back partial initialization: close session/store, restore env,
            # leave the actor uninitialized so a retry can succeed.
            if session is not None:
                try:
                    session.close()
                except Exception:  # pragma: no cover - best effort
                    logger.exception("failed to roll back collective session")
                session.restore_env()
            else:
                if os.environ.get(RANK_ADDRESS_ENV_KEY) == written:
                    if previous is _MISSING or previous is None:
                        os.environ.pop(RANK_ADDRESS_ENV_KEY, None)
                    else:
                        os.environ[RANK_ADDRESS_ENV_KEY] = previous
            self._session = None
            self._initialized = False
            self.name_to_pg = defaultdict(dict)
            raise

    async def __post_create__(self):
        self.name_to_pg = defaultdict(dict)
        await self._initialize()

    async def __pre_destroy__(self):
        try:
            self._full_teardown()
        except Exception:  # noqa: BLE001 - never block actor removal
            logger.exception(
                "failed to tear down collective session of RankActor at %s",
                getattr(self, "address", "?"),
            )

    async def reinitialize(
        self,
        rank: int,
        world: int,
        backend: str = "gloo",
        device_id: Optional[int] = None,
        pg_options: Optional[ProcessGroup.Options] = None,
        timeout: Optional[float] = None,
    ):
        """Re-initialize an actor that was fully torn down by destroy_process_group."""
        if self._initialized or self._session is not None:
            raise RuntimeError(
                f"RankActor at {getattr(self, 'address', '?')} is already "
                f"initialized; call destroy_process_group() before initializing again"
            )
        self._rank = rank
        self._world = world
        self._backend = backend
        self._device_id = device_id
        self._pg_options = pg_options
        self._timeout = timeout
        await self._initialize()

    def _full_teardown(self) -> None:
        session = self._session
        self._session = None
        self._initialized = False
        self.name_to_pg = defaultdict(dict)
        if session is None:
            return
        try:
            session.close()
        finally:
            session.restore_env()

    def _require_session(self, op: str) -> CollectiveSession:
        if not self._initialized or self._session is None:
            raise RuntimeError(
                f"{op}: RankActor at {getattr(self, 'address', '?')} is not "
                f"initialized; call init_process_group() first"
            )
        return self._session

    # -- introspection -----------------------------------------------------
    def process_group(self, pg_name: str) -> ProcessGroup:
        name = normalize_group_name(pg_name, op="process_group")
        session = self._require_session("process_group")
        return session.get(name)

    def rank(self) -> int:
        return self._rank

    def world(self) -> int:
        return self._world

    def device_id(self):
        return self._device_id

    def backend(self) -> str:
        return self._backend

    def is_initialized(self) -> bool:
        return self._initialized

    def group_names(self) -> List[str]:
        session = self._session
        if session is None:
            return []
        return list(session.group_names())

    def session_nonce(self) -> Optional[str]:
        session = self._session
        return session.nonce if session is not None else None

    def group_info(self, pg_name: str = "default") -> Dict[str, Any]:
        """Introspection helper: plain-dict description of a live process group."""
        pg = self.process_group(pg_name)
        return {
            "name": pg.name,
            "type": type(pg).__name__,
            "rank": pg.rank,
            "world_size": pg.world_size,
            "group_size": pg.group_size,
            "global_ranks": list(pg.global_ranks),
            "generation": pg.generation,
            "closed": pg.closed,
        }

    # -- group management --------------------------------------------------
    def _normalize_group_ranks(self, ranks: Any) -> List[int]:
        world = self._world
        if ranks is None:
            # Backwards-compatible with the documented "None means all ranks".
            return list(range(world))
        if isinstance(ranks, (str, bytes, bytearray, memoryview)):
            raise TypeError(
                f"new_group: argument 'ranks' must be a sequence of global ranks "
                f"in [0, {world}); got {type(ranks).__name__} ({ranks!r})"
            )
        try:
            items = list(ranks)
        except TypeError:
            raise TypeError(
                f"new_group: argument 'ranks' must be a sequence of global ranks "
                f"in [0, {world}); got {type(ranks).__name__} ({ranks!r})"
            ) from None
        if not items:
            raise ValueError(
                f"new_group: argument 'ranks' must contain at least one global "
                f"rank in [0, {world}); got an empty sequence"
            )
        if len(items) > world:
            raise ValueError(
                f"new_group: argument 'ranks' cannot contain more ranks than "
                f"world_size = {world}; got {len(items)} ranks ({items!r})"
            )
        result: List[int] = []
        seen = set()
        for i, r in enumerate(items):
            if isinstance(r, bool) or not isinstance(r, numbers.Integral):
                raise TypeError(
                    f"new_group: argument 'ranks[{i}]' must be an int in [0, {world}); "
                    f"got {type(r).__name__} ({r!r})"
                )
            r = int(r)
            if not 0 <= r < world:
                raise ValueError(
                    f"new_group: argument 'ranks[{i}]' = {r} is illegal; expected a "
                    f"global rank in [0, {world})"
                )
            if r in seen:
                raise ValueError(
                    f"new_group: argument 'ranks' contains duplicate rank {r}; "
                    f"got {items!r}"
                )
            seen.add(r)
            result.append(r)
        return result

    def new_group(
        self,
        ranks: List[int],
        pg_options: Optional[ProcessGroup.Options] = None,
    ) -> Optional[str]:
        session = self._require_session("new_group")
        if pg_options is not None and getattr(pg_options, "timeout", None) is not None:
            _validate_timeout_options(None, pg_options, op="new_group")
        global_ranks = sorted(self._normalize_group_ranks(ranks))
        if self._rank not in global_ranks:
            # Non-members never touch subgroup keys.
            return None
        if len(global_ranks) == self._world:
            # All ranks: reuse the default group.
            default_pg = session.create_default_group(pg_options=self._pg_options)
            self.name_to_pg[self._backend]["default"] = default_pg
            return "default"
        name = session.create_subgroup(global_ranks, pg_options=pg_options)
        if name is None:
            return None
        self.name_to_pg[self._backend][name] = session.get(name)
        return name

    def destroy_process_group(self, group_name: Optional[str] = None) -> bool:
        """Destroy one subgroup or (``None``/``"default"``) the full session."""
        name = normalize_group_name(group_name, op="destroy_process_group")
        if name == "default":
            if self._session is None and not self._initialized:
                return False
            self._full_teardown()
            return True
        session = self._session
        if session is None:
            return False
        try:
            dropped = session.drop(name)
        finally:
            self.name_to_pg.get(self._backend, {}).pop(name, None)
        return bool(dropped)

    # -- collectives -------------------------------------------------------
    def _pg_for(self, op: str, pg_name: str) -> ProcessGroup:
        name = normalize_group_name(pg_name, op=op)
        if self._session is not None:
            return self._session.get(name)
        # Lightweight construction (unit tests, or an actor that has not built
        # a session yet) may provide process groups directly in name_to_pg.
        groups = self.name_to_pg.get(self._backend) or {}
        if name in groups:
            return groups[name]
        # No session and no group: _require_session raises a clear RuntimeError
        # (for example after a full destroy_process_group()).
        return self._require_session(op).get(name)

    def reduce(
        self,
        send_data: Any,
        recv_data: Any,
        op: CollectiveReduceOp = CollectiveReduceOp.SUM,
        root: Optional[int] = 0,
        tag: Optional[int] = 0,
        pg_name: str = "default",
        stream: Optional[Any] = None,
    ):
        tag = validate_tag(tag, op="reduce", backend=self._backend)
        stream = validate_stream(
            stream, op="reduce", backend=self._backend, device_id=self._device_id
        )
        pg = self._pg_for("reduce", pg_name)
        if self._backend == "gloo":
            pg.reduce(send_data, recv_data, op=op, root=root, tag=tag)
        else:
            pg.reduce(
                send_data,
                recv_data,
                op=op,
                root=root,
                stream=stream,
                tag=tag,
            )

    def allreduce(
        self,
        send_data: Any,
        recv_data: Any,
        op: CollectiveReduceOp = CollectiveReduceOp.SUM,
        algorithm: AllReduceAlgorithm = AllReduceAlgorithm.RING,
        tag: Optional[int] = 0,
        pg_name: str = "default",
        stream: Optional[Any] = None,
    ):
        tag = validate_tag(tag, op="allreduce", backend=self._backend)
        stream = validate_stream(
            stream, op="allreduce", backend=self._backend, device_id=self._device_id
        )
        algorithm = validate_algorithm(algorithm, self._backend, op="allreduce")
        pg = self._pg_for("allreduce", pg_name)
        if self._backend == "gloo":
            pg.allreduce(
                send_data, recv_data, op=op, algorithm=algorithm, tag=tag
            )
        else:
            pg.allreduce(
                send_data,
                recv_data,
                op=op,
                algorithm=algorithm,
                stream=stream,
                tag=tag,
            )

    def gather(
        self,
        send_data: Any,
        recv_data: Any,
        root: Optional[int] = 0,
        tag: Optional[int] = 0,
        pg_name: str = "default",
        stream: Optional[Any] = None,
    ):
        tag = validate_tag(tag, op="gather", backend=self._backend)
        stream = validate_stream(
            stream, op="gather", backend=self._backend, device_id=self._device_id
        )
        pg = self._pg_for("gather", pg_name)
        if self._backend == "gloo":
            pg.gather(send_data, recv_data, root=root, tag=tag)
        else:
            pg.gather(send_data, recv_data, root=root, stream=stream, tag=tag)

    def allgather(
        self,
        send_data: Any,
        recv_data: Any,
        tag: Optional[int] = 0,
        pg_name: str = "default",
        stream: Optional[Any] = None,
    ):
        tag = validate_tag(tag, op="allgather", backend=self._backend)
        stream = validate_stream(
            stream, op="allgather", backend=self._backend, device_id=self._device_id
        )
        pg = self._pg_for("allgather", pg_name)
        if self._backend == "gloo":
            pg.allgather(send_data, recv_data, tag=tag)
        else:
            pg.allgather(send_data, recv_data, stream=stream, tag=tag)

    def scatter(
        self,
        send_data: Optional[List[Any]],
        recv_data: Any,
        root: Optional[int] = 0,
        tag: Optional[int] = 0,
        pg_name: str = "default",
        stream: Optional[Any] = None,
    ):
        tag = validate_tag(tag, op="scatter", backend=self._backend)
        stream = validate_stream(
            stream, op="scatter", backend=self._backend, device_id=self._device_id
        )
        pg = self._pg_for("scatter", pg_name)
        if self._backend == "gloo":
            pg.scatter(send_data, recv_data, root=root, tag=tag)
        else:
            pg.scatter(send_data, recv_data, root=root, stream=stream, tag=tag)

    def reduce_scatter(
        self,
        send_data: Any,
        recv_data: Any,
        recv_elems: List[int],
        op: CollectiveReduceOp = CollectiveReduceOp.SUM,
        pg_name: str = "default",
        stream: Optional[Any] = None,
        *,
        inplace: bool = False,
    ):
        stream = validate_stream(
            stream, op="reduce_scatter", backend=self._backend, device_id=self._device_id
        )
        inplace = validate_inplace(inplace, self._backend, op="reduce_scatter")
        pg = self._pg_for("reduce_scatter", pg_name)
        if self._backend == "gloo":
            pg.reduce_scatter(
                send_data, recv_data, recv_elems, op=op, inplace=inplace
            )
        else:
            pg.reduce_scatter(
                send_data,
                recv_data,
                recv_elems,
                op=op,
                stream=stream,
                inplace=inplace,
            )

    def alltoall(
        self,
        send_data: Any,
        recv_data: Any,
        tag: Optional[int] = 0,
        pg_name: str = "default",
        stream: Optional[Any] = None,
    ):
        tag = validate_tag(tag, op="alltoall", backend=self._backend)
        stream = validate_stream(
            stream, op="alltoall", backend=self._backend, device_id=self._device_id
        )
        pg = self._pg_for("alltoall", pg_name)
        if self._backend == "gloo":
            pg.alltoall(send_data, recv_data, tag=tag)
        else:
            pg.alltoall(send_data, recv_data, stream=stream, tag=tag)

    def broadcast(
        self,
        send_data: Any,
        recv_data: Any,
        root: Optional[int] = 0,
        tag: Optional[int] = 0,
        pg_name: str = "default",
        stream: Optional[Any] = None,
    ):
        tag = validate_tag(tag, op="broadcast", backend=self._backend)
        stream = validate_stream(
            stream, op="broadcast", backend=self._backend, device_id=self._device_id
        )
        pg = self._pg_for("broadcast", pg_name)
        if self._backend == "gloo":
            pg.broadcast(send_data, recv_data, root, tag=tag)
        else:
            pg.broadcast(send_data, recv_data, root, stream=stream, tag=tag)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------
async def init_process_group(
    rank: int,
    world_size: int,
    backend: str = "gloo",
    device_id: Optional[int] = None,
    address: Optional[str] = None,
    *,
    pg_options: Optional[ProcessGroup.Options] = None,
    timeout: Optional[float] = None,
):
    """
    Initializes the default distributed process group, and this will also
    initialize the distributed package.

    Args:
        rank (int): Global rank of the current process (0 <= rank < world_size).
        world_size (int): Number of processes participating in the job.
        backend (str): ``"gloo"`` (default) or ``"nccl"``.
        device_id (int, optional): GPU id for the NCCL backend.  When omitted,
            ``COLLECTIVE_DEVICE_ID_FOR_AN_ACTOR`` is consulted for NCCL.
        address (str, optional): Actor address; defaults to
            ``COLLECTIVE_RANK_ADDRESS``.
        pg_options (ProcessGroup.Options, optional): master_ip/master_port/timeout
            overrides for the rendezvous host store.
        timeout (float, optional): Timeout in seconds for store waits / teardown.
            Precedence: this argument > ``pg_options.timeout`` >
            ``COLLECTIVE_TIMEOUT`` env > 300 s.

    The call also publishes the actor address in ``COLLECTIVE_RANK_ADDRESS``;
    a full ``destroy_process_group()`` restores the previous value.
    """
    rank, world_size = _validate_rank_world(rank, world_size, op="init_process_group")
    backend = _validate_backend(backend, op="init_process_group")
    _validate_timeout_options(timeout, pg_options, op="init_process_group")
    device_id = _resolve_device_id(backend, device_id, op="init_process_group")
    if backend == "nccl":
        _check_nccl_available("init_process_group")
    address = address or os.environ.get(RANK_ADDRESS_ENV_KEY, None)
    if address is None:
        raise RuntimeError(
            "Cannot decide which process to involve in the collective communication."
        )
    ctx = get_context()
    try:
        ref = await actor_ref(address=address, uid="RankActor")
    except ActorNotExist:
        ref = None
    if ref is None:
        await ctx.create_actor(
            RankActor,
            rank,
            world_size,
            backend=backend,
            device_id=device_id,
            pg_options=pg_options,
            timeout=timeout,
            address=address,
            uid="RankActor",
        )
    else:
        await ref.reinitialize(
            rank,
            world_size,
            backend=backend,
            device_id=device_id,
            pg_options=pg_options,
            timeout=timeout,
        )


async def destroy_process_group(
    group_name: Optional[str] = None, *, address: Optional[str] = None
) -> bool:
    """
    Destroys a process group or the whole collective session.

    Args:
        group_name (str, optional): ``None`` or ``"default"`` tears down the full
            session (all subgroups first, then the default group, the host store,
            and restores ``COLLECTIVE_RANK_ADDRESS``).  Any other group name closes
            only that subgroup; the default group remains usable.  Unknown group
            names are an idempotent no-op returning ``False``.
        address (str, optional): Actor address; defaults to
            ``COLLECTIVE_RANK_ADDRESS``.

    All participating ranks should call this in the same order for the same
    group.  After a full destroy the same process can call
    ``init_process_group`` again (same or different port).
    """
    name = normalize_group_name(group_name, op="destroy_process_group")
    address = address or os.environ.get(RANK_ADDRESS_ENV_KEY, None)
    if address is None:
        raise RuntimeError(INVOKE_ERROR_MESSAGE)
    ref = await actor_ref(address=address, uid="RankActor")
    return await ref.destroy_process_group(name)


async def new_group(
    ranks: List[int],
    pg_options: Optional[ProcessGroup.Options] = None,
):
    """
    Creates a new distributed group.

    This function requires that all processes in the main group (i.e. all
    processes that are part of the distributed job) enter this function, even
    if they are not going to be members of the group. Additionally, groups
    should be created in the same order in all processes.

    Args:
        ranks (list[int]): Global ranks of group members.  Ranks are sorted and
            the group-local rank is the index in that sorted list.  ``None``
            means all ranks.  The full member set returns ``"default"``.
        pg_options (ProcessGroupOptions, optional): process group options,
            e.g. ``timeout`` for the subgroup's NCCL unique-ID wait.

    Returns:
        The group handle for members, or ``None`` for non-members.
    """
    address = os.environ.get(RANK_ADDRESS_ENV_KEY, None)
    if address is None:
        raise RuntimeError(INVOKE_ERROR_MESSAGE)
    ref = await actor_ref(address=address, uid="RankActor")
    return await ref.new_group(ranks, pg_options)


async def reduce(
    send_data: Any,
    recv_data: Any,
    op: CollectiveReduceOp = CollectiveReduceOp.SUM,
    root: Optional[int] = 0,
    tag: Optional[int] = 0,
    group_name: str = "default",
    stream: Optional[Any] = None,
):
    """
    Reduces the numpy or cupy data across all machines.

    Only the process with group-local rank ``root`` receives the final result.
    Non-root ``recv_data`` is ignored (may be ``None``/read-only).

    Args:
        send_data (Any): Input of the collective.
        recv_data (Any): Output of the collective (root only).
        root (int): Group-local root rank (0 .. group_size-1).
        op (CollectiveReduceOp): Reduction operation.  NCCL supports SUM,
            PRODUCT, MIN, MAX; Gloo also supports bitwise ops for integer dtypes.
        tag (int, optional): Gloo-only tag (default 0); nonzero tags raise
            ``ValueError`` on NCCL.
        group_name (str): Process group handle; ``None`` → ``"default"``.
        stream (cupy.cuda.Stream, optional): NCCL-only stream; ``None`` means the
            null stream.  Gloo rejects a non-None stream.

    Zero-length buffers are validated and returned as a local no-op.  All ranks
    must invoke matched collectives with consistent metadata.
    """
    group_name = normalize_group_name(group_name, op="reduce")
    address = get_rank_address_via_env(RANK_ADDRESS_ENV_KEY, INVOKE_ERROR_MESSAGE)
    ref = await actor_ref(address=address, uid=f"RankActor")
    await ref.reduce(
        send_data,
        recv_data,
        op=op,
        root=root,
        tag=tag,
        pg_name=group_name,
        stream=stream,
    )


async def allreduce(
    send_data: Any,
    recv_data: Any,
    op: CollectiveReduceOp = CollectiveReduceOp.SUM,
    tag: Optional[int] = 0,
    group_name: str = "default",
    stream: Optional[Any] = None,
    *,
    algorithm: AllReduceAlgorithm = AllReduceAlgorithm.RING,
):
    """
    Reduces the numpy or cupy data across all machines so that all get the
    final result.

    Args:
        send_data (Any): Input of the collective.
        recv_data (Any): Output of the collective (may alias send_data exactly).
        op (CollectiveReduceOp): Reduction operation.
        tag (int, optional): Gloo-only tag (default 0).
        group_name (str): Process group handle; ``None`` → ``"default"``.
        stream (cupy.cuda.Stream, optional): NCCL-only stream; ``None`` means the
            null stream.
        algorithm (AllReduceAlgorithm, optional): Gloo algorithm selection
            (RING default, BCUBE supported).  NCCL accepts RING/UNSPECIFIED and
            chooses its own algorithm; BCUBE raises ``NotImplementedError``.
    """
    group_name = normalize_group_name(group_name, op="allreduce")
    address = get_rank_address_via_env(RANK_ADDRESS_ENV_KEY, INVOKE_ERROR_MESSAGE)
    ref = await actor_ref(address=address, uid="RankActor")
    await ref.allreduce(
        send_data,
        recv_data,
        op=op,
        algorithm=algorithm,
        tag=tag,
        pg_name=group_name,
        stream=stream,
    )


async def gather(
    send_data: Any,
    recv_data: Any,
    root: Optional[int] = 0,
    tag: Optional[int] = 0,
    group_name: str = "default",
    stream: Optional[Any] = None,
):
    """
    Gathers numpy or cupy data on the process with group-local rank ``root``.

    Args:
        send_data (Any): Input data.
        recv_data (Any): Output data (root only; ignored on non-root ranks).
        root (int, optional): Group-local destination rank. Default is 0.
        tag (int, optional): Gloo-only tag (default 0).
        group_name (str): Process group handle; ``None`` → ``"default"``.
        stream (cupy.cuda.Stream, optional): NCCL-only stream.
    """
    group_name = normalize_group_name(group_name, op="gather")
    address = get_rank_address_via_env(RANK_ADDRESS_ENV_KEY, INVOKE_ERROR_MESSAGE)
    ref = await actor_ref(address=address, uid=f"RankActor")
    await ref.gather(
        send_data,
        recv_data,
        root=root,
        tag=tag,
        pg_name=group_name,
        stream=stream,
    )


async def allgather(
    send_data: Any,
    recv_data: Any,
    tag: Optional[int] = 0,
    group_name: str = "default",
    stream: Optional[Any] = None,
):
    """
    Gathers numpy or cupy data from all ranks to all ranks.

    Args:
        send_data (Any): Input data (N elements per rank).
        recv_data (Any): Output data (P * N elements).
        tag (int, optional): Gloo-only tag (default 0).
        group_name (str): Process group handle; ``None`` → ``"default"``.
        stream (cupy.cuda.Stream, optional): NCCL-only stream.
    """
    group_name = normalize_group_name(group_name, op="allgather")
    address = get_rank_address_via_env(RANK_ADDRESS_ENV_KEY, INVOKE_ERROR_MESSAGE)
    ref = await actor_ref(address=address, uid=f"RankActor")
    await ref.allgather(
        send_data,
        recv_data,
        tag=tag,
        pg_name=group_name,
        stream=stream,
    )


async def scatter(
    send_data: List[Any],
    recv_data: Any,
    root: Optional[int] = 0,
    tag: Optional[int] = 0,
    group_name: str = "default",
    stream: Optional[Any] = None,
):
    """
    Scatters data from the process with group-local rank ``root`` to all ranks.

    Args:
        send_data (List[Any]): Root input: a list of P per-rank buffers, or (NCCL
            only) one C-contiguous block with ``shape[0] == P``.  Ignored on
            non-root ranks (may be ``None``/``[]``/a placeholder list).
        recv_data (Any): Output data (N elements per rank).
        root (int, optional): Group-local source rank (default 0).
        tag (int, optional): Gloo-only tag (default 0).
        group_name (str): Process group handle; ``None`` → ``"default"``.
        stream (cupy.cuda.Stream, optional): NCCL-only stream.
    """
    group_name = normalize_group_name(group_name, op="scatter")
    address = get_rank_address_via_env(RANK_ADDRESS_ENV_KEY, INVOKE_ERROR_MESSAGE)
    ref = await actor_ref(address=address, uid=f"RankActor")
    await ref.scatter(
        send_data,
        recv_data,
        root=root,
        tag=tag,
        pg_name=group_name,
        stream=stream,
    )


async def reduce_scatter(
    send_data: Any,
    recv_data: Any,
    recv_elems: List[int],
    op: CollectiveReduceOp = CollectiveReduceOp.SUM,
    group_name: str = "default",
    stream: Optional[Any] = None,
    *,
    inplace: bool = False,
):
    """
    Reduces then scatters data to all processes in a group.

    Args:
        send_data (Any): Input data (sum(counts) elements).
        recv_data (Any): Output data (counts[rank] elements).
        recv_elems (List[int]): Per-rank counts (length P).  Gloo accepts unequal
            counts; NCCL requires all P counts to be equal (T13).
        op (CollectiveReduceOp): Reduction operation.
        group_name (str): Process group handle; ``None`` → ``"default"``.
        stream (cupy.cuda.Stream, optional): NCCL-only stream.
        inplace (bool, optional): Gloo-only explicit in-place mode (T08);
            ``True`` raises ``NotImplementedError`` on NCCL.
    """
    group_name = normalize_group_name(group_name, op="reduce_scatter")
    address = get_rank_address_via_env(RANK_ADDRESS_ENV_KEY, INVOKE_ERROR_MESSAGE)
    ref = await actor_ref(address=address, uid=f"RankActor")
    await ref.reduce_scatter(
        send_data,
        recv_data,
        recv_elems,
        op,
        pg_name=group_name,
        stream=stream,
        inplace=inplace,
    )


async def alltoall(
    send_data: Any,
    recv_data: Any,
    tag: Optional[int] = 0,
    group_name: str = "default",
    stream: Optional[Any] = None,
):
    """
    Each process scatters its data to all processes in a group.

    Buffers are flat contiguous blocks split into P equal chunks in group-rank
    order.  The nine Gloo/NCCL dtypes are supported; complex dtypes are not
    supported (the old "complex tensors are supported" claim was incorrect).

    Args:
        send_data (Any): Input data.
        recv_data (Any): Output data (same size/dtype as send_data).
        tag (int, optional): Gloo-only tag (default 0).
        group_name (str): Process group handle; ``None`` → ``"default"``.
        stream (cupy.cuda.Stream, optional): NCCL-only stream.
    """
    group_name = normalize_group_name(group_name, op="alltoall")
    address = get_rank_address_via_env(RANK_ADDRESS_ENV_KEY, INVOKE_ERROR_MESSAGE)
    ref = await actor_ref(address=address, uid=f"RankActor")
    await ref.alltoall(
        send_data,
        recv_data,
        tag=tag,
        pg_name=group_name,
        stream=stream,
    )


async def broadcast(
    send_data: Any,
    recv_data: Any,
    root: Optional[int] = 0,
    tag: Optional[int] = 0,
    group_name: str = "default",
    stream: Optional[Any] = None,
):
    """
    Broadcasts data from the process with group-local rank ``root``.

    Args:
        send_data (Any): Root input.  On root, ``None`` uses ``recv_data`` as the
            source; non-root send_data is ignored.
        recv_data (Any): Output data (same element count on all ranks).
        root (int, optional): Group-local source rank. Default is 0.
        tag (int, optional): Gloo-only tag (default 0).
        group_name (str): Process group handle; ``None`` → ``"default"``.
        stream (cupy.cuda.Stream, optional): NCCL-only stream.
    """
    group_name = normalize_group_name(group_name, op="broadcast")
    address = get_rank_address_via_env(RANK_ADDRESS_ENV_KEY, INVOKE_ERROR_MESSAGE)
    ref = await actor_ref(address=address, uid=f"RankActor")
    await ref.broadcast(
        send_data,
        recv_data,
        root,
        tag,
        pg_name=group_name,
        stream=stream,
    )
