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
"""Collective session: host store ownership, group registry and lifecycle.

The session replaces the old module-global ``_World`` object.  One
:class:`CollectiveSession` exists per initialized ``RankActor`` and owns:

* the host ``xp.rendezvous.TCPStore`` shared by all groups of the session
  (C++ TCPStore; global rank 0 is the server, ``numWorkers=world_size``),
* the per-session nonce used to namespace store keys,
* the group registry and per-group-name generation counters,
* env-var restore bookkeeping,
* an optional cached Gloo transport device,
* the closed flag and a lock guarding the registry.

Store key schema
----------------
* ``xoscar/session/nonce`` — session nonce (rank 0 writes, others wait + get).
* ``xoscar/{nonce}/{backend}/{fingerprint}/g{generation}`` — group prefix.
* ``xoscar/{nonce}/{backend}/{fingerprint}/g{generation}/nccl_id`` — NCCL unique
  ID for that group attempt.

``fingerprint`` is ``sha1(",".join(map(str, sorted(global_ranks)))).hexdigest()[:16]``.
Generation counters are per group handle name and are incremented for every
creation attempt (a failed attempt consumes its generation, so a retry never
sees a stale unique ID from the failed attempt).  Only group members take part
in a subgroup's key exchange; non-members never touch subgroup keys and never
consume its generation (the member set is part of the handle name, so
non-members can never need that counter).
"""
from __future__ import annotations

import datetime
import hashlib
import logging
import math
import numbers
import os
import secrets
import threading
from typing import Any, Dict, List, Optional, Sequence, Tuple

from ..utils import is_linux
from . import xoscar_pygloo as xp
from .common import (
    COLLECTIVE_DEVICE_ID_ENV_KEY,
    COLLECTIVE_TIMEOUT_ENV_KEY,
    RENDEZVOUS_MASTER_IP_ENV_KEY,
    RENDEZVOUS_MASTER_PORT_ENV_KEY,
)

logger = logging.getLogger(__name__)

DEFAULT_GROUP_NAME = "default"
DEFAULT_TIMEOUT_SECONDS = 300.0
SESSION_NONCE_KEY = "xoscar/session/nonce"

_MISSING = object()


class StoreTimeoutError(TimeoutError, RuntimeError):
    """Raised when a bounded host-store wait for a key (or nonce) times out."""


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------
def _positive_timeout(value: Any, *, name: str, op: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        if isinstance(value, datetime.timedelta):
            seconds = value.total_seconds()
        else:
            raise TypeError(
                f"{op}: argument '{name}' must be a positive number of seconds; "
                f"got {type(value).__name__} ({value!r})"
            )
    else:
        seconds = float(value)
    if not math.isfinite(seconds) or seconds <= 0:
        raise ValueError(
            f"{op}: argument '{name}' must be a positive finite number of seconds; "
            f"got {value!r}"
        )
    return float(seconds)


def resolve_timeout(
    timeout: Any = None,
    pg_options: Any = None,
    *,
    default: float = DEFAULT_TIMEOUT_SECONDS,
    op: str = "collective",
) -> float:
    """Resolve the collective timeout (seconds).

    Precedence: explicit ``timeout`` argument > ``pg_options.timeout`` >
    env ``COLLECTIVE_TIMEOUT`` > 300 s.  ``pg_options.timeout`` may be a number
    of seconds or a ``datetime.timedelta``.
    """
    if timeout is not None:
        return _positive_timeout(timeout, name="timeout", op=op)
    if pg_options is not None:
        opt = getattr(pg_options, "timeout", None)
        if opt is not None:
            return _positive_timeout(opt, name="pg_options.timeout", op=op)
    env = os.environ.get(COLLECTIVE_TIMEOUT_ENV_KEY)
    if env is not None and env != "":
        try:
            seconds = float(env)
        except (TypeError, ValueError):
            raise ValueError(
                f"{op}: environment variable {COLLECTIVE_TIMEOUT_ENV_KEY} must be "
                f"a positive number of seconds; got {env!r}"
            ) from None
        return _positive_timeout(seconds, name=COLLECTIVE_TIMEOUT_ENV_KEY, op=op)
    return float(default)


def resolve_master_address(
    pg_options: Any = None, *, op: str = "collective"
) -> Tuple[str, int]:
    """Resolve the rendezvous master ip/port from options or the environment."""
    master_ip = getattr(pg_options, "master_ip", None) if pg_options is not None else None
    master_port = getattr(pg_options, "master_port", None) if pg_options is not None else None
    if master_ip is None:
        master_ip = os.environ.get(RENDEZVOUS_MASTER_IP_ENV_KEY, None)
    if master_port is None:
        master_port = os.environ.get(RENDEZVOUS_MASTER_PORT_ENV_KEY, None)
    if master_ip is None or master_port is None:
        raise ValueError(
            f"{op}: cannot find master ip or port for rendezvous; set "
            f"{RENDEZVOUS_MASTER_IP_ENV_KEY}/{RENDEZVOUS_MASTER_PORT_ENV_KEY} or "
            f"pass pg_options.master_ip/master_port"
        )
    if not isinstance(master_ip, str) or not master_ip:
        raise TypeError(
            f"{op}: master ip must be a non-empty str; got {master_ip!r}"
        )
    if isinstance(master_port, bool):
        raise TypeError(f"{op}: master port must be an int in [0, 65535]; got bool")
    try:
        port = int(master_port)
    except (TypeError, ValueError):
        raise TypeError(
            f"{op}: master port must be an int in [0, 65535]; got {master_port!r}"
        ) from None
    if not 0 <= port <= 65535:
        raise ValueError(
            f"{op}: master port must be in [0, 65535]; got {port}"
        )
    return master_ip, port


def member_fingerprint(global_ranks: Sequence[int]) -> str:
    """Stable 16-hex fingerprint of the sorted global member list."""
    joined = ",".join(str(int(r)) for r in sorted(global_ranks))
    return hashlib.sha1(joined.encode("utf-8")).hexdigest()[:16]


def group_name_for(backend: str, global_ranks: Sequence[int]) -> str:
    """Handle name for a subgroup (kept identical to the baseline formula)."""
    return hashlib.sha1(
        bytes(backend + "_".join(map(str, sorted(int(r) for r in global_ranks))), "utf-8")
    ).hexdigest()


# ---------------------------------------------------------------------------
# Host store shim
# ---------------------------------------------------------------------------
# Branch A adds native ``TCPStore.set_bytes/get_bytes/delete_key`` with GIL
# release.  Until those are merged we use the baseline ``set``/``get``, which
# accept a sequence of 1-char strings for ``std::vector<char>`` and return a
# list of 1-char strings.  The shim transparently switches to the native methods
# once they are available.
def store_set_bytes(store: Any, key: str, payload: bytes) -> None:
    payload = bytes(payload)
    set_bytes = getattr(store, "set_bytes", None)
    if callable(set_bytes):
        set_bytes(key, payload)
        return
    # Baseline binding: Store::set(key, std::vector<char>) — a sequence of
    # 1-char str covers all byte values 0..255 (verified on 08f5771).
    store.set(key, [chr(b) for b in payload])


def store_get_bytes(store: Any, key: str) -> bytes:
    get_bytes = getattr(store, "get_bytes", None)
    raw = get_bytes(key) if callable(get_bytes) else store.get(key)
    if isinstance(raw, (bytes, bytearray, memoryview)):
        return bytes(raw)
    if isinstance(raw, str):
        return raw.encode("latin1")
    out = bytearray()
    for item in raw:
        if isinstance(item, str):
            if len(item) != 1:
                raise RuntimeError(
                    f"host store returned an unexpected string element for {key!r}: "
                    f"{item!r}"
                )
            out.append(ord(item))
        elif isinstance(item, (int,)):
            out.append(item & 0xFF)
        else:
            raise TypeError(
                f"host store returned an unexpected element for {key!r}: "
                f"{type(item).__name__} ({item!r})"
            )
    return bytes(out)


def store_wait(store: Any, keys: Sequence[str], timeout: float) -> None:
    """Bounded wait for ``keys``; raises :class:`StoreTimeoutError` on failure."""
    keys = list(keys)
    td = datetime.timedelta(seconds=float(timeout))
    try:
        try:
            store.wait(keys, td)
        except TypeError:
            # Very old binding without the timeout overload: fall back to the
            # store-internal timeout (configured from the same session timeout).
            store.wait(keys)
    except Exception as e:
        raise StoreTimeoutError(
            f"timed out after {float(timeout):.3f}s waiting for collective store "
            f"key(s) {keys}: {type(e).__name__}: {e}"
        ) from e


def create_host_store(
    master_ip: str,
    master_port: int,
    rank: int,
    world_size: int,
    timeout: float,
) -> Any:
    """Create the session's C++ TCPStore (global rank 0 is the server).

    Kept as a module-level factory so mock tests can substitute an in-memory
    store implementing ``set``/``get``/``wait``.
    """
    opt = xp.rendezvous.TCPStoreOptions()
    opt.port = int(master_port)
    opt.numWorkers = int(world_size)
    opt.isServer = int(rank) == 0
    opt.waitWorkers = True
    opt.timeout = datetime.timedelta(seconds=float(timeout))
    return xp.rendezvous.TCPStore(str(master_ip), opt)


# ---------------------------------------------------------------------------
# Session
# ---------------------------------------------------------------------------
class CollectiveSession:
    """Owns the host store, nonce, group registry and lifecycle of one job."""

    def __init__(
        self,
        *,
        master_ip: str,
        master_port: int,
        rank: int,
        world_size: int,
        backend: str,
        device_id: Optional[int] = None,
        local_ip: Optional[str] = None,
        timeout: Optional[float] = None,
        pg_options: Any = None,
        store: Any = None,
    ):
        if backend not in ("gloo", "nccl"):
            raise NotImplementedError(
                f"unsupported backend {backend!r}; supported backends: 'gloo', 'nccl'"
            )
        if isinstance(world_size, bool) or not isinstance(world_size, numbers.Integral):
            raise TypeError(
                f"world_size must be an int >= 1; got {type(world_size).__name__} ({world_size!r})"
            )
        world_size = int(world_size)
        if world_size < 1:
            raise ValueError(f"world_size must be >= 1; got {world_size}")
        if isinstance(rank, bool) or not isinstance(rank, numbers.Integral):
            raise TypeError(
                f"rank must be an int in [0, {world_size}); got {type(rank).__name__} ({rank!r})"
            )
        rank = int(rank)
        if not 0 <= rank < world_size:
            raise ValueError(f"rank must be in [0, {world_size}); got {rank}")
        if device_id is not None:
            if isinstance(device_id, bool) or not isinstance(device_id, numbers.Integral):
                raise TypeError(
                    f"device_id must be None or a non-negative int; got {device_id!r}"
                )
            device_id = int(device_id)
            if device_id < 0:
                raise ValueError(f"device_id must be >= 0; got {device_id}")

        timeout_s = resolve_timeout(timeout, pg_options, op="CollectiveSession")
        self._rank = rank
        self._world_size = world_size
        self._backend = backend
        self._device_id = device_id
        self._master_ip = master_ip
        self._master_port = int(master_port)
        self._local_ip = local_ip or master_ip
        self._timeout = timeout_s
        self._pg_options = pg_options
        self._lock = threading.RLock()
        self._closed = False
        self._groups: Dict[str, Any] = {}
        self._generations: Dict[str, int] = {}
        self._env_records: Dict[str, Tuple[Any, str]] = {}
        self._device: Any = None
        self._nonce: Optional[str] = None
        self._store: Any = None

        try:
            if store is None:
                try:
                    store = create_host_store(
                        master_ip=self._master_ip,
                        master_port=self._master_port,
                        rank=rank,
                        world_size=world_size,
                        timeout=timeout_s,
                    )
                except Exception as e:
                    raise RuntimeError(
                        f"failed to create the collective host TCPStore at "
                        f"{self._master_ip}:{self._master_port} (rank {rank}, "
                        f"world_size {world_size}, timeout {timeout_s:.3f}s): "
                        f"{type(e).__name__}: {e}"
                    ) from e
            self._store = store
            self._nonce = self._exchange_nonce()
        except BaseException:
            with self._lock:
                self._closed = True
                self._store = None
                self._nonce = None
            # Drop local references too: a retained exception traceback must not
            # keep the TCPStore (and its server port) alive after a failed init.
            store = None
            raise

    # -- basic properties --------------------------------------------------
    @property
    def rank(self) -> int:
        return self._rank

    @property
    def world_size(self) -> int:
        return self._world_size

    @property
    def backend(self) -> str:
        return self._backend

    @property
    def device_id(self) -> Optional[int]:
        return self._device_id

    @property
    def timeout(self) -> float:
        return self._timeout

    @property
    def master_ip(self) -> str:
        return self._master_ip

    @property
    def master_port(self) -> int:
        return self._master_port

    @property
    def local_ip(self) -> str:
        return self._local_ip

    @property
    def store(self) -> Any:
        return self._store

    @property
    def nonce(self) -> str:
        assert self._nonce is not None
        return self._nonce

    @property
    def closed(self) -> bool:
        return self._closed

    def group_names(self) -> Tuple[str, ...]:
        with self._lock:
            return tuple(self._groups)

    # -- nonce / keys ------------------------------------------------------
    def _exchange_nonce(self) -> str:
        store = self._store
        try:
            if self._rank == 0:
                nonce = secrets.token_hex(16)
                try:
                    store_set_bytes(store, SESSION_NONCE_KEY, nonce.encode("ascii"))
                except Exception as e:
                    raise RuntimeError(
                        f"failed to publish the collective session nonce under key "
                        f"{SESSION_NONCE_KEY!r}: {type(e).__name__}: {e}"
                    ) from e
                return nonce
            store_wait(store, [SESSION_NONCE_KEY], self._timeout)
            try:
                raw = store_get_bytes(store, SESSION_NONCE_KEY)
            except Exception as e:
                raise RuntimeError(
                    f"failed to read the collective session nonce from key "
                    f"{SESSION_NONCE_KEY!r}: {type(e).__name__}: {e}"
                ) from e
            try:
                nonce = raw.decode("ascii")
            except UnicodeDecodeError as e:
                raise RuntimeError(
                    f"collective session nonce under key {SESSION_NONCE_KEY!r} is not "
                    f"valid ASCII: {raw!r}"
                ) from e
            if not nonce:
                raise RuntimeError(
                    f"collective session nonce under key {SESSION_NONCE_KEY!r} is empty"
                )
            return nonce
        except BaseException:
            # Do not let a retained traceback pin the host store / server port.
            store = None
            raise

    def make_group_key(
        self,
        backend: str,
        global_ranks: Sequence[int],
        generation: int,
        suffix: Optional[str] = None,
    ) -> str:
        """Store key namespace for one group attempt."""
        key = (
            f"xoscar/{self.nonce}/{backend}/"
            f"{member_fingerprint(global_ranks)}/g{int(generation)}"
        )
        if suffix:
            key = f"{key}/{suffix}"
        return key

    def next_generation(self, group_name: str) -> int:
        """Consume and return the next generation counter for ``group_name``."""
        with self._lock:
            gen = self._generations.get(group_name, 0)
            self._generations[group_name] = gen + 1
            return gen

    def tracked_generation(self, group_name: str) -> int:
        with self._lock:
            return self._generations.get(group_name, 0)

    # -- env restore bookkeeping ------------------------------------------
    def track_env(self, key: str, written_value: str, previous_value: Any) -> None:
        """Remember a value this session wrote so ``close()`` can restore it."""
        with self._lock:
            if key in self._env_records:
                return
            self._env_records[key] = (previous_value, written_value)

    def restore_env(self) -> None:
        """Restore env vars written by this session if they still hold our value."""
        with self._lock:
            records = list(self._env_records.items())
            self._env_records.clear()
        for key, (previous, written) in records:
            if os.environ.get(key) != written:
                continue
            if previous is _MISSING or previous is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = previous

    # -- transport device (Gloo) ------------------------------------------
    def get_device(self) -> Any:
        """Return the session's shared Gloo transport device (built lazily)."""
        with self._lock:
            if self._closed:
                raise RuntimeError("collective session is closed")
            if self._device is None:
                if is_linux():
                    attr = xp.transport.tcp.attr(self._local_ip)
                    self._device = xp.transport.tcp.CreateDevice(attr)
                else:
                    if hasattr(xp, "transport_uv_available") and not xp.transport_uv_available():
                        raise RuntimeError(
                            "the Gloo libuv transport is not available in this build"
                        )
                    attr = xp.transport.uv.attr(self._local_ip)
                    self._device = xp.transport.uv.CreateDevice(attr)
            return self._device

    # -- group registry ----------------------------------------------------
    def _check_open(self, op: str) -> None:
        if self._closed:
            raise RuntimeError(
                f"{op}: the collective session is closed; call init_process_group() "
                f"again to start a new session"
            )

    def _known_groups(self) -> List[str]:
        return sorted(self._groups)

    def get(self, name: str) -> Any:
        """Return a live registered process group or raise a clear error."""
        with self._lock:
            pg = self._groups.get(name)
            known = sorted(self._groups)
            closed = self._closed
        if pg is None:
            if closed:
                raise RuntimeError(
                    f"the collective session is closed; process group {name!r} is gone"
                )
            raise ValueError(
                f"unknown process group {name!r}; available groups: "
                f"{known if known else '[] (none created)'}"
            )
        if getattr(pg, "closed", False):
            raise RuntimeError(
                f"process group {name!r} is closed; create a new group or re-initialize "
                f"the collective session"
            )
        return pg

    def has(self, name: str) -> bool:
        with self._lock:
            pg = self._groups.get(name)
            return pg is not None and not getattr(pg, "closed", False)

    def _register(self, name: str, pg: Any) -> None:
        with self._lock:
            if self._closed:
                raise RuntimeError(f"collective session is closed; cannot register {name!r}")
            self._groups[name] = pg

    def _build_group(
        self,
        name: str,
        global_ranks: Sequence[int],
        group_rank: int,
        pg_options: Any,
        generation: int,
    ) -> Any:
        global_ranks = tuple(int(r) for r in global_ranks)
        group_size = len(global_ranks)
        if self._backend == "gloo":
            from .process_group import ProcessGroupGloo

            pg = ProcessGroupGloo(
                self._local_ip,
                int(group_rank),
                group_size,
                group_name=name,
                pg_options=pg_options,
                session=self,
                global_ranks=global_ranks,
                generation=generation,
            )
        elif self._backend == "nccl":
            from .process_group import ProcessGroupNCCL

            pg = ProcessGroupNCCL(
                self._local_ip,
                int(group_rank),
                self._device_id,
                group_size,
                group_name=name,
                pg_options=pg_options,
                session=self,
                global_ranks=global_ranks,
                generation=generation,
            )
        else:  # pragma: no cover - validated in __init__
            raise NotImplementedError(f"unsupported backend {self._backend!r}")
        self._register(name, pg)
        return pg

    def create_default_group(self, pg_options: Any = None) -> Any:
        """Create (or return) the default group covering all world ranks."""
        with self._lock:
            self._check_open("create_default_group")
            pg = self._groups.get(DEFAULT_GROUP_NAME)
            if pg is not None and not getattr(pg, "closed", False):
                return pg
            self._groups.pop(DEFAULT_GROUP_NAME, None)
            global_ranks = tuple(range(self._world_size))
            generation = self.next_generation(DEFAULT_GROUP_NAME)
            options = pg_options if pg_options is not None else self._pg_options
            return self._build_group(
                DEFAULT_GROUP_NAME,
                global_ranks,
                self._rank,
                options,
                generation,
            )

    def create_subgroup(self, ranks: Sequence[int], pg_options: Any = None) -> Optional[str]:
        """Create a subgroup for ``ranks``; returns the handle or ``None`` if non-member.

        ``ranks`` are global ranks; members are sorted to derive group ranks.
        Repeating creation for the same live member set returns the same handle.
        """
        global_ranks = tuple(sorted(int(r) for r in ranks))
        with self._lock:
            self._check_open("create_subgroup")
            if self._rank not in global_ranks:
                # Non-members never touch subgroup keys or consume generations.
                return None
            if len(global_ranks) == self._world_size:
                self.create_default_group(pg_options=pg_options)
                return DEFAULT_GROUP_NAME
            name = group_name_for(self._backend, global_ranks)
            pg = self._groups.get(name)
            if pg is not None and not getattr(pg, "closed", False):
                return name
            self._groups.pop(name, None)
            generation = self.next_generation(name)
            group_rank = global_ranks.index(self._rank)
            self._build_group(name, global_ranks, group_rank, pg_options, generation)
            return name

    def drop(self, name: str) -> bool:
        """Close and unregister one group (idempotent)."""
        with self._lock:
            if self._closed:
                return False
            pg = self._groups.pop(name, None)
        if pg is None:
            return False
        pg.close()
        return True

    # -- teardown ----------------------------------------------------------
    def close(self, timeout: Optional[float] = None) -> None:
        """Full teardown: subgroups first, default last, then store/device/env.

        Idempotent.  ``timeout`` bounds stream synchronization/teardown waits;
        when omitted the session timeout is used.
        """
        with self._lock:
            if self._closed:
                return
            self._closed = True
            groups = list(self._groups.items())
            self._groups.clear()
            self._generations.clear()
        effective_timeout = self._timeout if timeout is None else timeout

        # Close subgroups first, the default group last.
        ordered = [(n, g) for n, g in groups if n != DEFAULT_GROUP_NAME]
        ordered += [(n, g) for n, g in groups if n == DEFAULT_GROUP_NAME]
        errors: List[BaseException] = []
        for name, pg in ordered:
            try:
                pg.close(timeout=effective_timeout)
            except BaseException as e:  # noqa: BLE001 - keep closing the rest
                errors.append(e)
                logger.exception("failed to close process group %r cleanly", name)
        try:
            with self._lock:
                self._store = None
                self._device = None
        finally:
            try:
                self.restore_env()
            except Exception as e:  # pragma: no cover - defensive
                errors.append(e)
                logger.exception("failed to restore collective environment variables")
        if errors:
            raise errors[0]


__all__ = [
    "CollectiveSession",
    "DEFAULT_GROUP_NAME",
    "DEFAULT_TIMEOUT_SECONDS",
    "StoreTimeoutError",
    "create_host_store",
    "group_name_for",
    "member_fingerprint",
    "resolve_master_address",
    "resolve_timeout",
    "store_get_bytes",
    "store_set_bytes",
    "store_wait",
]
