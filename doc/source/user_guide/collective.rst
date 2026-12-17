Collective communication
========================

Xoscar exposes asynchronous collective operations in ``xoscar.collective``.
They are thin wrappers around a local ``RankActor`` which owns one process
group per backend/name.  The default backend is ``"gloo"`` (CPU); ``"nccl"``
(CUDA) is available on Linux when CuPy and NCCL are installed.

The eight public operators are ``reduce``, ``allreduce``, ``gather``,
``allgather``, ``scatter``, ``reduce_scatter``, ``alltoall`` and
``broadcast``; ``barrier``, ``send``, ``recv`` and ``allgatherv`` exist only at
the low-level binding / process-group layer (``ProcessGroupGloo.allgatherv``).

Initialization::

    import asyncio
    import numpy as np
    from xoscar.collective import (
        AllReduceAlgorithm,
        CollectiveReduceOp,
        allreduce,
        init_process_group,
    )

    async def main(rank, world_size, address, master_ip, master_port):
        await init_process_group(
            rank, world_size, backend="gloo", address=address
        )
        send = np.full(4, rank + 1, dtype=np.int32)
        recv = np.empty_like(send)
        await allreduce(
            send, recv,
            op=CollectiveReduceOp.SUM,
            algorithm=AllReduceAlgorithm.BCUBE,
        )

Arguments common to all operators
---------------------------------

* ``root`` is always a **group-local rank** (``0 <= root < group_size``), not
  a global rank.  ``new_group([1, 2])`` sorts the global ranks; global rank 1
  has group rank 0 and global rank 2 has group rank 1.
* ``group_name`` defaults to ``"default"``.  ``None`` is normalized to
  ``"default"``; any other non-str value raises ``TypeError``.  Unknown or
  destroyed groups raise an error naming the group (no raw ``KeyError``).
* ``tag`` is **Gloo only** (uint32, default 0; ``None`` is treated as 0).
  NCCL has no tag matching: pass 0/``None`` with NCCL; a nonzero tag raises
  ``ValueError`` instead of being silently ignored.
* ``stream`` is **NCCL only**.  ``None`` (the default) selects
  ``cupy.cuda.Stream.null``.  An explicit stream must be a
  ``cupy.cuda.Stream`` on the group's device.  Passing a non-None stream to
  Gloo raises ``ValueError`` (Gloo is synchronous).
* ``algorithm`` is keyword-only on ``allreduce``; ``inplace`` is keyword-only
  on ``reduce_scatter`` (Gloo only).
* Existing positional argument order and the asynchronous ``await`` style are
  unchanged.  For example ``allreduce(send, recv, op, tag, group_name, stream)``
  still works, with ``algorithm`` appended as keyword-only.

Capability matrix (T17d)
------------------------

Verified against the current dtype/op maps (``common.py``), the Gloo C++
wrappers and the NCCL communicator paths:

.. list-table::
   :header-rows: 1
   :widths: 28 36 36

   * - Capability
     - ``gloo``
     - ``nccl``
   * - Buffers
     - Host NumPy arrays; raw ``bytes``/``bytearray``/``memoryview``
       (treated as 1-D ``uint8``)
     - CuPy device arrays on the group device only.  Host buffers are rejected
       with a clear error; there is no implicit host<->device copy.
   * - Layout
     - C-contiguous, native byte order
     - C-contiguous, native byte order
   * - Dtypes
     - 9 types: ``int8, uint8, int32, uint32, int64, uint64, float16,
       float32, float64``
     - Same 9 types on device
   * - Reduce ops
     - ``SUM, PRODUCT, MIN, MAX`` for all 9 dtypes; ``BAND, BOR, BXOR`` for
       integer dtypes; ``UNUSED`` rejected
     - ``SUM, PRODUCT, MIN, MAX`` only; ``BAND/BOR/BXOR/UNUSED`` rejected with
       a backend capability error (``NotImplementedError``/``ValueError``)
   * - Complex / bool / float128 / bfloat16
     - Not supported (``TypeError``).  ``alltoall`` does **not** support
       complex tensors.
     - Not supported (``TypeError``)
   * - ``reduce``
     - Equal N, any root; non-root output untouched
     - Equal N, any root; non-root output untouched
   * - ``allreduce``
     - Equal N; ``RING``/``BCUBE``/``UNSPECIFIED`` algorithms
     - Equal N; backend chooses its algorithm (``RING``/``UNSPECIFIED``
       accepted and ignored; explicit ``BCUBE`` raises ``NotImplementedError``)
   * - ``gather`` / ``allgather``
     - Equal N; receive buffer ``group_size * N`` on root / every rank
     - Same
   * - ``scatter``
     - Root: list/tuple of ``group_size`` buffers, each N.  Non-root:
       ``send_data`` ignored (``None``/``[]``/placeholder list).
     - Same list form; root may also pass one C-contiguous device block with
       ``shape[0] == group_size`` and ``size == group_size * N``.  Non-root
       ignores ``send_data``.
   * - ``reduce_scatter``
     - ``counts`` length P, ``sum(counts) == send.size``,
       ``recv.size == counts[rank]``; unequal counts allowed (e.g.
       ``[1, 2, 3]``); Linux only (uv transport on other platforms does not
       implement it)
     - Counts must be **equal on every rank** (``[n] * P``,
       ``send.size == P*n``, ``recv.size == n``); unequal counts are rejected
       before enqueueing.  ``inplace=True`` is not supported.
   * - ``alltoall``
     - Flat contiguous buffers, equal size, size divisible by P; chunks in
       peer order 0..P-1
     - Same constraints (chunks in peer order 0..P-1)
   * - ``broadcast``
     - Root source N, every rank receives N; root may pass ``send_data=None``
       (use its ``recv_data`` as source) or the exact same buffer (in-place)
     - Root source N, every rank receives N; root passes the source buffer
       (``None`` uses the receive buffer); exact same buffer allowed
   * - ``tag``
     - Supported (uint32)
     - Ignored by the backend; nonzero tag raises ``ValueError``
   * - ``stream``
     - Not supported; non-None raises ``ValueError``
     - ``None`` = null stream; explicit ``cupy.cuda.Stream`` on group device
   * - ``allgatherv``
     - Low-level ``ProcessGroupGloo.allgatherv(send, recv, counts, tag=0)``
       with unequal counts
     - Not available (no binding)

Aliasing and in-place use:

.. list-table::
   :header-rows: 1
   :widths: 26 30 44

   * - Operator
     - Legal aliasing
     - Rejected
   * - ``reduce``
     - Root: exact same buffer for send and recv
     - Root: partial overlap; non-root recv is ignored entirely
   * - ``allreduce``
     - Exact same buffer (in-place)
     - Partial overlap
   * - ``broadcast``
     - Root: ``send_data is recv_data``, or ``send_data=None``
     - Root: partial overlap
   * - ``reduce_scatter``
     - Gloo ``inplace=True``: ``recv_data`` is exactly the rank's contiguous
       slice of ``send_data`` (``recv.ptr == send.ptr +
       sum(counts[:rank])*itemsize``, ``recv.size == counts[rank]``); that
       slice of send is overwritten
     - Default ``inplace=False``: any overlap (send is never modified).
       ``inplace=True`` on NCCL: ``NotImplementedError``.  Wrong slice:
       ``ValueError``.
   * - ``gather``, ``allgather``, ``scatter``, ``alltoall``, ``allgatherv``
     - None; use separate buffers
     - Any overlap (including exact alias)

Buffer and size validation
--------------------------

Validation happens in Python **before** any native call or NCCL enqueue.  It
is shared by both backends (``xoscar.collective.utils``):

* Unsupported dtype (bool, complex, float128, bfloat16, object, ...) or
  non-native byte order: ``TypeError``.
* Strided view (step 2, negative stride, transpose), read-only output,
  wrong sizes, wrong counts, wrong root, partial overlap: ``ValueError``;
  dtype mismatches between send and recv: ``TypeError``.
* Matrices of shapes that imply the wrong element count (e.g. ``allgather``
  receive smaller than ``P*N``), indivisible ``alltoall`` sizes, wrong
  ``scatter`` slice count/length, negative/non-integer/bool counts, counts
  that do not sum to the send size, counts above ``INT32_MAX`` and
  ``size * itemsize`` overflow are all rejected before native code.
* A normal C-contiguous call is zero-copy: the pointer passed to the backend
  is the caller's array pointer (no packing, no temporary copies).
* ``reduce`` non-root and ``gather`` non-root ignore ``recv_data``: it may be
  ``None``, read-only or short and is never touched (no wild pointer is passed
  to native code).  ``broadcast`` non-root and ``scatter`` non-root ignore
  ``send_data`` completely.

Zero-length policy: after validation, a collective whose participating
buffers are all zero-length is a local no-op and makes **no** native call.
Every rank must pass zero-length consistently; a mismatch leaves peers
waiting.  For ``allgatherv`` with ``sum(counts) == 0`` and local count 0 the
call is a no-op; if the local count is 0 but the total is positive, the native
call is still made.

Completion semantics and matching responsibility
------------------------------------------------

* **Gloo**: ``await`` returns once the blocking collective has completed.
  Other Python threads can make progress while it runs, but the calling
  coroutine waits for the result.
* **NCCL**: the operation is enqueued on ``stream`` (the null stream by
  default).  ``await`` returns after enqueueing; it is **not** a device
  synchronization.  Call ``stream.synchronize()`` or wait on a CUDA event
  before reading results from the host.  The caller must keep the buffers and
  stream alive until the operation completes on the device.

Local validation cannot prove that other ranks passed the same metadata
(group, operator, dtype, sizes, counts, root, tag).  A mismatched call may
block peers until a timeout.  Issue the same collective in the same order on
every member, use timeouts and clean up the group on failure.

Allreduce algorithm selection (T07)
-----------------------------------

.. code-block:: python

    await allreduce(
        send, recv,
        algorithm=AllReduceAlgorithm.BCUBE,  # keyword-only; default RING
    )

* ``AllReduceAlgorithm.RING`` (default) and ``BCUBE`` dispatch to the
  corresponding Gloo algorithms on every group size (including non powers of
  two and subgroups).
* ``AllReduceAlgorithm.UNSPECIFIED`` is passed through to Gloo as
  ``UNSPECIFIED``, which Gloo treats like ``RING``.  It is **not** an adaptive
  or automatic algorithm choice.
* NCCL accepts ``RING``/``UNSPECIFIED`` (the NCCL backend chooses its own
  algorithm and ignores the value); an explicit ``BCUBE`` raises
  ``NotImplementedError``.
* Algorithm selection is explicit only; the library does not choose an
  algorithm based on message size.  Benchmarks (T20) report where BCUBE helps
  (small messages on Windows libuv) and where RING is preferable; keep the
  default ``RING`` unless the application selects otherwise.

Low-level allgatherv
--------------------

``ProcessGroupGloo.allgatherv(send_data, recv_data, counts, tag=0)`` is not a
top-level API.  ``counts[i]`` is the element count contributed by group rank
``i``; the local send buffer holds ``counts[group_rank]`` elements and the
receive buffer holds ``sum(counts)`` elements, concatenated in group-rank
order.  Counts must match on every rank, be non-negative ints <= ``INT32_MAX``
and satisfy ``sum(counts) == recv.size`` and ``send.size == counts[rank]``.

Groups, ownership and teardown (T15)
------------------------------------

A ``RankActor`` (created by ``init_process_group``) owns a single
``CollectiveSession``: one C++ host ``TCPStore`` (global rank 0 is the server),
a session nonce, the group registry and per-group-name generation counters.
One session is shared by the default group and every subgroup created with
``new_group``; closing a subgroup never closes the store or other groups.

.. code-block:: python

    port = ...
    await init_process_group(rank, world_size, backend="gloo")
    sub = await new_group([0, 2])              # None for non-members
    ...
    await destroy_process_group(sub)            # close only that subgroup (bool)
    await destroy_process_group()               # full session teardown (None/'default')
    await init_process_group(rank, world_size)  # re-initialise the same actor/port

* ``new_group(ranks, pg_options=None)`` must be called in the same order on all
  ranks.  Ranks are sorted to form group-local ranks; the group handle is
  reused while that member set is alive.  A full-member group returns
  ``"default"``; non-members get ``None`` and never participate in the
  subgroup's store keys or NCCL unique-ID exchange.
* ``destroy_process_group(None | "default")`` tears down subgroups first (in
  reverse creation order), then the default group, pending work, the executor,
  the workspace, the store and the session.  ``COLLECTIVE_RANK_ADDRESS`` is
  restored only if it is still the value this session wrote; a preset value is
  preserved.  ``COLLECTIVE_MASTER_IP``/``COLLECTIVE_MASTER_PORT`` are never
  modified.  After a full destroy the actor stays registered but uninitialized:
  calling ``init_process_group`` again re-initialises it (same or a new port,
  e.g. after changing ``COLLECTIVE_MASTER_PORT`` or passing
  ``pg_options.master_port``).
* ``destroy_process_group(<subgroup>)`` is idempotent: it returns ``True`` for
  members, ``False`` for non-members or an already-destroyed/unknown group.
  Every member should call it in the same order.
* ``init_process_group(..., *, pg_options=None, timeout=None)`` accepts a
  keyword-only rendezvous timeout (seconds): explicit ``timeout`` >
  ``pg_options.timeout`` > env ``COLLECTIVE_TIMEOUT`` > 300 s.  It bounds the
  host-store wait (NCCL unique-ID exchange, missing members) and the Gloo
  context timeout.  A missing member or an occupied port fails with a clear
  error within that bound and rolls back the partial session so a retry works.
* ``ProcessGroupGloo``/``ProcessGroupNCCL`` can still be constructed directly
  for tests: a directly constructed Gloo group owns a standalone session/store
  (call ``pg.close()``; share ``session=`` for additional groups in the same
  process).  ``pg.close()`` is idempotent and drains the executor before
  closing the Gloo context / NCCL communicator.
* NCCL unique IDs are exchanged through the session host store under
  ``xoscar/<nonce>/<backend>/<member fingerprint>/g<generation>/nccl_id``;
  each attempt consumes a generation, so a failed/recreated group never reuses
  a stale ID.  There is no world-size barrier in subgroup creation.

Gloo off-loop execution, ordering and cancellation (T11)
--------------------------------------------------------

Each Gloo process group owns a dedicated ordered worker thread
(``xoscar.collective.execution.SerialExecutor``).  ``RankActor``'s Gloo methods
are ``async``: they validate arguments, enqueue the blocking native call on
that group's worker and await its real completion.  The actor event loop (and
other actors in the same process) keep running while a collective blocks.

* **FIFO per group**: operations of one group execute in submission order, so
  tags/contexts stay matched and the group's scratch workspace is never reused
  by a later call before the previous native call has returned.  Different
  groups have separate contexts and workers and may progress independently.
* **Cancellation** (``asyncio.wait_for`` / ``task.cancel()``): an operation
  cancelled while still queued is never executed and does not delay the next
  item.  An operation that has already entered the native call cannot be
  interrupted: it runs to completion holding its buffers/workspace, later
  operations of that group still run after it, and the awaiting caller sees
  ``CancelledError`` (the discarded result is not delivered).  Applying a
  timeout therefore bounds the caller, not necessarily the in-flight native
  call; use a matched timeout on every rank or tear the group/session down.
* **Shutdown**: ``destroy_process_group`` / ``pg.close(timeout)`` stop new
  submissions and drain queued/in-flight work before closing native resources;
  if a drain times out, the in-flight call keeps owning its buffers and the
  teardown is reported.  Direct synchronous ``ProcessGroupGloo`` calls remain
  synchronous and do not use the worker thread.
* Blocking rendezvous (store creation, nonce/ID exchange, Gloo full-mesh) for
  ``init_process_group``/``new_group`` is also run off the actor event loop.
  Native-store ``connectFullMesh`` and TCPStore blocking calls release the GIL;
  Python-callback stores (``CustomStore``) keep the GIL because they re-enter
  Python.

Streams, CUDA events and completion (T12)
-----------------------------------------

For NCCL, ``stream`` selects the CUDA stream used for the collective and any
internal copies.  ``None`` (the default, kept for backward compatibility) is
``cupy.cuda.Stream.null``; pass ``cupy.cuda.get_current_stream()`` if the
caller wants its current stream.  A non-``Stream`` object or a stream on a
different device raises ``TypeError``/``ValueError``; it is never silently
replaced.  All arrays must live on the group's device.

NCCL calls are **enqueued**, not synchronized: ``await allreduce(...)`` returns
after enqueueing.  Establish producer/consumer dependencies with CUDA events
(the same pattern works across streams and processes); keep buffers and stream
alive until the operation has completed on the device:

.. code-block:: python

    prod = cp.cuda.Stream(non_blocking=True)
    comm = cp.cuda.Stream(non_blocking=True)
    cons = cp.cuda.Stream(non_blocking=True)
    ev_in, ev_out = cp.cuda.Event(), cp.cuda.Event()

    with prod:
        send = cp.full((16,), rank + 1, dtype=cp.float32)
        send *= 2.0
        ev_in.record()
    comm.wait_event(ev_in)                     # communication waits for input

    recv = cp.zeros((16,), dtype=cp.float32)
    await allreduce(send, recv, stream=comm)   # enqueue only
    ev_out.record(comm)

    cons.wait_event(ev_out)                    # consumer waits for output
    with cons:
        result = cp.asnumpy(recv)

No device-wide synchronization is performed per collective.  Internally, all
helper work (self-slice copies for gather/scatter/alltoall, broadcast copies
when needed) runs on the selected stream under the group's device context; no
device/stream context leaks across ``await``.  On ``close()`` the group
synchronizes the streams it used before destroying the communicator.  The
caller must keep send/recv arrays referenced until the device work completes.
Gloo is synchronous/host-only; passing a non-``None`` stream raises
``ValueError``.

Scratch workspace and in-place reduce_scatter (T08)
---------------------------------------------------

Gloo ``reduce`` (non-root scratch) and ``reduce_scatter`` (working copy) lease
scratch memory from a per-group ``xp.Workspace`` instead of allocating a fresh
vector per call.  Buffers are reused by capacity (no zero-initialisation), are
never shared between concurrent leases, and retained memory is bounded
(defaults: 64 MiB and 4 buffers per group; larger buffers are freed on
release).  ``pg.workspace_stats`` reports ``allocs``, ``reuses``, ``releases``,
``retained_bytes``, ``peak_retained_bytes``, ``peak_allocated_bytes`` and
``buffers``; ``pg.close()`` clears the pool.  The default ``reduce_scatter``
path never modifies ``send_data``.

``reduce_scatter(..., inplace=True)`` (Gloo only) is the explicit zero-copy
path: ``recv_data`` must be exactly the rank's contiguous slice of
``send_data``: ``recv_data is send_data[sum(counts[:rank]):sum(counts[:rank+1])]``
(same pointer/dtype/size).  The algorithm runs directly on ``send_data``; the
whole send buffer may be overwritten, and the result is moved (overlap-safe,
own chunk only) into that slice.  No full-size input copy or workspace lease is
used.  Any other alias or ``recv_data`` layout is rejected before the native
call.  ``inplace=True`` with NCCL raises ``NotImplementedError``; pass separate
send/recv buffers there.

NCCL data path notes (T05/T06/T09/T10/T13/T14)
----------------------------------------------

* Default and subgroup NCCL groups use the same adapter and data path: each
  group owns one ``NcclCommunicator``; the only differences are ordered
  ``global_ranks`` (for group-local ranks/roots) and its store-key namespace.
  The old ``cupyx.distributed`` private-store backend is not used.
* ``broadcast`` passes the root's real send pointer (or the receive pointer
  when ``send_data=None``) and the receiver's pointer to a single communicator
  call: no content comparison, no extra copy, and bit patterns such as
  ``-0.0``/NaN payloads are preserved.
* ``scatter`` on root accepts either a list of ``group_size`` equal arrays or
  one C-contiguous array with ``shape[0] == group_size``; pointers are formed
  as ``base + peer * chunk_bytes``.  Non-root ranks only prepare their receive
  buffer (``send_data`` may be ``None``/``[]``) and allocate no ``P*N`` block.
  ``cupy.concatenate`` is not used.
* ``gather``, ``scatter`` and ``alltoall`` use grouped send/recv with
  ``groupStart``/``groupEnd`` protected by a context manager (``groupEnd``
  runs once and the original exception is preserved).  If a partial enqueue
  fails the group is marked failed and aborted when supported; later calls on
  it raise a clear ``RuntimeError``.  Alltoall prefers a native binding when
  the installed CuPy communicator actually exposes one (runtime capability
  probe; override with env ``XOSCAR_NCCL_ALLTOALL=auto|native|grouped``),
  otherwise it uses the grouped send/recv fallback.
* NCCL ``reduce_scatter`` requires equal counts on all ranks; unequal counts
  are rejected before enqueueing (Gloo supports unequal counts on Linux).
  Supported NCCL reduce ops are ``SUM/PRODUCT/MIN/MAX`` only.  Host NumPy
  arrays are rejected on NCCL (no implicit copy); CuPy arrays are rejected on
  Gloo.
* On a single GPU, NCCL 2.32+ (verified with 2.32.7) supports multi-rank
  testing with ``NCCL_MULTI_RANK_GPU_ENABLE=1`` and all ranks using device 0;
  NCCL 2.22.3 (the CI gpu-t4 pin) does not, so the GPU tests skip with an
  explicit runtime-capability reason there unless two GPUs are visible.  This
  validates identity, data paths, streams and lifecycle; it is not a substitute
  for true multi-GPU topology testing.  On native Windows there is no NCCL
  backend; use Gloo/libuv there.

