# Xoscar 集合通信修复、优化与重构 — 交付报告

> 对应交接书：`D:\workspace\xoscar-collective-handoff.md`（T01–T20，§4/§5/§6）
> 基线：`xorbitsai/xoscar` `main` = `08f5771831084e8b0ef8c4ac9ba21cc455082e8d`（2026-12-14）
> 集成分支：`collective/integration`（worktree `D:\workspace\xoscar-wt\integration`），由 lead 依次合并
> `collective/gloo-bindings`（A）、`collective/validation-and-gloo-api`（B）、
> `collective/nccl-and-lifecycle`（C）、`collective/async-executor-workspace`（D）、
> `collective/tests-ci-benchmarks`（E）及 T19 后续修复。分支/PR 栈与合并顺序见 §9（按用户要求暂未保留 PR，分支已推送 fork）。
> 本报告由 tests-bench 建立 §1/§3/§4/§5 基线；各 owner 的证据在 `D:\workspace\xoscar-wt\notes\evidence-*.md`，
> lead 在集成分支上完成候选构建/测试/benchmark 并补全 T01–T18、候选结果与签收。

## 0. 状态速览

| 范围 | 状态 | 说明 |
|---|---|---|
| T01–T18 实现 | **全部落地**（T05/T10/T12/T14 真多卡拓扑、候选 profiler 与候选 Linux 全量见 §8/§10 的明确未验证项） | 状态/提交/证据见 §2；Windows 集成测试 **274 passed / 18 skipped / 4 deselected / 1 xpassed**（2026-12-18 01:11，`71a7b30`；00:37 在 `9b417fb` 工作树同结果）。 |
| T19 测试、CI 与多 GPU 覆盖 | **完成（Windows/libuv 集成全量；Linux/TCP 各分支验证；单 GPU 多 rank NCCL 真机 2/3-rank 子组验证）**；真多卡、旧 `test_nccl.py` 重构后真机复测、WSL 集成全量待补 | 见 §3 与 §8.2：Windows 基线 27p/17s → 最终 274p/18s/4d/1xp；`test_core` Windows 原生 2/2；GPU 测试 gating 兼容 2 GPU 或单 GPU+NCCL≥2.32；CI `-m "cuda or nixl"` 收到 4 个 cuda 测试。 |
| T20 可复现 benchmark 与回归报告 | **基线 + Windows 候选已测**（full 417 行、256 MiB、overlap、T07、T08/T11/T18 专项）；Linux/NCCL 候选因 WSL GPU 事件未跑 | 见 §4、§8.3–§8.6；`python/benchmarks/` 脚本 + `results/` 原始 JSON；overlap efficiency 基线 0.05 → 候选 **~1.00**。 |
| T17e 文档/示例 | 完成：`doc/source/user_guide/collective.rst`（含生命周期/stream/executor/workspace 等 5 节新增）、`python/examples/collective_demo.py`（补 CUDA event 依赖）、pyi/存根/核心 docstring 同步 | 见 §6、§8.6。 |

**不要混淆的边界**

* 单 GPU 真机（RTX 4070 Ti SUPER 16 GB）：NCCL 数据是 **同一物理 GPU 上模拟多 rank**
  （`NCCL_MULTI_RANK_GPU_ENABLE=1`，所有 rank `Device(0)`），不是多卡拓扑；真多卡结果标为待验证。
* 基线 scatter 经过 `pg`/`api` 层的数据因 T01 被标为 `valid:false`，**不参与**任何基线/候选对比；
  `native` 层 scatter 在基线上正确且有效（见 §4.3）。候选的 38 条 `pg`/`api` scatter 全部 `valid:true`。
* **WSL 事故（诚实记录）**：在最后一轮验证时，WSL 的 GPU adapter lock（`dxgglobal_acquire_process_adapter_lock`）
  被并发 CuPy/NCCL 进程卡死，VM 内进程 D 状态、`wsl --shutdown` 失效，主机一度卡顿；用户明确要求停止
  启动/重置 WSL VM、NCCL 可用更轻量方式否则跳过。此后未再运行任何 WSL/GPU 命令。因此：
  Linux 全量证据来自合并前各分支的 WSL 运行（A/B/C/E/D 各自通过，见 §8.2），**集成分支的 WSL 全量套件与
  Linux/NCCL 候选 benchmark/profiler 未完成**；真实 NCCL 正确性证据来自事故发生前通过的
  `test_nccl_gpu.py` 2 次运行，详见 §8.2/§10。不要把这些未完成项计入“已通过”。
* 本报告 §1/§3/§4/§5 保留 tests-bench 基线阶段内容（“候选待跑”字样属于当时状态）；最终候选结果在 §8，
  签收清单在 §10。

## 1. 环境

| 项 | Windows 原生（libuv） | WSL Ubuntu-24.04（Linux TCP / GPU） |
|---|---|---|
| host | 12th Gen Intel Core i5-12600KF，10 cores / 16 logical，31.8 GB RAM | 同一主机，WSL2 8 vCPU，11 GB RAM |
| OS | Windows 11（`Windows-11-10.0.26300-SP0`） | Linux（WSL2，Ubuntu 24.04） |
| Python | 3.12.10（`D:\venvs\xoscar-dev`） | 3.12.16（`/mnt/d/venvs/xoscar-wsl`） |
| xoscar（基线） | `08f5771`，`D:\workspace\xoscar\python`（干净 main，editable 旧 build） | `08f5771`，`/mnt/d/workspace/xoscar-wt/base/python`（WSL 重建） |
| Gloo 传输 | uv/libuv（TCPStore + full mesh） | tcp（TCPStore + full mesh） |
| numpy | 2.2.6 | 见 JSON `meta`（约 2.x） |
| GPU | NVIDIA GeForce RTX 4070 Ti SUPER，16376 MiB，driver 621.01；Windows 桌面占用约 3.5 GB | 同一卡直通 WSL；CuPy 14.3.0（cupy-cuda13x）、NCCL 2.32.7（23207）、CUDA toolkit 13.5.1 |
| torch / profiler | 未安装（不影响 CPU 套件） | vllm venv torch 2.14.0+cu130，用 `notes/run_profiler_probe.sh` 的 `PYTHONPATH` 方式与 CuPy 共存 |
| 基线构建 | main 旧 build 直接可用；本 branch `setup.py build_ext --inplace` 也通过并用于测试 | base worktree 由 gpu-env 构建通过；本 branch WSL 构建/测试见 §3.4 |

重建/复现命令（本 branch Windows build，见 `DESIGN.md`）：

```powershell
cd D:\workspace\xoscar-wt\tests-bench\python
$env:TEMP='D:\tmp'; $env:TMP='D:\tmp'; $env:Path="D:\venvs\xoscar-dev\Scripts;$env:Path"
$env:CMAKE_BUILD_PARALLEL_LEVEL='8'
& 'D:\venvs\xoscar-dev\Scripts\python.exe' setup.py build_ext --inplace
```

子模块：worktree 初始为空，已用 `git submodule update --init --recursive` 初始化（fmt `c95722a`、
gloo `74cc005`、libuv `840404c`、pybind11 `f5fbe86`），未提交任何构建产物。

## 2. 任务总表（T01–T20）

> 状态列：**完成** = 实现 + 回归测试 + 本机对应平台证据；括号内为未能在单 GPU/事故环境验证的项，详见 §8/§10。
> 提交列给出主要分支提交（A=`collective/gloo-bindings`、B=`collective/validation-and-gloo-api`、
> C=`collective/nccl-and-lifecycle`、D=`collective/async-executor-workspace`、E=`collective/tests-ci-benchmarks`，
> 均在 `collective/integration` 合并；合并点见 §9）。

| 编号 | 工作 | 状态 | 主要提交（分支） | 证据入口 |
|---|---|---|---|---|
| T01 | Gloo scatter 单片计数及边界 | **完成** | `336c63d`、`94cc5ff`、`92c6d7d`、`b7dc98d`、`89f5e8f`（A）；`d4efd83`、`7cee0ef`（B） | C++ `size`=每片元素数、仅 root 校验 P 片、非 root 空指针；Python `ProcessGroupGloo.scatter` 校验并传 `recv.size`。`test_gloo_bindings_extra.py`（guard 视图/非零 root/3 rank/错误片数与长度）、`test_gloo_algorithms.py::test_gloo_scatter_per_slice_bounds`；候选复现 `candidate-t01-scatter-guard.json`：guards 保持 -1、不再写 901/902；`test_pygloo_cross_platform.py` T01 xfail→**xpass**；候选 benchmark 38/38 条 pg/api scatter 行 `valid:true`。 |
| T02 | Gloo reduce 数组释放与异常安全 | **完成** | `336c63d`（A） | 非 root 临时缓冲改 `std::unique_ptr<T[]>` / `Workspace::Lease`（RAII），root 用调用方 recvbuf 且绝不释放；异常/超时释放。`test_gloo_bindings_extra.py`：2/3 rank、非零 root、多 dtype、非 root 哨兵不变、超时后 workspace 统计正常；**ASan/LSan 实跑**：单独 ASan 构建 77 MB `xoscar_pygloo`，9 个定向测试通过且无 ASan 报告；LSan 无泄漏报告（日志见 `notes/evidence-gloo-cpp.md`）。 |
| T03 | Gloo 阻塞算子释放 GIL | **完成**（free-threaded 仅基线 3.14t 构建+冒烟；候选 3.14t 因 WSL 停止未重建） | `336c63d`、`89f5e8f`（A） | 全部阻塞集合算子加 `gil_scoped_release`（含 Linux reduce_scatter/allgatherv/barrier），send/recv 保留；`connectFullMesh(release_gil=True)` 仅显式 native store，TCPStore 构造/get_bytes/wait 释放 GIL。`test_gloo_gil.py`（进程间事件握手）Windows 36p/2s，WSL **14 passed**（含 reduce_scatter）；候选复现 `candidate-t03-gil-heartbeat.json`：recv 49、allreduce 49、barrier 49 次心跳（基线 51/0/0）；基线 WSL 3.14t 构建成功且 2-rank allreduce 冒烟通过（`gil_disabled=True`）；free-threaded 候选重建待 CI `free_threaded` job（`CI/test_free_threading.py` 已加 helper 检查）。 |
| T04 | 两后端缓冲区校验 | **完成** | `c790551`、`d4efd83`、`7cee0ef`、`106d09f`（B）；NCCL 接入 `4c9c326`（C） | `utils.py` 共享校验层（`BufferInfo`/`resolve_buffer`/各算子 `validate_*`、`is_noop`、overlap、root/counts/tag/stream/algorithm/inplace）：9 dtype、C 连续、本机字节序、只读输出、短输出、错误 root、不可整除、错误 counts、零长 no-op、溢出、dtype/op/backend 能力；spy 断言负例 **零次** native 调用，正常路径指针 == `ctypes.data`。`test_validation.py` **87 passed**；候选复现 `candidate-t04-strided.json`：strided allreduce 现在 `ValueError`（基线错误结果 `[10,-1]`）；NCCL fake-device/block-scatter/host-buffer/equal-count 用例；WSL 分支进 94 passed。 |
| T05 | NCCL 子组通信器初始化 | **完成（真多卡待验证）** | `a1c649d`、`4c9c326`、`8c831ed`（C） | 新 `CollectiveSession`：C++ TCPStore + session nonce，键 `xoscar/{nonce}/{backend}/{member fingerprint}/g{generation}/nccl_id`（generation 每次尝试递增；nonce 防同端口重建旧键）；每个默认组/子组各建自己的 `NcclCommunicator`，组内 rank 0 写 raw 128-byte ID，其余等待读取（默认组 peer 不再用局部编号）。**无 GPU mock**：`test_nccl_mock.py` 46 passed（键/读写者/peer/ID 负值与零字节 roundtrip/缺失成员超时/失败重试/非成员不参与）；**真 NCCL**：`test_nccl_gpu.py` WSL **2 passed in 41.66s**，覆盖 2-rank 默认 8 算子与 3-rank 的 `[1,2]`、`[0,2]` 子组、非零 root 广播、非成员隔离、销毁重建（单物理 GPU 3 rank 模拟，见 §8.2）；真多卡拓扑待硬件。 |
| T06 | NCCL broadcast 移除全量比较 | **完成（候选 profiler 待补）** | `4c9c326`（C） | unified broadcast 单次 `comm.broadcast(send_ptr, recv_ptr, ...)`：root 真 send 指针或 `send_data=None` 用 recv，非 root recv 指针；无 `(recv != send).any()`、无复制、无 D2H。`test_nccl_mock.py` 断言单次调用/无比较无复制；真 GPU `default_suite` 用 `-0.0`/NaN payload 位模式校验通过并断言 CuPy pool `used_bytes` 前后不变（未额外分配）；基线 CUPTI 证据 `notes/profiler_trace.json` 捕获 `cupy_not_equal__float32_float32_bool`、`cupy_cub_any_pass1/2`、`cudaDeviceSynchronize`、DtoH；**候选 profiler 因 WSL GPU 事件未采集**（代码/真机正确性证据见上）。 |
| T07 | Gloo allreduce 公开算法选项 | **完成** | `d4efd83`、`106d09f`（B）；enum 绑定 `336c63d`（A） | 公开 `allreduce(..., stream=None, *, algorithm=RING)`；旧 6 位置参数兼容；RING/BCUBE/UNSPECIFIED(0, 非自适应)+int；NCCL 接受 RING/UNSPECIFIED、BCUBE→`NotImplementedError`。`test_gloo_algorithms.py`：2/3/4 rank、子组、9 dtype、原地、tag 透传、真实 actor 测试。候选 T07 微基准（`candidate-t07-ring-bcube.json`）：16B/4KiB BCUBE P50 低 23%–57%；1MiB 三/四 rank RING 更低（BCUBE +675%/+682%）；与基线交叉区间一致 → **不启用自动阈值**，保持显式选择+RING 默认（benchmark 数据见 §8.3、§5.4）。 |
| T08 | Gloo reduce_scatter/reduce 临时内存 | **完成** | `336c63d`（A）；`9b417fb`（D 集成） | 新 `Workspace`（线程安全 lease、按容量复用、无清零、默认 64 MiB/4 buffer、`clear()`、`stats()`）；`xp.reduce/reduce_scatter(..., workspace=)`；`inplace=True` 零全量拷贝路径（仅 memmove 本 rank 分片，校验 recv 必须是 rank slice，默认路径输入不变）。`test_gloo_bindings_extra.py`/`test_workspace_integration.py`：reduce 1024 int32 非 root 8 次调用 **allocs=1, reuses=7, retained=4096**；交替 4 KiB/16 KiB 多 dtype、按组隔离、异常恢复、close 释放；ASan 覆盖；Linux 等长/变长 `[1,2,3]` 与 inplace（WSL 分支 21p + 94p 中覆盖；D 新增 23 项 WSL 测试通过含 Linux reduce_scatter）。算法实例每次重建（绑定 ptrs/slots/peer buffers，安全原因记录在 pyi/报告）；只复用 workspace。 |
| T09 | NCCL scatter 去除重复拼接 | **完成** | `4c9c326`（C） | root 接受 P 片 list 或 `shape[0]==P` 连续块（`base + peer*chunk_bytes` 指针算术），grouped send/recv + 选定 stream 上 self `memcpyAsync`；非 root 仅接收、忽略 send、不分配 P×N、不调用 `cupy.concatenate`。`test_nccl_mock.py` 拦截 `concatenate` 断言 0 次/记录指针/异常时 `groupEnd` 平衡；真 GPU `default_suite` 的 list+block scatter 结果正确且 CuPy pool `used_bytes` 前后相等（无整组分配）；候选 benchmark 的所有 scatter 行有效（§8.4）。 |
| T10 | NCCL 默认组/子组统一实现 | **完成（真多卡待验证）** | `4c9c326`（C） | 删除全局 `_world`/`_is_world` 与 `cupyx.distributed` 私有 `_store/_store_actions/_klv_utils` 依赖；默认组与子组都走同一 `NCCLCommunicatorAdapter` + 同一 8 算子数据路径；NCCL dtype/op 映射改为惰性（`common.nccl_dtype_map*`），**无 CuPy 可导入运行 Gloo**，CuPy 存在但无 NCCL 时可导入、NCCL 调用给出清晰错误（mock 测试 + Windows 无 CuPy 实测）；真实 GPU 默认组与 `[1,2]/[0,2]` 子组同套用例通过。 |
| T11 | Gloo 通信移出 Actor 事件循环 | **完成** | `0533ab3`（D phase1）、`9b417fb`（D phase2） | `execution.SerialExecutor`：每 Gloo PG 专属有序守护线程；`RankActor` 8 算子改 `async`，Gloo 经 `pg.submit()` 真异步等待、NCCL 直接入队；`init/new_group/reinitialize` 阻塞段经 `_to_thread`（C++ 释放 GIL）；排队取消不执行、在途取消失败仍按 FIFO 完成并保活缓冲，close 先 drain。测试 `test_actor_collective_async.py` 8 项 + `test_execution.py` 24 项：同进程独立 Actor ping、心跳、延迟 peer、取消/超时/异常/关闭/重建。证据：rank1 延迟 1.2 s，rank0 心跳 **88 ticks/1.226 s**，事件循环 lag P50 5.4 ms / **P95 20.6 ms** / max 22.0 ms，5 次独立 Actor ping **0.32–0.67 ms**；overlap efficiency 基线 0.05 → 候选 **0.996–1.005**（§8.5）；16B allreduce 公开入口 P50 598.8 µs（T11 线程交接+调度约 +100–110 µs 已知成本，见 §8.5/§10）。 |
| T12 | NCCL stream 和完成语义 | **完成（候选 profiler 待补）** | `4c9c326`（C） | 统一 stream 解析：`None`→`Stream.null`（保留兼容，文档说明），显式必须为同设备 `cupy.cuda.Stream`（TypeError/ValueError，不静默回退）；辅助 CuPy 拷贝在 `Device(device_id)` + 选定 stream 上下文内；无每调用设备同步；跟踪使用过的 stream，`close()` 前同步；无临时 P×N 数组；提供 CUDA event 依赖示例。`test_nccl_mock.py` stream 参数/无 sync/close 同步；真 GPU `stream_suite`（producer stream→event→comm→event→consumer）通过；非阻塞 stream 下全 8 算子通过；`python/examples/collective_demo.py` 已补事件依赖。候选 profiler（`profile_collective.py`）因 WSL 停止未采集。 |
| T13 | NCCL reduce_scatter 等长约束 | **完成** | `c790551`/`d4efd83`（B 校验）+ `4c9c326`（C 接入） | 共享 `validate_counts` 对 NCCL 要求 P 项相等且 `send.size==P*count`、`recv.size==count`，非法（`[2,3,5]`/空/长度/负数/非整/总数/输出容量）在入队前 ValueError；Gloo 保持变长。mock 15 个非法用例 zero enqueue；真 GPU `default_suite` 校验合法 `[2]*P` 并拒绝不等长/inplace；WSL Gloo `[1,2,3]` 通过。 |
| T14 | NCCL alltoall 分发与分组安全 | **完成（native 仅能力门控/mock）** | `4c9c326`（C） | 先校验两端布局，再按 `base + peer*chunk_bytes` 计算指针；grouped send/recv 按 peer 顺序；`groupStart/groupEnd` 上下文管理器保证 end 恰一次、保留原异常、部分入队失败标记 failed 并 abort（支持时），后续调用清晰 RuntimeError；支持 mode `auto|native|grouped`/env `XOSCAR_NCCL_ALLTOALL`。**CuPy 14.3 `NcclCommunicator` 无 `allToAll`**（运行时探测）；native 路径 mock 验证，真机走 grouped。真 GPU 2/3 rank 的 2-D/3-D alltoall 数据 `1000*src+10*dst+index` 全块校验通过。候选 profiler（native vs grouped）未采集。 |
| T15 | 通信组与资源生命周期 | **完成（真多卡销毁重建待验证）** | `4c9c326`、`8c831ed`（C） | `CollectiveSession` 拥有 store/组表/代次/env 恢复/closed；`destroy_process_group(group_name=None,*,address=None)`：`None/"default"` 全量（先子组→默认→executor→workspace→context/comm→store→env），指定子组只关该组（幂等 bool）；`init_process_group` 对已销毁 actor 复用 `reinitialize`（同端口/换端口/`pg_options.master_port`），active 再 init→RuntimeError；`__pre_destroy__`/`__post_create__` 回滚；仅恢复本会话写入且仍匹配的 `COLLECTIVE_RANK_ADDRESS`。`test_group_lifecycle.py` **11 passed**（Windows 与 WSL 均过）：多组/销毁单组/默认继续/全销毁/重复/失败重试/占用端口/缺失成员超时/actor 销毁重建/4 轮 init-destroy 线程句柄计数/env 预设/参数策略；真 GPU 销毁+同端口重建通过。 |
| T16 | Gloo C++ dtype 分发与单指针接口 | **完成** | `336c63d`（A） | 单一 `dispatchDataType` 模板替换 11 个 wrapper 的 9-case switch（含 allreduce/reduce/allgather(v)/gather/scatter/broadcast/all_to_all/send/recv/reduce_scatter）；allreduce 用 `setInput/setOutput` 单指针；未知 dtype→ValueError；枚举值不变。`test_gloo_bindings_extra.py` 全 9 dtype sweep；ASan；小包绑定开销可由 benchmark `native` 行核对（§8.4）。 |
| T17a | allgatherv | **完成** | `336c63d`、`92c6d7d`（A）+ `d4efd83`（B PG helper） | `xp.allgatherv(..., tag=0, counts=None)` 使用 `gloo::AllgathervOptions`，`size`=本地发送数（==counts[rank]）；旧等长调用保留；长度/非负/总数/溢出/零片校验；`ProcessGroupGloo.allgatherv` 低层 helper（非顶层 API）。`test_pygloo_cross_platform.py::test_allgatherv_with_counts` WSL 通过（含 `[1,2,3]`），Windows 跳过说明（libuv 无 reduce_scatter 无关；allgatherv Windows 也通过）。 |
| T17b | 算法枚举名 | **完成** | `336c63d`（A） | `AllreduceAlgorithm.UNSPECIFIED=0`、RING、BCUBE，保留 `SUM` 别名；不 `export_values()` 覆盖 `xp.SUM`（`xp.SUM == xp.ReduceOp.SUM`）；`common.AllReduceAlgorithmMappingGloo` 全成员；`test_gloo_bindings_extra.py` 覆盖 Python 枚举/pybind/模块符号/T07 透传。 |
| T17c | 位运算 | **完成** | `336c63d`（A） | 整数 dtype 的 BAND/BOR/BXOR 在 reduce/allreduce（`if constexpr` 自定义 Reducer）与 Linux reduce_scatter（`gloo::ReductionFunction<T>(CUSTOM,...)`）实现；浮点/UNUSED 清晰报错；NCCL 不支持拒绝。测试按 signed/unsigned int8/32/64 与 NumPy 对照 + 浮点错误 + UNUSED。 |
| T17d | 能力矩阵 | **完成** | `d4efd83`（B）+ `4c9c326`（C） | `core.py` 模块 docstring + `collective.rst` 能力矩阵：9 dtype、Gloo 7 ops、NCCL 4 ops、complex/bool/float128 不支持、alltoall 无复数、Gloo scatter list only、NCCL 等长 reduce_scatter、tag/stream 归属、inplace 归属、原生 alltoall 能力探测。与实际映射/测试一致。 |
| T17e | 签名与入口一致 + 示例/文档 | **完成** | `92c6d7d`（A pyi）、`d4efd83`（B core/__init__/docs）、`f6621b5`、`492242f`（E/lead 示例+文档补全） | `xoscar_pygloo.pyi` 全量更新（scatter list、counts、Workspace、inplace、GIL、release_gil、bytes、Linux 限制、tag/root/完成语义）；公开签名/存根/`__init__` 导出/文档一致；`collective.rst` 追加 5 节（生命周期/off-loop/CUDA stream/workspace/NCCL 数据路径）；`collective_demo.py` 补 producer→event→comm→event→consumer 依赖；`test_argument_policy.py`：旧位置调用全通过、错误参数（NCCL 非零 tag、Gloo stream、NCCL inplace/BCUBE、未知组、group_name None/invalid）在候选严格报错。 |
| T18 | 入口与 ActorRef 获取开销 | **完成（保留有界本地缓存）** | `9b417fb`（D） | 全公共入口走 `_get_rank_actor_ref()`（单次 env 读取 + 规范化/校验 + 查找）；有界 LRU(8) 本地-only `LocalActorRef` 缓存，key `(pid, loop 身份, context 身份, address, session generation)`，仅当本进程有存活 RankActor generation token 时启用；`_initialize`/`_full_teardown`/actor 销毁/reinit 失效；fork/closed-loop/context/非本地 ref/monkeypatch 绕过。`test_entry_cache.py` 11 passed：命中、销毁+同/新端口重建、loop/context 变更、stale generation、closed loop、pid、LRU、bypass。收益（cache-hot vs 清空缓存）：P50 降 0–14.2%（均值≈8%），配对中位 6.2–66.2 µs；基线 T18（`baseline-t18-entry-layering.json`）的“父进程→本地 actor_ref 0.41 ms/public 1.86 ms”实为**跨进程 RPC**（数组反序列化为只读，候选 T04 校验正确拒绝，故不可作为本地入口基线；本地实测见 `notes/evidence-async.md`：env 0.2 µs、本地 actor_ref 1.4–2.2 µs、本地 public 16B 基线 ~358 µs vs 缓存后 ~340 µs）。 |
| T19 | 测试、CI 与多 GPU 覆盖 | **完成（真多卡/旧 test_nccl 真机复测/WSL 集成全量待补）** | `5fc1138`、`f6621b5`（E）、`d8c0792`（C）、`9b417fb`（D） | 交叉平台 helper/TCPStore store/动态端口/超时清理；`test_core.py` Windows 2/2 通过；`test_pygloo_cross_platform.py`；`test_argument_policy.py`；CI `-m "cuda or nixl"` 收集 4 个 cuda 测试（`test_argument_policy` NCCL、`test_nccl.py::test_collective`、`test_nccl_gpu` 2 项）；`test_nccl_gpu` 单 GPU 需 NCCL≥2.32，gpu-t4 的 NCCL 2.22.3 或双 GPU 条件运行；`CI/test_free_threading.py` 加 helper 检查。**Windows 最终：274 passed / 18 skipped / 4 deselected / 1 xpassed（129.5 s）**；各分支 WSL 结果与事故见 §8.2。 |
| T20 | 可复现 benchmark 与回归报告 | **完成（Windows 基线+候选、256MiB、overlap、T07、T08/T11/T18；Linux/NCCL 候选未跑）** | `24c871c`、`191a347`、`1b3bc67`（E）+ 候选结果提交（integration） | `benchmark_collective.py`（3 层/7 算子/2·3·4·8 rank/16B–256MiB/P50·P95·带宽·per-rank·慢 rank·分配·actor ping·overlap/CUDA event/正确性）、`compare_collective.py`、`profile_collective.py`、`README.md`、`results/` 基线+candidate+delta+repro JSON；报告 §4 基线、§8.3–§8.5 候选；T06/T09/T12/T14 profiler 候选因 WSL 停止未采集（基线 CUPTI + 真机 pool/位模式/stream 测试为准，明确列为残余）。 |


## 3. T19 — 测试基础设施、跨平台覆盖与 CI

### 3.1 新增/修改文件

| 文件 | 内容 |
|---|---|
| `python/xoscar/collective/tests/_helpers.py`（新） | `find_free_port` / `unused_tcp_port` / `unused_tcp_port_factory`；`run_ranks` 多进程 spawn runner（统一 deadline、逐 rank 退出码、stdout/stderr/异常日志捕获、失败时 finally terminate/kill、日志保留与错误聚合 `RankRunError`）；`make_tcp_store` / `make_gloo_context`（TCPStore + PrefixStore + Linux TCP / Windows libuv 自动选择）；`collective_env` 环境构造；惰性 CuPy/NCCL/GPU 能力探测 `detect_capabilities`（不安装 CuPy 也可调用）、`require_cuda`（`cuda` marker + 运行时 skip 理由）、`gloo_transport` 等。 |
| `python/xoscar/collective/tests/conftest.py`（新） | 本地覆盖 `unused_tcp_port` / `unused_tcp_port_factory` fixture（不依赖 pytest-asyncio 版本）。 |
| `python/xoscar/collective/tests/test_core.py` | 去掉 `@require_unix` 与固定端口 25001；使用动态端口；scatter 使用 **P·N 大小的 guard-backed 视图**（旧 `sum(slice sizes)` 路径读取/写入都落在自己的分配内，基线安全；只断言有效前 N 元素；T01 回归在别处）。Windows 原生直接运行。 |
| `python/xoscar/collective/tests/test_pygloo_cross_platform.py`（新） | 基于 TCPStore 的全算子跨平台低层测试：allreduce（RING/BCUBE/UNSPECIFIED 可用时）+ barrier、reduce(root=1)/gather(root=2)/allgather、scatter（guard 视图，binding 层两种平台均安全）、broadcast(root=1)+send/recv 双向、all_to_all、allgatherv 等长；`allgatherv(counts)`（T17a）与 Linux `reduce_scatter` 按能力 skip；`test_process_group_scatter_guards_t01` 用 guard 视图安全复现 T01：基线 `XFAIL`、候选 `XPASS`；另含 helper 不依赖 CuPy / binding 存在性 smoke。 |
| `python/xoscar/collective/tests/test_pygloo_tcp_store.py` | 全部 25001 固定端口改为动态端口；移除 gather/reduce/all_to_all 上的 `@require_unix`（TCPStore 在 Windows 可用）；保留 Linux `reduce_scatter` 的 `@require_linux`。 |
| `python/xoscar/collective/tests/test_pygloo_threading.py` | 未改代码；在 Windows 上验证全部通过（含 GIL 释放/错误/超时 8 项）。 |
| `python/xoscar/collective/tests/test_rendezvous.py` | 未改；Windows 仅 FileStore 用例 skip（`FileStore is unsupported on Windows`），HTTP/TCP/Custom/Prefix/Context 用例通过。 |
| `python/xoscar/collective/tests/test_argument_policy.py`（新，T17e） | 旧位置参数调用兼容（8 个算子，在基线与候选都应通过）；候选上严格断言错误参数（`group_name=None→default`、未知 group、Gloo `stream`、非法 root/counts/algorithm、`new_group` 非法输入、NCCL 非零 tag/inplace/BCUBE）按能力检测运行；NCCL 项标 `cuda` 并在设备/环境不足时给出具体 skip 理由。 |
| `python/xoscar/collective/tests/__init__.py` | `_join_all` 增加统一 deadline + terminate/kill 清理与退出码断言（原实现无超时，一个 rank 失败会永久挂起）。 |
| `python/pyproject.toml` | 注册 `collective`、`unix`、`linux`、`windows` pytest markers（原先只有 `cuda`/`nixl`，`require_unix` 会报 UnknownMarkWarning）。 |
| `.github/workflows/python.yaml` | 仅加注释说明 GPU job 的 `-m "cuda or nixl"` 选择器覆盖 collective NCCL 测试（运行时按 GPU 数 skip），CPU mock 测试不带 `cuda` 进入普通 job；矩阵/命令未改。 |
| `CI/test_free_threading.py` | 新增 `test_collective_helpers_detect_free_threaded_build`：free-threaded 解释器下 `_helpers.detect_capabilities()` 识别 `free_threaded=True`、传输选择正确、未重新启用 GIL（不需要 CuPy）。 |

### 3.2 平台/类型测试矩阵与基线结果（Windows 原生，Python 3.12.10）

**环境**：`PYTHONPATH=D:\workspace\xoscar-wt\tests-bench\python`（本 branch = 基线 `08f5771` 代码 + 本分支测试/构建）；
运行目录 `D:\workspace\xoscar-wt\tests-bench`。

| 套件 | 命令 | 基线原始（未改测试） | 本分支（改后） |
|---|---|---|---|
| 全部 collective（非 cuda） | `python -m pytest python/xoscar/collective/tests -m "not cuda" -q -rs -rxX --timeout=180` | `27 passed, 17 skipped, 1 deselected`（61.6s；test_core/test_pygloo 被 `@require_unix` 跳过，端口固定 25001） | **`39 passed, 14 skipped, 1 deselected, 1 xfailed`**（67.75s） |
| `test_core.py`（3 ranks 端到端 8 ops） | `-q -rs --timeout=180` | 2 skipped（`only unix is supported`） | **2 passed**（5.53s；Windows 原生，无 skip；reduce_scatter 在 Windows 按 `is_linux()` 不执行，Linux 上执行） |
| `test_pygloo_cross_platform.py`（新） | 同上 | — | 7 passed, 2 skipped, 1 xfailed（与 threading 8 passed 合计 15 passed/2 skipped/1 xfailed，22.9s；skip=allgatherv counts(T17a 未合入)、Linux reduce_scatter；xfail=T01 guard） |
| `test_pygloo_threading.py` | 同上 | （Windows 原已可跑） | 8 passed（GIL send/recv 4 + 错误回传 2 + 连接超时 2） |
| `test_pygloo_tcp_store.py` | 同上 | 5 tests skipped（`@require_unix` x4 + Linux x1）→ 原 Windows 有效 5 passed | **10 passed, 1 skipped**（仅原 Linux reduce_scatter） |
| `test_rendezvous.py` | 同上 | 通过（仅 FileStore skip） | 通过（仅 FileStore skip） |
| `test_argument_policy.py`（新，T17e） | 同上 | — | 旧位置参数兼容 passed；Gloo 参数策略 1 skipped（基线无 T04 校验层，合理 skip）；NCCL 项 deselected（非 cuda 运行）/ cuda 运行 skip 理由具体 |

跳过原因明细（本分支 Windows 全量）：`reduce_scatter`（非 Linux，共跨文件）+ `allgatherv counts`（T17a 未合入）+
`test_rendezvous` FileStore（Windows 不支持）+ `test_argument_policy` 校验层（基线无 T04）等；具体字符串见命令 `-rs` 输出与
`notes/evidence-tests-bench.md`。**没有**因 `@require_unix` 跳过 `test_core` 或低层 Gloo 算子。

> 注：`test_pygloo.py` 中的历史 FileStore 用例保留在 Linux 上（`@require_unix`）；跨平台覆盖由
> `test_pygloo_cross_platform.py` 的 TCPStore 用例承担。

### 3.3 CI 选择器与 free-threaded

* `.github/workflows/python.yaml` 的 GPU job 执行 `pytest -s -v -m "cuda or nixl" ...`（工作目录 `python/`），
  会收集 `xoscar/collective/tests` 下所有带 `cuda` marker 的测试：`xoscar.tests.core.require_cupy`（既有
  `test_nccl.py`）与本分支 `_helpers.require_cuda`（新增 GPU 测试，包括 2/3 GPU 运行时 skip 的入口）。
  已在 workflow 中加注释明确该选择器与 CPU mock 测试的分工；矩阵与命令未改，避免破坏 CI。
* CPU mock / 参数校验 / Gloo 跨平台测试**不带** `cuda` marker，正常 CPU job（`pytest ... xoscar`）与
  free-threaded job（`pytest python/xoscar`）都会执行；`require_cuda` 在无 CuPy 的机器上以具体原因 skip。
* `CI/test_free_threading.py`：原有 import/并发测试保留；新增 helper 能力检测测试（见上表）。free-threaded
  下 `test_core.py` 因去掉 `@require_unix` 也会运行（spawn pool 路径与普通 CPython 相同）；本机无 3.14t 解释器，
  该 job 的最终运行结果待 CI / lead 验证。
* **待候选**：`test_nccl.py::test_collective` 仍带基线无条件 `@pytest.mark.skip(reason="…required 2 GPU")`；
  按交接书 T19 应由 nccl-core/lead 在 candidate 改为按 GPU 数运行时 skip 并跑真区组；本分支未改该文件（避免与
  nccl-core 的 `test_nccl_gpu.py`/mock 测试冲突）。`pytest -m "cuda or nixl"` 的收集验证需在有 CuPy 的 GPU
  runner 上执行（本机 Windows 无 CuPy；WSL GPU 上可用 `-m cuda` 手动核对），列在 §7 待办。

### 3.4 WSL / Linux TCP 验证

本 branch 在 WSL 重建（`setup.py build_ext --inplace`，log `notes/baseline/build-testsbench-wsl.log`）后运行：

```bash
cd /mnt/d/workspace/xoscar-wt/tests-bench
export TMPDIR=/tmp PYTHONPATH=$PWD/python
/mnt/d/venvs/xoscar-wsl/bin/python -m pytest python/xoscar/collective/tests \
  -m "not cuda" -q -rs -rxX --timeout=300 -p no:cacheprovider
```

结果（`notes/baseline/out-tests-wsl.txt`）：**`2 failed, 51 passed, 2 skipped, 2 deselected, 1 xfailed in 279.68s`**。

* `test_core.py`：**2 passed**（`test_collective` 3 ranks 覆盖默认组/子组 8 算子，其中 `reduce_scatter` 在 Linux 真跑；
  `test_collective_without_env` 通过）——Windows 原生与 WSL 均通过（交接书 T19 要求）。
* `test_pygloo_cross_platform.py`：8 passed、1 skipped（`allgatherv_with_counts`：T17a 未合入本分支，按能力检测
  skip）、1 xfailed（T01 guard，基线预期）；含 Linux `reduce_scatter` 变长 `[1,2,3]` 通过、`send/recv` 双向、
  `alltoall`、`allgatherv` 等长通过。`test_pygloo_threading.py` 8 passed；`test_pygloo.py`（FileStore）10 passed；
  `test_pygloo_tcp_store.py` 10 passed（含 Linux reduce_scatter；Windows 为 10 passed + 1 skipped reduce_scatter）。
* **2 个失败均为环境性、且与基线相同**：`test_rendezvous.py::test_tcp_store_receives_delayed_key[wait|get]`。
  测试（本分支未改）在子进程 `spawn` 后 `ready.wait(10)`；该子进程必须先从 `/mnt/d` 导入 xoscar，负荷高时
  导入约 14–25 s。gpu-env 的独立复现 `notes/spawn_delayed_key_repro.py` 显示 ready≈13.9 s、60 s 等待即通过；
  gpu-env 在 base 上以 `TMPDIR=/tmp` 运行同样只失败这两项（`12 passed, 2 failed`）。**不是本分支回归**；
  其余 30 个非 rendezvous 用例全过（gpu-env 基线数据），本分支改后 rendezvous 的其余 12 项也全过。
* skip 明细：`test_argument_policy.py::test_gloo_public_argument_policy`（基线无 T04 校验层，按能力检测 skip，
  候选上运行）、`test_pygloo_cross_platform::test_allgatherv_with_counts`（T17a 未合入）。
* `-m "not cuda"` 在本 WSL（有 CuPy）deselect 2 项：`test_nccl.py::test_collective`（基线无条件 skip 的 2 GPU 用例）
  和 `test_argument_policy.py::test_nccl_public_argument_policy`（本分支 `cuda` 标记的 NCCL 参数策略测试）。
* **CI GPU 选择器实测**（WSL，CuPy/NCCL 可用）：
  `pytest python/xoscar/collective/tests -m "cuda or nixl" --collect-only -q` → `2/58 tests collected (56 deselected)`，
  收集到 `test_argument_policy.py::test_nccl_public_argument_policy` 与 `test_nccl.py::test_collective`
  （`notes/baseline/out-collect-cuda-wsl.txt`）。证明新 `cuda` collective 测试会被 GPU job 的 `-m "cuda or nixl"` 选中；
  CPU mock/validation/Gloo 测试不在其中、进入普通 CPU job。NCCL 参数策略测试在 WSL 上因基线无校验层 skip；
  在 integration 候选且 `NCCL_MULTI_RANK_GPU_ENABLE=1` 下可运行（本机可复现命令见 §7）。


## 4. T20 — 可复现 benchmark、基线与对比方法

### 4.1 交付物与命令

* `python/benchmarks/benchmark_collective.py` — 见 `python/benchmarks/README.md`（方法、指标定义、JSON schema、
  全部命令）。层次：`api`（真实 Actor pool + 本地 `RankActor`，含 `actor_ref`/ping 计时）、`pg`（直接
  `ProcessGroupGloo/NCCL`）、`native`（`xoscar_pygloo` 原始绑定，Gloo）。算子 7 个；rank 2/3/4/8；大小
  16 B–256 MiB（按 dtype/分片调整并记录实际字节）；动态端口；每 rank 独立子进程 + deadline + 日志。
* `python/benchmarks/compare_collective.py` — 基线/候选 JSON → markdown + JSON delta 表；`valid:false` 的行不参与 delta。
* `python/benchmarks/profile_collective.py` — NCCL 的 `torch.profiler`/CUPTI 事件分类 + `cupy.concatenate`/
  `nccl.groupStart/End`/`allToAll` spies + CuPy pool 分配探针（T06/T09/T12/T14）。
* 原始结果：`python/benchmarks/results/baseline-windows-libuv.json`（主 sweep）、
  `baseline-windows-libuv-256MiB.json`、`baseline-windows-libuv-overlap.json`、`baseline-linux-tcp.json`；
  复现脚本/原始输出：`notes/baseline/`。
* 基线复现脚本：`notes/baseline/baseline_repro.py`（T01/T03/T04/T07/T18，安全输入、特征检测，可对候选重跑）。

### 4.2 方法要点（完整定义见 benchmark README）

* **延迟**：每轮每 rank 调一次；`p50_ms`/`p95_ms` 取“同轮最慢 rank”序列的百分位（端到端）；另存每 rank
  P50/P95、`slowest_rank` 与原始 `samples_ms[round][rank]`。NCCL 用 CUDA event 的完成时间（循环结束统一
  synchronize 一次），CPU 入队耗时单独记在 `enqueue_samples_ms`。
* **有效带宽**：`bw = P * size_bytes / (p50_ms/1000) / 1e9`，分子是**跨 rank 的输入字节总和**
  （`aggregate_input_bytes = P × per-rank input bytes`）；scatter 的 `size_bytes` 是每 rank 接收分片、
  reduce_scatter/alltoall 是每 rank 发送字节（已对齐 P 的倍数并记录 `size_bytes`/`count`/`recv_bytes_per_rank`）。
  这是算法级有效带宽，不是总线带宽；同时存 `bandwidth_gbps_per_rank`。
* **正确性**：输入 `(rank+1)*1024 + index % 1024`（float32 精确）；计时区外分块与独立 NumPy 参考结果比较；
  同时断言非 root 输出不变、非 inplace 输入不被修改；返回 `correct/payload_correct/send_unchanged/guard_intact/valid`。
* **scatter 基线限制**：`pg`/`api` 层使用 P·N 大小 guard-backed 视图（baseline T01 安全）；基线
  `guard_intact=false` → `valid=false`，对比时标 `baseline-invalid` 且不计算 delta；`native` scatter 基线有效。
  超 guard 预算（`--scatter-guard-budget-mb`，默认 768 MiB）的 scatter 大小按记录理由 skip。
* **内存**：`tracemalloc` 单次调用峰值（计时区外）、RSS 前后、NCCL 的 CuPy pool used/total 与 `memGetInfo`。
* **开销与重叠**：`api` 层 `actor_ref` 获取与 `await ref.rank()` ping；`--mode overlap` 的
  `comm_only / compute_only / overlap_wall / gain / efficiency`（延迟 peer 300 ms + 纯 Python 计算 ~100 ms；
  基线 GIL 持有→efficiency≈0，候选 T03 后→接近 1）。
* **基线/候选对比**：同 plan 在各自 worktree 上交替运行（`--label` 标注，JSON 里记录 commit/路径/env）；
  `compare_collective.py` 产出 delta 表。本报告只含基线数据；候选列待 lead 在 integration 上跑（§7 命令）。

### 4.3 基线结果 — Windows 原生 libuv（`08f5771`）

环境/提交见 JSON `meta`（`commit=08f5771…`、`git_dirty=false`、`xoscar_file=D:\workspace\xoscar\python\xoscar\__init__.py`、
`transport=uv`、`dtype=float32`、`algorithm=ring`、`repeats=15`、`warmup=3`；16 MiB 自动 6 次；
`ranks=2,3,4,8`；ops 7 个；layers `pg,native,api`）。**357 行有效结果，0 errors，63 skipped**（60 = 非 Linux
reduce_scatter；3 = 8 ranks × 16 MiB scatter 超出 guard 预算）。19 行 `pg/scatter` 与 19 行 `api/scatter`
`valid=false`（T01，guard 被改写；payload 正确），已从对比排除。

**主 sweep（ranks=2,3,4,8；sizes 16B–16MiB；`baseline-windows-libuv.json`）**

4 ranks、layers `pg/native/api`、64 KiB 与 16 MiB 摘录（全部 357 行、每 rank 明细与原始 samples 见 JSON）：

| Layer | Op | Size | P50 ms | P95 ms | Eff. BW GB/s | Valid | Init ms |
|---|---|---:|---:|---:|---:|---|---:|
| pg | allreduce | 64 KiB | 1.692 | 2.083 | 0.1549 | True | 1661 |
| pg | allreduce | 16 MiB | 71.076 | 95.573 | 0.9442 | True | 1661 |
| pg | allgather | 64 KiB | 0.737 | 1.225 | 0.3558 | True | 1661 |
| pg | allgather | 16 MiB | 73.647 | 77.290 | 0.9112 | True | 1661 |
| pg | alltoall | 64 KiB | 0.434 | 0.556 | 0.6043 | True | 1661 |
| pg | alltoall | 16 MiB | 21.342 | 27.005 | 3.1445 | True | 1661 |
| pg | broadcast | 64 KiB | 0.320 | 0.406 | 0.8200 | True | 1661 |
| pg | broadcast | 16 MiB | 33.424 | 45.662 | 2.0078 | True | 1661 |
| pg | scatter | 64 KiB | 0.395 | 0.748 | 0.6637 | False | 1661 |
| pg | scatter | 16 MiB | 98.226 | 138.552 | 0.6832 | False | 1661 |
| pg | reduce | 64 KiB | 1.028 | 16.812 | 0.2549 | True | 1661 |
| pg | reduce | 16 MiB | 47.207 | 55.907 | 1.4216 | True | 1661 |
| native | allreduce | 64 KiB | 1.427 | 1.860 | 0.1837 | True | 546 |
| native | allreduce | 16 MiB | 78.786 | 108.293 | 0.8518 | True | 546 |
| native | allgather | 64 KiB | 0.793 | 1.173 | 0.3307 | True | 546 |
| native | allgather | 16 MiB | 89.477 | 93.835 | 0.7500 | True | 546 |
| native | alltoall | 64 KiB | 0.368 | 0.436 | 0.7125 | True | 546 |
| native | alltoall | 16 MiB | 28.585 | 37.110 | 2.3477 | True | 546 |
| native | broadcast | 64 KiB | 0.337 | 1.935 | 0.7779 | True | 546 |
| native | broadcast | 16 MiB | 26.776 | 30.411 | 2.5063 | True | 546 |
| native | scatter | 64 KiB | 0.320 | 0.371 | 0.8202 | True | 546 |
| native | scatter | 16 MiB | 27.981 | 38.721 | 2.3984 | True | 546 |
| native | reduce | 64 KiB | 1.062 | 3.608 | 0.2468 | True | 546 |
| native | reduce | 16 MiB | 46.076 | 51.738 | 1.4565 | True | 546 |
| api | allreduce | 64 KiB | 1.534 | 2.199 | 0.1709 | True | 2219 |
| api | allreduce | 16 MiB | 62.042 | 116.542 | 1.0817 | True | 2219 |
| api | allgather | 64 KiB | 1.366 | 1.715 | 0.1919 | True | 2219 |
| api | allgather | 16 MiB | 86.093 | 129.141 | 0.7795 | True | 2219 |
| api | alltoall | 64 KiB | 0.562 | 1.001 | 0.4666 | True | 2219 |
| api | alltoall | 16 MiB | 23.982 | 28.178 | 2.7984 | True | 2219 |
| api | broadcast | 64 KiB | 0.480 | 0.522 | 0.5464 | True | 2219 |
| api | broadcast | 16 MiB | 30.340 | 52.150 | 2.2119 | True | 2219 |
| api | scatter | 64 KiB | 0.781 | 1.259 | 0.3358 | False | 2219 |
| api | scatter | 16 MiB | 100.337 | 118.511 | 0.6688 | False | 2219 |
| api | reduce | 64 KiB | 1.189 | 7.669 | 0.2205 | True | 2219 |
| api | reduce | 16 MiB | 38.810 | 54.195 | 1.7292 | True | 2219 |

**`pg` 层 16 MiB 的 rank 规模变化**（`allreduce/allgather/alltoall/broadcast`；2/3/4/8 ranks）：

| Op | Ranks | P50 ms | P95 ms | Eff. BW GB/s | Slowest rank | Valid |
|---|---:|---:|---:|---:|---:|---|
| allreduce | 2 | 133.499 | 168.241 | 0.2513 | 1 | True |
| allreduce | 3 | 54.077 | 80.668 | 0.9307 | 2 | True |
| allreduce | 4 | 71.076 | 95.573 | 0.9442 | 0 | True |
| allreduce | 8 | 81.677 | 90.202 | 1.6433 | 2 | True |
| allgather | 2 | 30.822 | 47.451 | 1.0887 | 0 | True |
| allgather | 3 | 48.271 | 60.033 | 1.0427 | 0 | True |
| allgather | 4 | 73.647 | 77.290 | 0.9112 | 3 | True |
| allgather | 8 | 273.521 | 302.670 | 0.4907 | 0 | True |
| alltoall | 2 | 22.986 | 29.440 | 1.4598 | 1 | True |
| alltoall | 4 | 21.342 | 27.005 | 3.1445 | 0 | True |
| alltoall | 8 | 37.362 | 44.976 | 3.5923 | 6 | True |
| broadcast | 2 | 24.296 | 33.898 | 1.3811 | 1 | True |
| broadcast | 3 | 29.079 | 38.886 | 1.7309 | 2 | True |
| broadcast | 4 | 33.424 | 45.662 | 2.0078 | 1 | True |
| broadcast | 8 | 54.050 | 75.989 | 2.4832 | 7 | True |

> Windows 上 2 ranks 的 16 MiB allreduce P50 高于 4 ranks（133 vs 71 ms）属重复数较少（16 MiB 自动 6 次）与
> 桌面回环抖动；同一逻辑的 64 KiB 与 allreduce 其余规模方向正常。比较候选时请按同 plan 的 delta 表，不单看一次绝对数。

**256 MiB（ranks=2；`baseline-windows-libuv-256MiB.json`）** — scatter/reduce_scatter 因 guard 预算/非 Linux 记录为 skipped：

| Layer | Op | P50 ms | P95 ms | Eff. BW GB/s | Valid |
|---|---|---:|---:|---:|---|
| pg | allreduce | 2077.645 | 2149.172 | 0.258 | True |
| pg | allgather | 319.380 | 333.319 | 1.681 | True |
| pg | alltoall | 201.950 | 211.583 | 2.658 | True |
| pg | broadcast | 187.604 | 190.051 | 2.862 | True |
| pg | reduce | 1889.731 | 2121.762 | 0.284 | True |
| native | allreduce | 2110.125 | 2204.690 | 0.254 | True |
| native | allgather | 407.063 | 434.643 | 1.319 | True |
| native | alltoall | 190.906 | 214.334 | 2.812 | True |
| native | broadcast | 184.574 | 195.056 | 2.909 | True |
| native | reduce | 2124.808 | 2172.814 | 0.253 | True |
| api | allreduce | 2105.551 | 2127.271 | 0.255 | True |
| api | allgather | 379.057 | 391.341 | 1.416 | True |
| api | alltoall | 188.932 | 192.938 | 2.842 | True |
| api | broadcast | 299.590 | 308.818 | 1.792 | True |
| api | reduce | 2028.124 | 2203.467 | 0.265 | True |

* **观察**：小包（16 B–64 KiB）延迟主要来自每调用固定开销（libuv 回环下 native/pg ~0.1–1 ms 量级；`api`
  多出本地 RankActor RPC 约 0.5–1 ms）；16 MiB 时 Gloo 各算子达到百 MB/s–数 GB/s 量级（见原始 JSON）。
  `pg` 与 `native` 量级一致；`api` 的额外开销与 T18 分层数据一致。`reduce` 在 16 MiB 下明显慢于 allreduce
  （基线 T02/T08 的临时分配/清零开销线索，候选应对比 `cpu.alloc_peak_bytes_max` 与延迟）。
  scatter 的 `pg/api` 延迟是**旧 bug 下的无效数据**（实际多传/多拷 P 倍 + 可能改写），不可用作基线。
* 256 MiB（仅 ranks=2，内存预算；`baseline-windows-libuv-256MiB.json`）：allreduce 约 2.1 s、allgather 约
  0.4 s、alltoall 约 0.19 s、broadcast 约 0.18–0.30 s、reduce 约 1.9–2.1 s（P50，ms）；scatter/reduce_scatter
  被记录为 skip（guard 预算 / 非 Linux）。完整数值见 JSON 与 `notes/evidence-tests-bench.md`。
* 2/3/4/8 ranks 的逐 rank P50/P95、最慢 rank、原始 samples 全部在 JSON 中（示例：4 ranks 16 MiB `allreduce`
  pg P50 71.1 ms / P95 95.6 ms / 0.94 GB/s；`api` P50 62.0 ms（噪声与 16 MiB 下 alloc/GC 有关，重跑取多轮）；
  以原始 JSON 为准，不在此摘录全部 357 行）。

### 4.4 基线结果 — WSL / Linux TCP（`08f5771`）

`baseline-linux-tcp.json`（WSL Ubuntu-24.04，Linux TCP，`08f5771` base worktree；`xoscar_file=/mnt/d/workspace/xoscar-wt/base/python/xoscar/__init__.py`；
`transport=tcp`；`dtype=float32`；`algorithm=ring`；repeats=15/warmup=3；ranks 2/3/4/8；sizes 16B–16MiB）。
**417 行结果，0 errors，3 skipped**（8 ranks × 16 MiB scatter 超出 guard 预算）；`pg/scatter` 与 `api/scatter` 各 19 行
`valid=false`（同 T01，guard 被改写；payload 正确）。WSL 上 `reduce_scatter` 正常包含在结果中（`native`/`pg`/`api` 各 4 ranks）。

> 注：WSL 运行 JSON 的 `meta.git_dirty=true` 是 drvfs/autocrlf 下 `git status` 的伪差异（lead 已提示；Windows git 核对
> base worktree 仅 submodule `third_party/gloo` 有 dirty 标记、HEAD=`08f5771`）。测量期间 WSL 上同时有其他 agent 负载，
> 尤其 `init_ms`（12–15 s，TCPStore full mesh 在 8 vCPU 上）显著高于 Windows；比较时只比同环境的候选，优先 P50/P95 相对变化。

4 ranks、layers `pg/native/api`、64 KiB 与 16 MiB 摘录：

| Layer | Op | Size | P50 ms | P95 ms | Eff. BW GB/s | Valid | Init ms |
|---|---|---:|---:|---:|---:|---|---:|
| pg | allreduce | 64 KiB | 1.262 | 1.661 | 0.2077 | True | 14832 |
| pg | allreduce | 16 MiB | 21.927 | 32.486 | 3.0605 | True | 14832 |
| pg | allgather | 64 KiB | 0.714 | 1.037 | 0.3669 | True | 14832 |
| pg | allgather | 16 MiB | 35.220 | 37.548 | 1.9054 | True | 14832 |
| pg | reduce_scatter | 64 KiB | 0.519 | 2.256 | 0.5049 | True | 14832 |
| pg | reduce_scatter | 16 MiB | 34.680 | 39.886 | 1.9351 | True | 14832 |
| pg | alltoall | 64 KiB | 0.475 | 1.185 | 0.5514 | True | 14832 |
| pg | alltoall | 16 MiB | 8.648 | 9.460 | 7.7598 | True | 14832 |
| pg | broadcast | 64 KiB | 0.214 | 0.333 | 1.2224 | True | 14832 |
| pg | broadcast | 16 MiB | 9.070 | 11.549 | 7.3987 | True | 14832 |
| pg | scatter | 64 KiB | 0.252 | 0.935 | 1.0398 | False | 14832 |
| pg | scatter | 16 MiB | 34.978 | 46.580 | 1.9186 | False | 14832 |
| pg | reduce | 64 KiB | 0.630 | 0.807 | 0.4161 | True | 14832 |
| pg | reduce | 16 MiB | 15.072 | 17.236 | 4.4527 | True | 14832 |
| native | allreduce | 64 KiB | 1.212 | 2.548 | 0.2163 | True | 4009 |
| native | allreduce | 16 MiB | 22.164 | 22.808 | 3.0278 | True | 4009 |
| native | allgather | 64 KiB | 0.832 | 1.072 | 0.3151 | True | 4009 |
| native | allgather | 16 MiB | 34.216 | 35.272 | 1.9614 | True | 4009 |
| native | reduce_scatter | 64 KiB | 0.427 | 4.469 | 0.6142 | True | 4009 |
| native | reduce_scatter | 16 MiB | 37.393 | 37.972 | 1.7947 | True | 4009 |
| native | alltoall | 64 KiB | 0.298 | 0.470 | 0.8809 | True | 4009 |
| native | alltoall | 16 MiB | 9.274 | 9.475 | 7.2363 | True | 4009 |
| native | broadcast | 64 KiB | 0.176 | 0.245 | 1.4864 | True | 4009 |
| native | broadcast | 16 MiB | 10.438 | 13.853 | 6.4292 | True | 4009 |
| native | scatter | 64 KiB | 0.284 | 0.392 | 0.9234 | True | 4009 |
| native | scatter | 16 MiB | 12.203 | 13.432 | 5.4993 | True | 4009 |
| native | reduce | 64 KiB | 0.726 | 0.957 | 0.3611 | True | 4009 |
| native | reduce | 16 MiB | 14.393 | 15.477 | 4.6625 | True | 4009 |
| api | allreduce | 64 KiB | 1.139 | 1.751 | 0.2302 | True | 12249 |
| api | allreduce | 16 MiB | 22.629 | 23.464 | 2.9656 | True | 12249 |
| api | allgather | 64 KiB | 0.816 | 1.137 | 0.3214 | True | 12249 |
| api | allgather | 16 MiB | 32.499 | 33.979 | 2.0650 | True | 12249 |
| api | reduce_scatter | 64 KiB | 0.427 | 0.685 | 0.6140 | True | 12249 |
| api | reduce_scatter | 16 MiB | 33.804 | 34.056 | 1.9853 | True | 12249 |
| api | alltoall | 64 KiB | 0.581 | 0.770 | 0.4512 | True | 12249 |
| api | alltoall | 16 MiB | 8.494 | 9.404 | 7.9010 | True | 12249 |
| api | broadcast | 64 KiB | 0.283 | 0.390 | 0.9252 | True | 12249 |
| api | broadcast | 16 MiB | 9.923 | 10.964 | 6.7631 | True | 12249 |
| api | scatter | 64 KiB | 0.329 | 0.519 | 0.7978 | False | 12249 |
| api | scatter | 16 MiB | 36.165 | 38.017 | 1.8556 | False | 12249 |
| api | reduce | 64 KiB | 0.873 | 1.014 | 0.3003 | True | 12249 |
| api | reduce | 16 MiB | 15.356 | 17.654 | 4.3703 | True | 12249 |

**`pg` 层 16 MiB rank 规模变化**：

| Op | Ranks | P50 ms | P95 ms | Eff. BW GB/s | Slowest rank | Valid |
|---|---:|---:|---:|---:|---:|---|
| allreduce | 2 | 11.581 | 12.930 | 2.8973 | 1 | True |
| allreduce | 3 | 17.876 | 20.652 | 2.8156 | 1 | True |
| allreduce | 4 | 21.927 | 32.486 | 3.0605 | 0 | True |
| allreduce | 8 | 48.618 | 54.720 | 2.7606 | 7 | True |
| allgather | 2 | 10.761 | 11.798 | 3.1182 | 0 | True |
| allgather | 3 | 22.443 | 25.225 | 2.2427 | 0 | True |
| allgather | 4 | 35.220 | 37.548 | 1.9054 | 3 | True |
| allgather | 8 | 146.825 | 153.455 | 0.9141 | 5 | True |
| alltoall | 2 | 5.463 | 6.981 | 6.1422 | 0 | True |
| alltoall | 4 | 8.648 | 9.460 | 7.7598 | 1 | True |
| alltoall | 8 | 22.198 | 24.028 | 6.0464 | 4 | True |
| broadcast | 2 | 4.538 | 5.164 | 7.3940 | 0 | True |
| broadcast | 3 | 7.579 | 9.273 | 6.6414 | 0 | True |
| broadcast | 4 | 9.070 | 11.549 | 7.3987 | 0 | True |
| broadcast | 8 | 25.340 | 42.738 | 5.2968 | 5 | True |

**观察**：Linux TCP 下 16 MiB `alltoall`/`broadcast` 达 ~7–8 GB/s 有效带宽，`allgather` 1.9–2.0 GB/s、`allreduce` ~3 GB/s、
`reduce_scatter` ~1.9 GB/s、`reduce` 4.4 GB/s；`api` 与 `pg` 接近（本地 RankActor RPC 在 16 MiB 下相对占比小），
64 KiB 小包时 `api` 多约 0.1–0.3 ms。`scatter` 的 `pg/api` 行是 T01 无效基线（guard 被改写，实际额外传输 P 倍数据：
4 ranks 16 MiB 达 ~35 ms 而 `native` 有效 12.2 ms），不得作为候选 scatter 的基线。

### 4.5 基线 — NCCL（单物理 GPU 多 rank 模拟）

**基线 NCCL 在本环境被 CuPy 14 的 ID 编解码阻塞（已记录，不是硬件问题）**：

* 运行 `benchmark_collective.py --backend nccl --ranks 2 --ops allreduce --sizes 16B --layers pg ...`
  （`PYTHONPATH=/mnt/d/workspace/xoscar-wt/base/python`，`NCCL_MULTI_RANK_GPU_ENABLE=1 CUDA_VISIBLE_DEVICES=0`）。
  结果（`python/benchmarks/results/baseline-wsl-nccl-attempt.json`、`notes/baseline/out-baseline-nccl-attempt.log`）：
  rank 0 在 `nccl_backend.py:153 shifted_nccl_id = bytes([b + 128 for b in nccl_id])` 抛
  `ValueError: bytes must be in range(0, 256)`（CuPy 14.3 `nccl.get_unique_id()` 返回 128 个原始字节，含 >127 的值；
  旧代码按 signed int8 假设 +128 移位）；rank 1 阻塞等待，最终在 120 s 组超时后被终止。`errors` 3 条，无结果行。
* 这不是 GPU/NCCL 能力问题：gpu-env 用原始 `cupy.cuda.nccl.NcclCommunicator` 在
  `NCCL_MULTI_RANK_GPU_ENABLE=1`、全部 `Device(0)` 下 2/3 ranks 已通过 allreduce/broadcast/allgather/
  reduceScatter/send-recv/alltoall 等（`notes/nccl_single_gpu_probe.py`、`notes/nccl_*ranks_mr*.log`；峰值显存增量
  ~3.05 GiB（2 ranks）/ ~4.66 GiB（3 ranks），基线桌面占用 ~3.5 GiB）。因此基线 xoscar NCCL 失败正是 T05/T10
  要修的 ID/Store 适配问题（`cupy.array(bytes)`、tuple/shift 假设都需改）。
* 所以本报告**没有**“有效基线 NCCL 延迟数据”；基线 NCCL 行标为 blocked / 待候选。候选（integration）NCCL 运行命令：
  §7；`profile_collective.py` 与 `benchmark_collective.py --backend nccl` 都使用同一多 rank-on-one-GPU 配方，
  数据须标注 “emulated multi-rank on 1 physical GPU”。


### 4.6 基线 — torch profiler / 分配证据（T06/T09/T12/T14）

**工具就绪 + 基线证据（部分受上面的 NCCL 初始化阻塞限制）**

`python/benchmarks/profile_collective.py` 已在本分支完成并做无 CuPy 环境的优雅跳过测试（Windows 无 CuPy 时
输出 `skipped: true` + 原因，不伪造 profiler 数据）。WSL 上对 **baseline** 运行会先在 `ProcessGroupNCCL` 初始化
处失败（同上 `ValueError: bytes must be in range(0, 256)`），因此没有真实的基线 xoscar NCCL profiler 行；
候选（integration）用同一脚本产出 T06/T09/T12/T14 判定：

```bash
export NCCL_MULTI_RANK_GPU_ENABLE=1 CUDA_VISIBLE_DEVICES=0 TMPDIR=/tmp
export LD_LIBRARY_PATH=/mnt/d/venvs/xoscar-wsl/lib/python3.12/site-packages/nvidia/nccl/lib:$LD_LIBRARY_PATH
cd /mnt/d/workspace/xoscar-wt/integration
PYTHONPATH=$PWD/python:/mnt/d/venvs/xoscar-wsl/lib/python3.12/site-packages \
  /home/lichengjie/venv-vllm035/bin/python python/benchmarks/profile_collective.py \
  --ops broadcast,scatter,alltoall,allreduce --ranks 2 --size 4MiB \
  --label candidate-wsl-nccl --json results/profile-candidate-wsl-nccl.json \
  --trace-dir results/profile-traces
```

**基线证据（来自交接书/源码 + gpu-env 的 CUPTI 探针）**：

* **T06**：基线 `process_group.py:672–687` 在默认组 root 做
  `(recv_buf != send_buf).any()` 再决定整块复制。gpu-env 用 `torch.profiler(CUDA)`（vllm venv torch 2.14 +
  xoscar-wsl CuPy 14.3，`notes/profiler_probe.py`/`run_profiler_probe.sh A`；首次 CuPy JIT warmup ~76 s）验证
  CUPTI 能捕获 CuPy kernel：`notes/profiler_trace.json` 记录 `cupy_not_equal__float32_float32_bool`、
  `cupy_cub_any_pass1/2`、`cupy_copy`、`cudaDeviceSynchronize`、`Memcpy DtoH`（对 `(x != x).any()` 模式）。
  这证明基线 broadcast 的比较归约/同步/取标量在 profiler 中可观测；候选 `profile_collective.py` 的
  `t06_no_compare_any`/`t06_no_d2h` 应为 true（且 `sync_count` 仅剩脚本末尾统一 synchronize 的 ≤2 次）。
* **T09**：基线 `process_group.py:523–532` 在**所有 rank**（默认组）执行
  `cupy.concatenate(send_buf).reshape(P,-1)`，每 rank 额外 P×N 临时数组（8 卡×64 MiB 估算：每 rank 512 MiB，
  非 root 合计 3.5 GiB）；子组路径也逐片取指针。`profile_collective.py` 的 `spies.concatenate_calls` 与
  `allocation_probe`（`free_all_blocks()` 后单次调用的 pool used/total delta、device delta）用于候选证明：
  `concatenate_calls==0`（所有 rank）、非 root `pool_total_delta_bytes` ≈ 0（`t09_nonroot_pool_total_delta_bytes`），
  `t14`/scatter 正确性 `correct_all=true`。基线真实调用次数因 NCCL 初始化阻塞未在 GPU 上取得；源码路径确定
  默认组与子组都会在 root 拼接，默认组连非 root 也拼接。
* **T12**：候选的 `t12_no_extra_sync_or_d2h`（sync≤2 为脚本末尾统一 synchronize、DtoH=0）；基线 broadcast 的
  布尔转换 DtoH/sync 见上。
* **T14**：基线默认组走 CuPy high-level backend（`all_to_all`），子组走 grouped send/recv（`groupStart/groupEnd`
  成对，`process_group.py:620–655`）；候选 `t14_path` 报告 `native`（`NcclCommunicator.allToAll` 调用 >0）或
  `grouped`（`group_start_calls == group_end_calls`），并记录 `native_alltoall_capable`。
* 另：`notes/profiler_trace.json` 76,627 B；gpu-env 另确认 nsys/ncu 不可用（需 sudo）。


## 5. 基线复现证据（安全输入）

所有脚本在 `notes/baseline/`，可对候选重跑（特征检测）：

```powershell
$env:PYTHONPATH='D:\workspace\xoscar\python'   # 基线；候选换成 integration worktree\python
& D:\venvs\xoscar-dev\Scripts\python.exe D:\workspace\xoscar-wt\notes\baseline\baseline_repro.py --label baseline --only t01,t04,t03,t07,t18
```

### 5.1 T01 — Gloo scatter 保护区被改写（安全复现）

`notes/baseline/baseline-t01-scatter-guard.json`。2 ranks，root=0；每片长度 2 的 int32 视图，位于 4 元素
guard backing（root 两片 payload `[10,11]`/`[12,13]`，guard 起始 `-77`；recv 视图位于 4 元素 `-1` backing）。
实测基线：payload 正确（`[10,11]`/`[12,13]`），但两 rank 的 recv guard 被写成 `[900,901]`/`[910,911]`，
root 的 send guard 也被越界读（`send_guards_intact=false`）——**无越界访问（分配足够大），仅证明旧实现
越界读/写并改写保护区**。候选修复后应 `guard_intact=true`；pytest 入口
`test_pygloo_cross_platform.py::test_process_group_scatter_guards_t01` 在基线 XFAIL、候选 XPASS。

### 5.2 T04 — strided 输入/输出错误结果（安全复现）

`notes/baseline/baseline-t04-strided.json`。两 rank 都传 `np.arange(4,int32)[::2]`（视图 `[0,2]`）和初值
全 -1 的 `out[::2]` 视图（背后长度为 4）。基线返回 `output_view=[0,-1]`、`output_backing=[0,2,-1,-1]`
（与交接书 §5 一致；正确应为 `[0,4]`，底层 backing 的 guard 被写到）。数据全部落在 4 元素 backing 内，
安全。候选应抛 `ValueError`（在取指针/进入原生前拒绝），脚本记录 `exception` 与 `rejected_before_native`。

### 5.3 T03 — 阻塞 Gloo 调用与 GIL 心跳

`notes/baseline/baseline-t03-gil-heartbeat.json`。rank1 延迟 300 ms；rank0 在等待期间运行每 5 ms 一次的
Python 心跳线程（统计窗口为等待段去掉首尾 10 ms）。基线（`delay_s=0.30`）：

| op | 等待 ms | 心跳次数 |
|---|---:|---:|
| recv（对照，PR #213 已释放 GIL） | 278.3 | 30 |
| allreduce | 278.2 | **0** |
| barrier | 285.0 | **0** |

与交接书 §5.1 结论一致：recv 之外阻塞集合调用仍持有 GIL。候选 T03 后 `allreduce`/`barrier` 应 >0。
lead 的独立复现（`notes/baseline/lead-baseline-repros.txt`，不同延迟/握手设计）同样显示 send/recv 期间 51 次心跳，而 allreduce/barrier 期间另一个 Python timer 线程被阻塞、peer progress 超时并触发 3 s native timeout——两种方法互相印证。
（`test_pygloo_threading.py` 的 send/recv 握手、错误回传、连接超时在 Windows 上 8 项全部通过。）

### 5.4 T07 — RING vs BCUBE 微基准（Windows libuv，`ProcessGroupGloo.allreduce`）

`notes/baseline/baseline-t07-ring-bcube.json`。直接 PG 调用，rank 0 每算法合并两段（顺序 RING,BCUBE,BCUBE,RING），
warmup 8；16 B/4 KiB 每段 100 次，1 MiB 每段 12 次；每次验证结果 `P*(P+1)/2`。

| ranks | size | RING P50 / P95 (ms) | BCUBE P50 / P95 (ms) | BCUBE P50 变化 |
|---:|---:|---:|---:|---:|
| 2 | 16 B | 0.32 / 0.52 | 0.22 / 0.38 | −31.2% |
| 2 | 4 KiB | 0.36 / 0.53 | 0.23 / 0.36 | −36.1% |
| 2 | 1 MiB | 15.49 / 30.38 | 17.13 / 44.93 | +10.6% |
| 3 | 16 B | 0.78 / 1.46 | 0.41 / 0.62 | −47.4% |
| 3 | 4 KiB | 0.95 / 1.45 | 0.47 / 0.66 | −50.5% |
| 3 | 1 MiB | 1.89 / 2.32 | 3.17 / 26.68 | +67.7% |
| 4 | 16 B | 1.04 / 2.42 | 0.63 / 1.07 | −39.4% |
| 4 | 4 KiB | 1.39 / 2.60 | 0.64 / 1.09 | −54.0% |
| 4 | 1 MiB | 2.82 / 4.13 | 23.76 / 45.88 | +742.6% |

结论与交接书一致：本机小消息（16 B/4 KiB）BCUBE 中位延迟低 31%–54%；1 MiB 三/四 rank RING 明显更低且
BCUBE 长尾大。数据只支持“开放显式选择、默认保持 RING”，不外推 Linux/跨机/GPU，也不支持硬编码自动阈值。
（数值为本次重测，与交接书 §5.2 的旧机/旧运行在量级和趋势上一致，具体值有波动。）

### 5.5 T18 入口分层与 overlap

`notes/baseline/baseline-t18-entry-layering.json`（真实 2 进程 actor pool + 本地 `RankActor`，16 B int32
allreduce，100 次，单位 ms 除注明外）：

| 层 | P50 | P95 | 说明 |
|---|---:|---:|---|
| env 读取 `COLLECTIVE_RANK_ADDRESS` | 0.00030 ms (0.30 µs) | — | 2000 次循环；单次读取开销可忽略 |
| `await actor_ref(address, uid="RankActor")` | 0.409 | — | 100 次；本地 actor 引用获取（含锁/缓存） |
| `await ref.rank()`（RPC + actor lock + 方法） | 0.445 | — | 本地 actor 调用固定成本 |
| 直接 `ProcessGroupGloo.allreduce`（在 actor 内） | 0.382 | — | 本机 16 B 小包 |
| 公开 `allreduce`（父进程 → 本地 RankActor → PG） | **1.855** | — | 含 env 读取、actor_ref、RPC、PG 与返回；相对 PG 多约 1.47 ms |
| 原始 `xoscar_pygloo.allreduce`（独立 2 进程） | 0.378 | — | 与 PG 几乎相同（基线 PG 几乎无额外开销） |

这说明基线公开入口的额外开销主要在 actor_ref/本地 RPC（约 1.5 ms），环境变量读取本身可忽略；是否缓存需
按 T18 的收益与失效语义评估。benchmark 的 `api` 层每行还记录 `actor_ping_ms`（2/3/4/8 ranks p50 约
0.48–0.81 ms，见 `baseline-windows-libuv.json` `meta.actor_ping_ms`）。

**overlap 基线**（`baseline-windows-libuv-overlap.json`，`--mode overlap --ranks 2,4 --ops allreduce --size 64KiB`，
延迟 300 ms、计算 ~85–108 ms）：pg 2 ranks efficiency 0.057、4 ranks 0.062；native 2 ranks −0.002、4 ranks 0.050
→ 基线阻塞 allreduce 期间纯 Python 计算线程无法前进（GIL 被持有，串行化）；候选 T03/T11 后应接近 1。

### 5.6 T06/T09/T12/T14 — profiler / 分配证据

详见 §4.6（工具、命令、基线证据与候选判定字段）。补充：lead 的独立基线复现 `notes/baseline/lead-baseline-repros.txt` 采用不同输入数据也复现了 T01（保护区被写 `901,902`/`903,904`）、T04（`send_view=[0,2]`/`[10,12]` → `recv_view=[10,-1]`，期望 `[10,14]`）与 T03（send/recv 期间 51 次心跳；allreduce/barrier 期间 timer 线程被阻塞→peer progress timeout + 3 s 超时）。

（T05 的模拟默认组 peer 调用日志与 T05 修复设计见 `notes/evidence-nccl-lifecycle.md`；T06/T09/T12/T14 的
候选 profiler 验证由 lead 用 `profile_collective.py` 对 integration 运行，预期判定见 §4.6。）

## 6. T17e — 示例与文档

* `python/examples/collective_demo.py`：
  * `--backend gloo`（默认）：3 进程 actor pool → `init_process_group` → 默认组 `allreduce` + `broadcast` →
    `new_group([0,2])`（rank1 非成员返回 None）→ 子组 `allreduce` + 非零 root（组内 root=1）`broadcast` →
    `destroy_process_group`（候选；基线自动跳过并打印说明）→ `pool.stop()`。全部结果有 NumPy 校验。
  * `--backend nccl`：WSL 单 GPU 2 ranks（`NCCL_MULTI_RANK_GPU_ENABLE=1`，device 0），非阻塞 `cupy.cuda.Stream`，
    `allreduce` → `broadcast` 同一流显式 `stream=`，`cp.cuda.Event().record(stream)` + `synchronize()` 后校验；
    无 CuPy/NCCL 或未设置多 rank 环境变量时给出明确提示并返回非零/跳过。
  * 兼容性：候选才有的 `destroy_process_group`/`algorithm` 等均特征检测；Gloo 路径在基线与候选均可运行。
* `python/examples/README.md`：运行命令、预期输出、NCCL 单 GPU 配方、与基线差异说明。
* 文档页：`doc/source/user_guide/collective.rst` 及索引由 validation 分支（`d4efd83`）添加；本分支不重复创建。
* 函数签名/存根/绑定/文档的一致项：`xoscar_pygloo.pyi`、`collective/__init__.py`、`core.py` docstring 等由
  gloo-bindings/validation/nccl-core 分支负责；本分支 `test_argument_policy.py` 在候选上验证：
  `group_name=None→default`、未知 group ValueError、Gloo `stream`（仅 NCCL）、NCCL 非零 `tag`（仅 Gloo）、
  NCCL `inplace`（Gloo-only）、非法 algorithm/root/counts、`new_group` 非法输入、旧位置参数调用仍兼容。
  基线运行该文件：位置参数兼容通过，策略项因 T04 校验层未合入按能力检测 skip（给出原因），不算通过候选策略。

## 7. 局限、未完成项与给 lead 的候选运行清单

> **lead 注**：本节是 tests-bench 在基线阶段写下的局限与待办；候选最终验证、已解决/未解决项见 §8 与 §10。

**局限**

* 单 GPU：NCCL 仅 2/3 rank **单卡模拟**（NCCL 2.32.7 多 rank-on-one-GPU）；真双卡/三卡子组、`[1,2]`/`[0,2]`
  等拓扑未在本机验证（待多卡机器；测试入口保留，按设备数运行时 skip）。
* 256 MiB 只在 2 ranks 上测（32 GB 主机 + 内存预算）；8 ranks 只到 16 MiB；scatter 256 MiB 与 8 ranks 16 MiB
  因 baseline 安全 guard 预算 skip（记录在 JSON）。
* 候选所有数据未测：`baseline-*` 只代表 `08f5771`。`test_nccl.py::test_collective` 的无条件 skip 与
  `-m "cuda or nixl"` 选择器在 GPU runner 上的实际收集结果待候选/CI 验证。
* profiler 的 `torch.profiler` 依赖 vllm venv（WSL）；若用未装 torch 的 xoscar-wsl python 运行，只得到 spies/
  分配探针且 JSON 明确 `profiler.available=false`。本分支未改 `python/xoscar/collective/tests/test_nccl.py`
  或 `test_nccl_gpu.py`（nccl-core 负责）。
* 基线 `test_pygloo.py` 的 FileStore 用例仍在 Linux 上运行；Windows 覆盖由新 TCPStore 文件提供。
* 对比是“交替块”而非同进程交替：两个构建不能载入同一进程（扩展模块全局状态）；同一机器、同 plan、交替运行
  基线/候选块，`compare_collective.py` 合并 delta 表。

**候选运行清单（lead）**

```bash
# 1) 在 integration worktree 构建（Windows 见 §1；WSL 见 DESIGN.md）
# 2) 测试（Windows 原生）
python -m pytest python/xoscar/collective/tests -m "not cuda" -q -rs -rxX --timeout=180
python -m pytest python/xoscar/collective/tests -m cuda -q -rs --timeout=300   # 需 CuPy/GPU
# 3) WSL/Linux（TMPDIR 必须存在）
mkdir -p /mnt/d/tmp && cd /mnt/d/workspace/xoscar-wt/integration && TMPDIR=/mnt/d/tmp \
  PYTHONPATH=$PWD/python /mnt/d/venvs/xoscar-wsl/bin/python -m pytest python/xoscar/collective/tests -m "not cuda" -q -rs --timeout=300
# 4) benchmark（同一 plan；Windows 与 WSL 各跑 baseline 与 candidate 并比较）
python python/benchmarks/benchmark_collective.py --full --label candidate-windows-libuv \
  --json results/candidate-windows-libuv.json --compare-to results/baseline-windows-libuv.json \
  --markdown results/delta-windows-libuv.md
# 5) NCCL（WSL；单 GPU 模拟）与 profiler
export NCCL_MULTI_RANK_GPU_ENABLE=1 CUDA_VISIBLE_DEVICES=0 TMPDIR=/mnt/d/tmp
export LD_LIBRARY_PATH=/mnt/d/venvs/xoscar-wsl/lib/python3.12/site-packages/nvidia/nccl/lib:$LD_LIBRARY_PATH
PYTHONPATH=<integration>/python /mnt/d/venvs/xoscar-wsl/bin/python python/benchmarks/benchmark_collective.py \
  --backend nccl --label candidate-wsl-nccl --json results/candidate-wsl-nccl.json
# 6) 把各分支 notes/evidence-*.md 的结果填入 §2 任务表与 §5，核对 T01–T20 勾选。
```

**本分支提交**：`5fc1138`（测试基础设施/跨平台测试/CI markers）、`24c871c`（benchmark harness）、
`f6621b5`（T17e `test_argument_policy.py`、示例/文档、lint）、`191a347`（基线结果 JSON、profiler 脚本、benchmark README、本报告）。
基线复现脚本与原始输出在共享目录 `D:\workspace\xoscar-wt\notes\baseline\`（不进 git），汇总见 `notes/evidence-tests-bench.md`。

## 8. 候选（`collective/integration`）最终验证结果

> 时间：2026-12-18 00:00–01:10（Asia/Shanghai）。集成分支 = A+B+C+D+E 合并后的
> `collective/integration`（报告与结果提交前 tip `492242f`；代码测试在 `9b417fb` 工作树上完成，
> 之后仅 `492242f` 的文档/示例与结果 JSON 改动，无逻辑变化）。
> 重建记录：Windows 集成 worktree 由 `D:\venvs\xoscar-dev`（Python 3.12.10）+ MSVC 14.44 + CMake 4.5.1
> `setup.py build_ext --inplace` 构建，加载
> `D:\workspace\xoscar-wt\integration\python\xoscar\collective\xoscar_pygloo.cp312-win_amd64.pyd`（A 的 C++ 修改后重建）；
> 其它 Cython 扩展与 `uv.dll` 同步重建；WSL 集成 worktree 也由 `/mnt/d/venvs/xoscar-wsl` 重建成功
> （6 个 `.so`，含 `xoscar_pygloo.cpython-312-x86_64-linux-gnu.so`），之后 WSL VM 事故，未再重建/运行。

### 8.1 Windows 原生最终测试（libuv + TCPStore，无 CuPy/NCCL）

命令（cwd=`D:\workspace\xoscar-wt\integration`, `PYTHONPATH=<...>\integration\python`）：

```powershell
python -m pytest python\xoscar\collective\tests -m "not cuda" -q -rs -rxX --timeout=180
```

结果：**274 passed, 18 skipped, 4 deselected, 1 xpassed, 0 failed**：00:37 `9b417fb` 工作树 129.53 s（`notes/t11-phase2-windows-suite.log`）；lead 最终在 `71a7b30` 复跑 148.31 s（`notes/integration-final-windows-tests.log`）同结果。

> 最终复跑曾出现 1 次 `test_lifecycle_repeated_cycles_resource_accounting` 失败（4 轮 teardown 后 handle 570 > 基线 558+10）：
> 根因是已退出 executor 的 `Thread` 对象仍处于 `executor -> Thread -> bound _worker_main -> executor` 引用环中，
> Windows 线程句柄要等循环 GC 才释放（每轮 +1）。`71a7b30` 在 worker 退出时清空 `self._worker` 断环，并让
> `_process_stats()` 采样前 `gc.collect()` 区分“待 GC 循环垃圾”和活跃资源；`test_execution.py`+`test_group_lifecycle.py`
> 35 passed，最终全量 274 passed / 148.31 s 再次通过。
相对基线 27p/17s/1d 的增量包括：验证层 87、Gloo 绑定/算法/位运算/ASAN 用例、NCCL mock 46、
生命周期 11、执行器 24+8、entry cache 11、workspace 4、跨平台 Gloo、参数策略与 Linux 专属 skip。

* `test_core.py`（3-rank actor pool，8 算子，Linux-only reduce_scatter 守卫）：**Windows 2/2 passed**
  （基线为 `@require_unix` skipped）；`test_pygloo_cross_platform.py` 全部 Windows 可运行项通过，
  T01 guard 用例 xfail→**xpass**（1 xpassed）。
* 4 个 `cuda` 标记测试在 `-m "cuda"` 下被收集（`--collect-only`: 4/297）：
  `test_argument_policy.py::test_nccl_public_argument_policy`、`test_nccl.py::test_collective`、
  `test_nccl_gpu.py::test_nccl_gpu_2rank_default_eight_ops_stream_and_reinit`、
  `test_nccl_gpu.py::test_nccl_gpu_3rank_subgroups_overlap_and_recreate`。
  它们在本机 Windows 无 CuPy 时按运行时能力 skip（不是无条件 skip）；CI `-m "cuda or nixl"` 会选中它们。
  `test_nccl_gpu` 需 ≥2 可见 GPU，或单 GPU + NCCL `get_version()>=23200`（`NCCL_MULTI_RANK_GPU_ENABLE`；
  gpu-t4 的 NCCL 2.22.3 单 GPU 下会带原因 skip；双 GPU runner 会用 `device_id=rank` 真多卡路径）。
* `test_nccl_mock.py`/`test_nccl_gpu.py` 的 CPU mock 部分无需 CuPy 安装即可运行（36→46 tests）；
  Windows venv 无 CuPy 下 `import xoscar.collective` 与 Gloo 正常。

### 8.2 Linux/WSL 与真实 NCCL 证据（事故前；诚实列出边界）

**WSL 环境**：Ubuntu 24.04（WSL2，8 vCPU，11 GB RAM），`/mnt/d/venvs/xoscar-wsl`（Python 3.12.16，
CuPy 14.3.0 / cupy-cuda13x，NCCL 2.32.7，CUDA toolkit 13.5.1，pytest 9.2.0）；Gloo TCP 传输；
单 RTX 4070 Ti SUPER 16 GB 直通 WSL。详见 `notes/gpu-env.md`。

各分支在事故前的 WSL/TCP 结果（均为各分支自己的 worktree + 重建扩展）：

| 分支 | WSL/TCP 结果 | 备注 |
|---|---|---|
| A `gloo-bindings` | `test_gloo_bindings_extra.py` 21 passed + TCPStore 子集 4/4；`test_gloo_gil.py` **14 passed**（含 reduce_scatter）；原有 Gloo 套件 42 passed / 2 failed | 2 failed 均为 `test_rendezvous.py::test_tcp_store_receives_delayed_key[wait/get]`：WSL 负载下 spawn 子进程 import 需 9.5–14 s > 测试固定 `ready.wait(10)`（gpu-env/lead 已在静默单测复现为环境慢，不是回归） |
| B `validation-and-gloo-api` | `test_validation.py` + `test_gloo_algorithms.py` **94 passed**；public actor allreduce 测试 1 passed；collective 目录（排除 test_rendezvous 环境问题）**125 passed** | 含 Linux 变长 reduce_scatter `[1,2,3]` 与 inplace |
| C `nccl-and-lifecycle` | 全 non-cuda collective **101 passed, 3 deselected**（226.65 s）；`test_group_lifecycle` 11 passed；mock 35 passed + 缺失成员超时项通过 | 该分支全量运行（A/B/E 尚未合入） |
| E `tests-ci-benchmarks` | 2 failed / 51 passed / 2 skipped / 2 deselected / 1 xfailed | 2 failed 仍为上述 delayed-key 环境超时；`test_core` 2/2、FileStore 10/10、tcp_store 10/10、threading 8/8、cross_platform 8p/1s/1xf |
| D phase2（在 integration 上） | 新增 23 项（T11/T08/T18）**23 passed**（129.3 s），含 Linux-only reduce_scatter/default/inplace | 随后全量 WSL 套件运行中 VM GPU 锁卡死，被中止，结果作废 |

**真实 NCCL（单物理 GPU 多 rank 模拟）**：环境 `NCCL_MULTI_RANK_GPU_ENABLE=1`（NCCL 2.32.7；
全部 rank `Device(0)`；`CUDA_VISIBLE_DEVICES=0,0` 在该 WSL 不可用；无该 env 时 NCCL 报
`NCCL_ERROR_INVALID_USAGE` 并快速失败）。所有 rank 经真实 `RankActor`/`CollectiveSession`/public API。

* `pytest xoscar/collective/tests/test_nccl_gpu.py -q --timeout=600 -rs` → **2 passed in 41.66 s**
  （`8c831ed` 时）：① 2-rank 默认组 8 算子（allreduce 分离/原地、reduce 非零 root+非 root 忽略/None、
  allgather、gather、broadcast 位模式含 `-0.0`/NaN 载荷与 pool 零分配、scatter list+block 零分配、
  reduce_scatter 等长+非法拒绝、alltoall 2D/3D）+ 非阻塞 stream CUDA event 链 + 全销毁同端口重建；
  ② 3-rank 默认 8 算子 + 子组 `[1,2]`、`[0,2]`（非前缀/乱序全局编号）+ 重叠子组 + 非成员隔离 +
  非零 root 广播 + 销毁单子组/默认继续/同成员重建。
* 之后按 T19 调整了测试的设备选择/能力门控（commit `d8c0792`）：**2-rank 用例在重构后通过 1 次**；
  **3-rank 用例重构后的复跑在启动前被 WSL GPU 锁卡住，未完成**；`test_nccl.py::test_collective`
  （去掉无条件 skip、动态端口、事件依赖 stream、运行时 gating）**在真实 GPU 上尚未执行过**，
  只做了 Windows collection 检查。这两项明确列为“已实现待真机复测”。
* gpu-env 的独立 `NcclCommunicator` 探针（`notes/nccl_single_gpu_probe.py`）：2/3 rank 的
  allreduce/broadcast/allgather/reduceScatter/send-recv/alltoall/grouped allreduce 全 PASS，
  初始化 0.6–1.5 s；3 rank 峰值显存 8167 MiB / 16376 MiB + Windows 桌面占用 3.5 GB。
* 候选 NCCL benchmark 与 profiler 未运行（需要 WSL GPU；用户要求不再启动 VM）。

**WSL 事故与恢复**：在 C 的 3-rank GPU 测试与 D 的 integration `-m "not cuda"` 全量套件并发运行时
（后者 collection 会 import CuPy → 打开 `/dev/dxg`），WSL 内核 adapter lock
（`dxgglobal_acquire_process_adapter_lock`）被卡死：多个进程 D 状态，`nvidia-smi`/`wsl --shutdown`/
`wsl --list` 全部挂起，`vmmemWSL` 空转，主机一度卡顿。lead 在征得/收到用户“不要启动 VM”的要求后，
最终硬停 WSL VM 并恢复主机（`vmmemWSL`/`vmwp` 消失，仅 `wslservice` 保留），**之后未再运行任何
WSL 命令**。教训记录：WSL GPU 上 CuPy import 与 NCCL 多 rank 测试不可并发；后续应在独立 GPU runner
上串行运行（测试 helper 已可运行时 skip/门控）。WSL 的 ext4 侧数据（`/mnt/d`）未受损，各 worktree 仍可读。

### 8.3 Windows 候选 benchmark（full sweep）与基线对比

命令与产物（`python/benchmarks/results/`）：

```powershell
python python\benchmarks\benchmark_collective.py --full --label candidate-windows-libuv `
  --json python\benchmarks\results\candidate-windows-libuv.json `
  --compare-to python\benchmarks\results\baseline-windows-libuv.json `
  --markdown python\benchmarks\results\delta-windows-libuv.md
```

* 候选：**417 rows, 0 errors, 417 valid, 87 skipped**（skipped：Windows 无 Gloo reduce_scatter 60 条 +
  8-rank 16MiB/256MiB 安全 guard 预算等；均记录原因）；基线 357 rows（38 条 pg/api scatter 因 T01
  `valid:false`，被排除在 delta 外）。候选全部 38 条 pg/api scatter 行 `valid:true`（T01 修复后的合法数据）。
* 相对基线（同一 plan，交替/安静环境单次全量；`candidate-windows-libuv.compare.json`）：
  `improvement 146 / regression 81 / same 92 / new-in-candidate 60 / baseline-invalid 38`。
  中位 P50 变化约 −5%…+10%，大量 <1 ms 行受 Windows 调度/长尾抖动（单点 ±0.1–0.3 ms 即 ±30–100%）。
* **异常值复核**：全量 sweep 的两次运行各出现一处明显离群——第一次 `api` 8-rank allreduce 全部
  20–70 ms（其余层正常），第二次 `broadcast 2×1 MiB` 三层 12–14 ms & `native scatter 2×1 MiB` 8 ms。
  立即复测（`--ops broadcast,scatter --ranks 2,4 --sizes 1MiB,4KiB --layers api,pg,native --repeats 20 --warmup 4`）：
  broadcast 2×1MiB **pg 0.341 / native 0.267 / api 0.587 ms**；native scatter 2×1MiB **0.347 ms**；
  `--ops allreduce --ranks 8 ...` 复测 **api 1.47–4.32 ms**（pg 1.18–4.02 ms）。故将这两处归为共享主机的
  瞬时长尾（首次全量运行紧接 WSL 事故恢复），不当作结构性回退；报告以第二次全量 + 复测为准，并把原始
  JSON 全部保留。少量 <1 ms 的 ±30–50% 差异属噪声范围，不作显著结论。
* 有意义的变化：scatter 修复后 pg/api scatter 从“无有效基线”变为全部有效；alltoall/allgather/reduce
  多为改善（如 api alltoall 2×1MiB −90%、native reduce 2×1MiB −88%、native allreduce 8×16B −57%）。
  公开入口在极小包上比 `pg` 多约 0.3–0.5 ms（actor 调用+executor 交接），大中型消息差异 <10%；
  见 §8.5 的分层与 T11 成本。
* 256 MiB（ranks=2，`candidate-windows-libuv-256MiB.json` + `delta-windows-libuv-256MiB.md`）：
  **15 rows, 0 errors, 15 valid**；`improvement 7 / same 7 / regression 1`。
  native broadcast 150.7 ms（基线 184.6，−18%）、allgather 311.4（−23.5%）、alltoall 157.5（−17.5%）、
  allreduce 2034.9 ms（−3.6%）、reduce 2194.8 ms（+3.3%）；pg reduce +13.5%（1889.7→2145.0 ms，单点长尾）。
* Linux TCP 候选：未跑（WSL 停止）；基线 `baseline-linux-tcp.json` 417 rows 保留（基线 417 valid，
  38 scatter 无效）用于后续在健康 Linux 主机复跑 `--compare-to`。

### 8.4 T06/T09/T12/T14 的 profiler / 分配证据现状

* 基线 CUPTI（`notes/profiler_trace.json`，torch.profiler + CuPy 14.3，WSL）：捕获
  `cupy_not_equal__float32_float32_bool`、`cupy_cub_any_pass1/2`、`cudaDeviceSynchronize`、
  `Memcpy DtoH` 等 broadcast 全量比较路径；`profile_collective.py` 已把这些分类为 `compare_any`/`d2h`/`sync`。
* 候选：**profiler JSON 未采集**（需 WSL GPU；按用户要求停止）。已有替代证据：真 GPU 测试中
  broadcast 位模式保持 & CuPy pool `used_bytes` 无增长；scatter list/block 前后 pool `used_bytes` 相等
  （非 root 无 P×N 临时分配）；`test_nccl_mock.py` 断言 `cupy.concatenate` 0 次、broadcast 单次调用无
  compare/copy、groupStart/groupEnd 平衡；stream/event 链真实 GPU 通过。**待补**：在健康 GPU 上运行
  `python/benchmarks/profile_collective.py --ops broadcast,scatter,alltoall,allreduce --ranks 2 --size 4MiB ...`
  核对 `t06_no_compare_any/t06_no_d2h/t09_nonroot_pool_total_delta_bytes/t12_no_extra_sync_or_d2h/t14_path`。
* T14 native alltoall：CuPy 14.3 `NcclCommunicator` 无 native 方法（运行时能力探测为 False），真机只走
  grouped send/recv；native 分支仅 mock 覆盖（env/mode 可强制）。因此“native vs grouped 延迟比较”**无法在
  当前环境实测**，按运行时能力选择、保留 grouped 回退。

### 8.5 T08/T11/T18 候选专项数据（Windows）

来自 `notes/baseline/t11-phase2-windows.{json,log}`、`notes/evidence-async.md`：

* **T08**：`reduce` 1024×int32 非 root：1 次后 `allocs=1,reuses=0,releases=1,retained=peak_allocated=4096,buffers=1`；
  8 次后 `allocs=1,reuses=7,releases=8,retained=4096`；root 0 次分配；`send_unchanged=true`、root 结果正确、
  非 root recv 未动。交替 4 KiB/16 KiB × 4 dtype 稳态 allocs 稳定、reuses 增长；close 后 retained=0/buffers=0。
  Linux reduce_scatter default+inplace 由 A/B/D 的 WSL 测试覆盖（事故前）。
* **T11**：rank1 延迟 1.2 s，rank0 在公开 `allreduce` 期间：心跳 **88 ticks / 1.226 s**，事件循环 lag
  P50 5.4 ms / P95 20.6 ms / max 22.0 ms；期间 5 次同进程独立 Actor ping **0.32–0.67 ms**；结果 3 正确。
  16 B allreduce rank0 P50：public 598.8 µs、actor_direct 587.3、pg_direct 437.7、native 357.3
  → 缓存命中入口 +11.5 µs；executor+校验相对 PG-direct 约 +150 µs（相对 Phase-1 基线的 ~40 µs，
  线程交接/唤醒约 +100–110 µs，单次带噪运行）。
  行为测试：排队的取消不执行（submitted 3 / completed 1 / cancelled 2 / queued_cancelled 1 /
  running_cancelled 1 / pending 0，FIFO 保持）；`wait_for` 超时后恢复；executor 异常后恢复；
  in-flight 时 PG close 超时保留 context/workspace 并可重试；运行中取消后完整 destroy + reinit。
  重叠：`--mode overlap`（allreduce 64 KiB，delay 300 ms，compute ~73–77 ms，5 rounds）：
  pg 2/4 rank efficiency **0.998/0.998**，native 2/4 **1.005/0.996**（基线 0.057/0.062、−0.002/0.050），
  候选 `candidate-windows-libuv-overlap.json` + `delta-windows-libuv-overlap.md`。
* **T18**：缓存保留（有界 LRU 8，仅本地、带 session generation 失效）。cache-hot vs 每次清空缓存：
  8 个 rank/op/size 格全部改善，P50 降 0–14.2%（均值≈8%），配对中位 6.2–66.2 µs，正收益比例 0.53–0.63
  （如 rank0 allreduce 16B 634.0→582.7 µs，paired 21.9 µs；allgather 4KiB 545.6→484.7，paired 57.7 µs）。
  命中验证（2 次公开调用→1 次 actor_ref 查找）；失效覆盖见 §2 T18。基线 T18 分层脚本的“父进程→RankActor”
  实为 RPC 路径（不可作为本地入口基线），本地分层由 Phase-1 微基准给出：env 0.2 µs、本地 actor_ref
  1.4–2.2 µs、本地 wrapper 3–4.9 µs、fresh entry 5.8–6.9 µs、cached entry 2.9–3.7 µs；公共 16B P50
  基线 358 µs → 候选 599 µs 的差值包含 T11 线程交接成本与校验（见上），缓存收益是其中一部分。

### 8.6 T17e 文档/示例候选改动

* `doc/source/user_guide/collective.rst` 由 219 行扩到 386 行：新增“Groups, ownership and teardown (T15)”、
  “Gloo off-loop execution, ordering and cancellation (T11)”、“Streams, CUDA events and completion (T12)”、
  “Scratch workspace and in-place reduce_scatter (T08)”、“NCCL data path notes (T05/T06/T09/T10/T13/T14)” 五节；
  说明 `destroy_process_group`、`init_process_group(*, pg_options, timeout)`、`COLLECTIVE_TIMEOUT`、
  `COLLECTIVE_RANK_ADDRESS` 恢复规则、CUDA event 示例、取消语义、workspace/inplace 别名条件、native alltoall
  能力探测、单 GPU 多 rank 配方及 CI gating。
* `python/examples/collective_demo.py`：NCCL 示例补 producer→CUDA event→comm stream 依赖（并在同一 stream 上
  顺序入队 broadcast；记录 event 后再读回），符合 T12 完成语义。
* `python/benchmarks/results/repro/`：T01/T03/T04/T07 的基线/候选原始 JSON（含 T07 343 KB 采样）。

## 9. 分支拆分、合并顺序与 PR 栈

本任务按主题拆为 5 个功能分支、独立 worktree 并行开发，均基于 `origin/main` = `08f5771`；
最终合并进 `collective/integration`（未改 upstream main）。worktree 保留在 `D:\workspace\xoscar-wt\`：

| 分支 / worktree | 主题 | 提交（从旧到新） | 任务 |
|---|---|---|---|
| A `collective/gloo-bindings` / `gloo-bindings` | Gloo C++ 绑定正确性、GIL、dtype 分发、workspace、allgatherv、enum | `336c63d` `94cc5ff` `92c6d7d` `b7dc98d` `89f5e8f` | T01/T02/T03/T08(C++)/T16/T17a-c/T17e(pyi) |
| B `collective/validation-and-gloo-api` / `validation` | 共享校验层 + Gloo 接入 + 公开 allreduce algorithm + 能力矩阵/文档 | `c790551` `d4efd83` `7cee0ef` `106d09f` | T04/T07/T17d/T17e |
| C `collective/nccl-and-lifecycle` / `nccl-core` | Session/Store/组身份/代次/销毁重建 + 统一 NCCL 数据路径 + CPU mock/GPU 测试 | `a1c649d` `4c9c326` `8c831ed` `d8c0792` | T05/T06/T09/T10/T12-T15/T19(NCCL) |
| D `collective/async-executor-workspace` / `async` | 有序 executor（phase1）+ integration 上的 Gloo off-loop/Workspace/inplace/入口缓存（phase2） | `0533ab3` + integration `9b417fb` | T08/T11/T18 |
| E `collective/tests-ci-benchmarks` / `tests-bench` | 跨平台测试基础设施、CI、benchmark/profile 工具、基线数据与报告骨架、示例 | `5fc1138` `24c871c` `f6621b5` `191a347` `1b3bc67` | T19/T20/T17e |
| I `collective/integration` / `integration` | 合并与最终验证 | 合并点 `d2b48e9`(A) → `69fb103`(B) → `bc467fb`(C) → `cb46354`(E) → `8e988ec`(D1) → `3238da7`(C T19) → `9b417fb`(D2) → `492242f`(docs) → `05f328a`(results/report) → `71a7b30`(executor fix) → `e8fc8c5`(report) → 本节 PR 说明提交 | 全部 |

**拆分产物（分支已推送 fork `ChengjieLi28/xoscar`）**：lead 已从 integration 历史切出 5 个干净的栈式快照分支，
每个只含对应主题的提交（`git diff <base>..<head>` 已核对；`pr-05` 的树与 integration 完全一致）：

| 栈分支 | base（合并顺序） | 变更规模 |
|---|---|---|
| `collective/pr-01-gloo-bindings` | `main` | 22 files, +3610/−529 |
| `collective/pr-02-validation-gloo-api` | 合入 pr-01 后 / 当前 diff 基于 main（含 pr-01） | 8 files, +4372/−278 |
| `collective/pr-03-nccl-lifecycle` | 合入 pr-02 后 | 12 files, +7229/−982 |
| `collective/pr-04-tests-ci-benchmarks` | 合入 pr-03 后 | 22 files, +150609/−73（含基线 JSON 3.4 MB） |
| `collective/pr-05-async-workspace-final` | 合入 pr-04 后（= 最终 integration 树） | 31 files, +152636/−156（含候选 JSON/报告） |

**PR 状态**：按用户“不要帮我提 PR 先”的指示，未保留任何 open PR。此前仅创建过 #234（pr-01）与 #235
（pr-02），已立即 **closed** 并在各自 PR 留了说明；两者分支仍在 fork，未合并入 upstream。需要时可以按上表
顺序重新开栈式 PR（跨 fork 的 PR 基分支只能是 upstream `main`，因此后续 PR 在依赖合并前会暂时包含前面
提交的 diff），或直接按 `A → B → C → D → E` 合并对应的独立主题分支/worktree。

## 10. 最终签收清单

| 项 | 状态 | 说明/证据 |
|---|---|---|
| T01–T20 均有提交与回归证据；T17a–e 逐项列出 | ✅（T05/T10/T12/T14 真多卡；候选 profile；候选 Linux 全量；旧 test_nccl 真机复测见下行） | §2 表；T17 五行独立 |
| 从待交付提交重建，记录实际加载扩展路径 | ✅ Windows 集成；WSL 集成构建成功 | §8 开头；pyd/`.so` 路径；之后仅文档/结果改动 |
| 签名、绑定、存根、文档、旧位置调用兼容 | ✅ | `test_argument_policy.py`、`test_validation.py::test_public_*`、`test_gloo_bindings_extra` pyi/enum 测试；§8.6 |
| CPU / Windows / Linux / 模拟 / 多卡分开报告 | ✅ / 部分 | Windows 274p；WSL 分支级（§8.2）；mock 46；NCCL 真机仅单物理 GPU 2/3-rank 模拟，真多卡**未验证** |
| 无悬挂任务/线程/端口/失效引用 | ✅（已覆盖范围） | T15 生命周期 11 项（重复 init/destroy，线程/句柄/端口复用，失败回滚，env 恢复）；T11 取消/关闭/重建；T18 失效；`pg.close(timeout)` 超时边界与 `session` RLock 跨 `connectFullMesh` 的残余风险记录于 §8.5/evidence-async |
| 性能：基线/候选原始记录、命令、复现脚本、适用条件 | ✅ Windows；Linux/NCCL 候选未跑 | §4 基线；§8.3–§8.5 候选；`python/benchmarks/results/` + `README.md`；T07 不启用自动阈值；T11 小包 +~100–150 µs 已知成本与 `pg` 直调回退路径 |

**明确未完成/未验证项（不在总表勾为完成）**：

1. **真多卡（≥2 物理 GPU）**：NCCL 真机只做了单物理 GPU 2/3-rank 模拟（组身份/数据路径/stream/生命周期）；
   多 GPU 拓扑/带宽、`device_id=rank` 的多卡路径与 3 卡子组未在本机验证（测试已支持按设备数启用，
   单 GPU+NCCL<2.32 时带原因 skip）。
2. **集成候选 WSL/Linux 全量套件**、Linux candidate benchmark、跨机测试：WSL VM/GPU 事故后按用户要求停止，
   未完成；仅各分支 WSL 结果（§8.2）与集成 WSL 构建成功。
3. **T06/T09/T12/T14 候选 profiler（CUPTI）**：基线有真实 CUPTI 证据，候选仅有真机正确性/pool 零分配/
   mock 断言/stream 事件测试；`profile_collective.py` 已就绪，需健康 GPU 串行跑一次补齐。
4. **`test_nccl.py::test_collective` 重构后真机复测**：无条件 skip 已移除、动态端口/设备选择/事件依赖已改、
   运行时 gating 已加；受 WSL 事故影响未在 GPU 上执行过（Windows collection 检查通过），不计通过。
5. **`test_nccl_gpu.py` 3-rank 用例重构后复测**：重构前 2 项（含 3-rank 子组全套）通过；重构后 2-rank 通过、
   3-rank 在启动前被 WSL GPU 锁卡住未完成。
6. **候选 free-threaded（3.14t）重建/测试**：基线 3.14t WSL 构建 + 2-rank Gloo 冒烟通过；候选未重建
   （CI 已有 `Python 3.14t` job + `CI/test_free_threading.py` helper 检查）。
7. **NCCL native alltoall 真机对比**：CuPy 14.3 无此 binding，native 路径仅 mock 验证；真机走 grouped 回退。
8. 256 MiB 仅 2 ranks；8 ranks 到 16 MiB；256 MiB scatter 因基线 guard 预算跳过；`pg close(timeout)` 在途
   超时、`session.create_subgroup` RLock 跨 connectFullMesh 属已记录残余风险。
9. **WSL 事故教训**：不要在 WSL 上并发 CuPy import + NCCL 多 rank 测试；本报告保留事故记录以便复现者规避。

