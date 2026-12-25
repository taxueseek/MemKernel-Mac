# MemKernel-Mac

[English](README.md) | 简体中文

面向 Apple Silicon（Metal）深度优化的 [`flufy3d/MemKernel`](https://github.com/flufy3d/MemKernel) 分支，内置单实例共享 Unix Socket Metal 守护进程、35 KB 原生 C11 MCP 薄代理与 macOS `launchd` 按需托管，零云端 API 费用接入 Claude Code、Codex、Cursor、OpenCode、Antigravity、`dim` 与 DeepSeek Harness（`dsh`）。

> 完整保留上游 `flufy3d/MemKernel` `v1.2.1` 的提交历史、MIT 协议、纯 C11 ABI（`include/memkernel.h`）与 Ring-0 核心逐字节一致行为。

## 上游核心能力

- **严格定长 128 KB（$O(1)$）语义分页内核**：将压缩 Token 页、128 维 `int8` 向量、元数据、实体图与原子事务区装入严格 `131,023 B` 物理空间并校验 8 条物理不变量，零外部数据库（无需 Postgres、Qdrant、Neo4j 或 PyTorch）。
- **Unified Ring-0 检索与淘汰数学引擎**：前向增量 Log-Det 粗排、实体图扩散、锁自由 BM25、Stage-1 Epistemic 抗幻觉零注入门控、Stage-2 Facility Location 预算覆盖与精确留一 Log-Det 率失真淘汰。
- **硬件级 `U > T > A` 信任环防注入隔离**：不可信的工具与子代理输出（`[T]`）及助手内容（`[A]`）永久无法覆写用户规则（`[U]`）。
- **权威基准与多端接口**：LoCoMo `78.15%`（Prompt 降 `95%`）、LongMemEval-S `pilot100` `73.00%`（Prompt 降 `98.6%`）、SWE-Bench-CL `63.16%`，内置纯 C11 ABI、实时语音控制、`memkernel serve` 与 `dsh-memkernel 0.1.2`。

## MemKernel-Mac 新增与优化

### Apple Silicon Metal 与内核加固

- **Metal 推理专项优化（`Qwen3-Embedding-0.6B` + `Qwen3-Reranker-0.6B`）**：Metal 原生 F16 KV Cache（规避 Q8 FWHT 旋转核开销）、持久化 LCP KV 前缀缓存与启动预热、Roofline 标定单次融合重排（`(B - 1) * q_diff <= 24`）、Margin-Aware 自适应级联重排、ARM64 NEON SIMD，直链系统 `zlib`、`libcurl` 与 `Accelerate`。
- **精简 macOS 代码库**：移除 vendored `miniz`（`-9,454 LOC`）及 Win32 / WinHTTP / CUDA / `dlopen` 分支，全仓较上游精简 `27%`（Ring-0 核心保持 `9,225` 行）。
- **原子 `.npz` 落盘与零依赖 CJK 2-gram BM25**：`mk_npz.cpp` 改用同目录临时文件 + `fsync` + `rename` 原子替换；`mk_store.cpp` 补齐中文与中英混排 2-gram 分词，纯 ASCII 英文逐字节零变动。

### 共享守护进程、原生 C11 Shim 与 macOS 原生体验

- **单实例共享 Unix Socket Metal 守护进程（`scripts/mcp_daemon.py`）**：多个 Agent 窗口通过 `~/.cache/memkernel/daemon.sock`（`0600` + `flock`）共享唯一一份 Metal 模型并串行落盘，3 并发内存直降 `63.5%`，彻底消除并发覆写丢数。
- **35 KB 原生 arm64 C11 薄代理（`build/mac/memkernel-mcp`）**：支持换行与 `Content-Length` 双 framing、按需拉起守护进程、自动透传 `cwd`，断线重连时透明重放 `initialize` 握手（`3.1 ms` 握手、`1.67 MiB` RSS、`0.055 ms` IPC RTT）。
- **`global + project` 双层命名空间与空闲 Metal 卸载**：`tier="core"` 全局规则自动合并进各项目 `profile`，项目事实按工作目录隔离；`--idle-unload 600` 闲置自动归还约 `1.37 GiB` 统一内存，下次调用 `~306 ms` 透明热醒。
- **macOS 原生运维与可观测性**：`launchd` Socket Activation（`mk-mem daemon install`）、原子只读 Markdown 镜像（`~/.cache/memkernel/readable/*.md`）、`mem_forget` 与 `mk-mem inspect|forget|export`、`mk-mem check` 硬件显存预检，以及零唤醒 SwiftBar 菜单栏插件（`integrations/macos/memkernel.10s.py`）。
- **双模式无损共存**：默认走共享守护进程 + 原生 C11 Shim；原有独立单文件 MCP（`--standalone --snapshot`）、Python SDK 与 C11 ABI 完整保留且 `.npz` 逐字节互通。

## Apple M4 实测基准（16 GB 统一内存，Metal Apple9，`Q8_0`）

| 指标 | 基线 | `MemKernel-Mac` | 实测提升 / 结果 |
| --- | ---: | ---: | --- |
| 双模型加载（`eval_mac_metal.py`） | `711 ms` | **`189 ms`** | **3.8×** |
| 冷态 `store.read()`（稳态 Q2–Q6） | `269 ms` | **`59.35–78.71 ms`** | **3.4×–4.5×** |
| 热缓存 `store.read()`（1,000 次均值） | `269 ms` | **`0.00356 ms`** | **~75,500×** |
| MCP 握手（C11 Shim vs Python） | `26.4 ms` / `23.0 MiB` | **`3.1 ms` / `1.67 MiB`** | **8.5× 提速**（IPC `0.055 ms`） |
| 3 并发 Agent 总内存与写入（`Q8_0`） | `4,453 MiB`（留存 `1/3`） | **`1,627 MiB`（留存 `3/3`）** | **-63.5% 内存**，零丢数 |
| 空闲权重卸载（`--idle-unload 600`） | `1,622 MiB` 常驻 | **`224 MiB` 闲置**（`-1,399 MiB`） | **`306 ms`** 热醒 + 召回 |
| Metal 端到端场景（`eval_mac_metal.py`） | `5.5 s` | **`2.9 s`** | **5/5 PASS，Top-1 6/6** |
| 回归门禁（`test_capi` + `pytest`） | PASS | **PASS** | C11 哈希一致 + **`106/106`** |

> [`configs/mac_metal_128kb.json`](configs/mac_metal_128kb.json) 默认使用 `q8_0`（610 MB/模型），因 Apple9 Metal 运行原生 `q8_0` 比 `q4_k_m` 快约 2 倍且无精度损失；8 GB 内存 Mac 可在 `~/.config/memkernel/config.json` 中切换为 `q4_k_m`。

## 快速开始

### 1. 源码编译（macOS arm64）

需要 Xcode Command Line Tools、`cmake`、`ninja`、Python 3.10+，以及同级目录编译好的 [`flufy3d/llama.cpp`](https://github.com/flufy3d/llama.cpp)（commit `1ca68f57c`，路径 `../llama.cpp`）。将 `qwen3-embedding-0.6b-q8_0.gguf` 与 `qwen3-reranker-0.6b-q8_0.gguf` 放入 `~/.cache/memkernel/models/`（或设置 `MEMKERNEL_MODEL_DIR`）。

```bash
# 1) 创建 Python 虚拟环境
python3 -m venv ../.venv
../.venv/bin/pip install numpy nanobind pytest pyyaml

# 2) 编译 Metal 版 llama.cpp
cmake -S ../llama.cpp -B ../llama.cpp/build-memkernel-mac -G Ninja \
  -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=ON \
  -DGGML_METAL=ON -DGGML_METAL_NDEBUG=ON \
  -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_TOOLS=OFF -DLLAMA_CURL=OFF
cmake --build ../llama.cpp/build-memkernel-mac --target llama ggml ggml-base ggml-cpu ggml-metal ggml-blas -j

# 3) 编译 libmemkernel.dylib、test_capi、memkernel/_native*.so 与 memkernel-mcp
cmake -S cpp -B build/mac -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DPython_EXECUTABLE="$(pwd)/../.venv/bin/python" \
  -DLLAMA_CPP_DIR="$(pwd)/../llama.cpp" \
  -DLLAMA_CPP_BUILD_DIR="$(pwd)/../llama.cpp/build-memkernel-mac"
cmake --build build/mac -j

# 4) 验证 C11 ABI、全量单测与真实 Metal 场景
./build/mac/test_capi && ../.venv/bin/pytest -q && ../.venv/bin/python scripts/eval_mac_metal.py
```

### 2. 一键接入本地 MCP 记忆总线

```bash
chmod +x scripts/mcp_server.py scripts/mcp_daemon.py scripts/mk_mem_ctl.py
ln -sf "$(pwd)/scripts/mk_mem_ctl.py" "$HOME/.local/bin/mk-mem"

mk-mem on                 # 一键注册原生 C11 Shim 到全部主流 Agent 并链接 /memkernel Skill（自动备份 .bak-memkernel）
mk-mem daemon install     # 启用 macOS launchd 按需托管（开机 0 RAM，闲置 600s 自动释放 Metal 权重）
mk-mem check              # Apple Silicon 硬件、Metal 显存与 GGUF 适配预检
mk-mem test               # 原生 C11 Shim + 共享 Daemon + Metal 端到端冒烟测试
```

日常审计与运维命令：`mk-mem status`、`mk-mem daemon status|unload|stop`、`mk-mem inspect`、`mk-mem forget <id>`、`mk-mem export`、`mk-mem off <target>`。将 `integrations/macos/memkernel.10s.py` 软链到 SwiftBar 插件目录即可零唤醒查看状态。

在 Agent 中通过 `/memkernel` 使用的 7 个本地 MCP 工具：`mem_recall`、`mem_write`、`mem_supersede`、`mem_ingest_tool`、`mem_forget`、`mem_status`、`mem_sleep`。

## 独立模式与直接集成

- **独立单文件 MCP**：`../.venv/bin/python scripts/mcp_server.py --standalone --snapshot /path/to/memory.npz`
- **C / C++ / Rust / Swift 嵌入**：链接 `build/mac/libmemkernel.dylib` 与 [`include/memkernel.h`](include/memkernel.h)（示例见 [`examples/c_embed_example.c`](examples/c_embed_example.c)）。
- **Python 直接调用**：

```python
from memkernel import MemKernelConfig, MemKernelStore, build_retrieval_stack

cfg = MemKernelConfig.load_default()
tok, emb, rr = build_retrieval_stack(cfg.retrieval, lazy=False)
store = MemKernelStore(tok, emb, rr, config=cfg.store)
store.write_item("svc-auth listens on port 54321 and requires TLS 1.3.", entities=["svc-auth", "TLS"])
hits = store.read("Which port does svc-auth listen on?", max_items=6)
```

- **托管会话模式接入非 DeepSeek LLM**（`memkernel chat` / `ui`；MCP 模式不调用外部 LLM）：设置环境变量 `MEMKERNEL_BASE_URL` 与 `MEMKERNEL_MODEL`（若网关不支持严格 `json_schema`，在 `~/.config/memkernel/config.json` 设置 `"json_schema_mode": "json_object"` 即可）。

## 参考文档

- Ring-0 统一数学原理（Log-Det 对偶、Facility Location 门控与溯源）：[`docs/v05_ring0_math.md`](docs/v05_ring0_math.md)
- 纯 C11 嵌入 ABI 与实时语音控制：[`docs/c_api.md`](docs/c_api.md)
- 业界横向评测对比：[`docs/industry_comparison.md`](docs/industry_comparison.md)
