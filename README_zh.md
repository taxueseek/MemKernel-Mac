# MemKernel-Mac

[English](README.md) | 简体中文

**面向 Apple Silicon（Metal）深度优化的 [MemKernel](https://github.com/flufy3d/MemKernel) 分支**——代码较上游精简 27%、冷态 Metal 召回提速 3.4×–4.5×、微秒级热缓存命中、单实例共享 Unix Socket Metal 守护进程 + 35 KB 原生 C11 薄代理，以及零外部依赖的本地 **MCP 记忆总线**，一站式适配 Claude Code、Codex、Cursor、OpenCode、Antigravity、`dim` 与 DeepSeek Harness（`dsh`）。

> **上游致谢与血统说明**：全部 Ring-0 内存核心算法（128 KB 五区定长物理布局、8 条物理不变量、原子 Tx 快照回滚、Log-Det 读/淘汰对偶、Facility Location 门控与硬件级 `U > T > A` 信任环防注入隔离）均源自 [`flufy3d/MemKernel`](https://github.com/flufy3d/MemKernel)。本分支完整保留上游提交历史、MIT 协议与纯 C11 ABI（跨平台字节哈希逐位一致），在此基础上针对 macOS Apple Silicon（arm64 + Metal）做原生运行时专精，并补齐模型无关的本地共享 MCP 基础设施。

---

## 原版上游 `flufy3d/MemKernel` 的核心优势（100% 保留）

- **严格定长 $O(1)$ 语义分页内核**：所有压缩 Token 页、128 维 `int8` 向量索引、元数据、实体表、字符串池与二部图全部装入严格 **128 KB（`131,023 B`）** 物理空间；无需 Postgres、Qdrant、Neo4j 或 PyTorch。
- **Unified Ring-0 数学检索引擎**：前向增量 Log-Det 粗排 + 查询条件实体图扩散 + 锁自由 BM25 + Stage-1 Epistemic Zero-Inject 抗幻觉门控 + Stage-2 Facility Location 预算覆盖 + 留一 Log-Det 杠杆率失真淘汰。
- **硬件级 `U > T > A` 信任环隔离**：外部工具日志与子代理输出（`[T]`）、助手内容（`[A]`）永久无法覆写用户规则（`[U]`）。
- **权威基准验证与多端接口**：LoCoMo Full-10 `78.15%`（Cat 5 对抗 `92.60%`，Prompt 降 `95.0%`）、LongMemEval-S `pilot100` `73.00%`（Prompt 降 `98.6%`）、SWE-Bench-CL `63.16%`；内置纯 C11 ABI、实时语音控制、`memkernel serve` 本地 HTTP 服务与 `dsh-memkernel 0.1.2`。

---

## 对比上游 `flufy3d/MemKernel` 的新增与优化

1. **Apple Silicon Metal 推理专项优化（`Qwen3-Embedding-0.6B` + `Qwen3-Reranker-0.6B`）**
   - **Metal 原生 F16 KV Cache**：规避 Apple GPU 上 Q8 KV 触发的逐层 FWHT Hadamard 旋转开销。
   - **持久化 LCP KV 前缀缓存 + 启动预热**：静态系统与指令前缀（Reranker ~57 tok、Embedder ~18 tok）常驻 `seq 0` 并在 GPU 初始化与 MCP `initialize` 后异步预热，消除首查 Metal 管线编译尖峰（`eval_mac_metal.py` Q1：`115.4 ms -> 66.3–68.5 ms`）。
   - **Roofline 标定单次融合重排 + 零成本前缀回填**：按 Apple Silicon 实测阈值 `(B - 1) * q_diff <= 24` 融合小批次重排，并将 `seq 1` 新算前缀写回 `seq 0`（`followup_after_b2`：`94.0 ms -> 59.7 ms`）。
   - **Margin-Aware 自适应级联重排 + ARM64 NEON + macOS 原生库**：在单个 `<= 8` 文档块内完成原生 Metal 重排，搭配 C++ 有界缓存、ARM64 NEON 向量核、`-O3 -mcpu=native`，并直链系统 `zlib`、`libcurl` 与 `Accelerate`。

2. **精简 macOS 专用代码库（零功能回归）**
   - 移除 vendored `miniz`（`-9,454 LOC`）以及 Win32、WinHTTP、CUDA 与 `dlopen` 分支。
   - 全仓库追踪代码从上游 `35,054` 行降至 `25,584` 行（**-27.0%**，已包含共享守护进程、原生 C11 Shim、launchd/SwiftBar 集成与新增测试）；Ring-0 核心（`cpp/src/` 不含 shim + `include/` + `memkernel/`）仅 **`9,225` 行**。
   - 100% 完整保留 C11 ABI（`include/memkernel.h`）、Python API、CLI、WebUI、独立 MCP 模式及全部 `106/106` `pytest` 单元测试。

3. **共享 Unix Socket 守护进程、原生 C11 Shim 与 macOS 原生体验**
   - **单实例共享 Metal 守护进程（`scripts/mcp_daemon.py`）+ 35 KB 原生 C11 薄代理（`build/mac/memkernel-mcp`）**：所有 Agent 窗口通过 `~/.cache/memkernel/daemon.sock`（`0600` + `flock` 单活锁）共享同一份 Metal 双模型，单客户端占用从 `~1.4 GB` 降至 **`< 2 MiB` RSS / `3.1 ms` 启动**，彻底消除多窗口并发覆盖丢数（Lost Update），且支持断线重连并透明重放 `initialize` 握手。
   - **空闲自动卸载权重与 `launchd` Socket Activation**：默认闲置 600 秒自动卸载 Metal 权重归还约 `1.37 GiB` 统一内存（`--idle-unload`），下次查询 ~306 ms 无感热醒；支持 macOS `LaunchAgent` 按需拉起（`mk-mem daemon install`）。
   - **原子 `.npz` 落盘 + `global + project` 双层命名空间 + 零依赖 CJK 2-gram BM25**：`mk_npz.cpp` 采用同目录临时文件 + `fsync` + `rename` 原子替换；`mk_store.cpp` 为中文与中英混排补充 2-gram 稀疏分词（纯 ASCII 英文逐字节零变动）；`auto` 路由自动让 `core` 规则全局生效、项目事实按工作目录隔离。
   - **人类可读只读 Markdown 镜像与零唤醒 SwiftBar 菜单栏**：每次写盘原子更新 `~/.cache/memkernel/readable/*.md`，配合 `mk-mem inspect` / `mk-mem forget <id>` 随时审阅纠错；提供只读状态文件的零唤醒菜单栏插件（`integrations/macos/memkernel.10s.py`）。
   - **双模式无损共存**：默认走共享 Daemon + 原生 C11 Shim；原有独立单进程模式（`scripts/mcp_server.py --standalone --snapshot <file>`）与 Python/C11 SDK 完整保留，`.npz` 文件逐字节互通。

---

## Apple M4 实测基准（16 GB 统一内存，Metal Apple9，`Q8_0`）

| 评测项 | 初始 Mac 移植基线 | `MemKernel-Mac` | 实测提升 / 结果 |
| --- | ---: | ---: | --- |
| 双模型加载（`eval_mac_metal.py`） | `711 ms` | **`189 ms`** | **3.8×** |
| 冷态 `store.read()`（稳态 Q2–Q6） | `269 ms` | **`59.35–78.71 ms`** | **3.4×–4.5×** |
| 热缓存 `store.read()`（1,000 次均值） | `269 ms` | **`0.00356 ms`** | **~75,500×** |
| 冷态 `embed_query`（前缀 KV 复用） | `~20 ms` | **`10.74 ms`** | **~1.9×** |
| 热缓存 `embed_query`（1,000 次均值） | `~20 ms` | **`0.00061 ms`** | **~32,000×** |
| `.npz` 持久化（系统 `zlib` + 原子 `fsync+rename`） | — | **`1.22 ms` 写 / `0.33 ms` 读** | 峰值 RSS ~1.5 GB |
| MCP 客户端启动握手（35 KB C11 Shim vs Python） | `26.4 ms` / `23.0 MiB` | **`3.1 ms` / `1.67 MiB`** | **8.5× 提速**，纯 IPC RTT `0.055 ms` |
| 3 并发 Agent 总内存（真实 Metal `Q8_0`） | `4,453.1 MiB`（并发丢数 `1/3`） | **`1,627.5 MiB`（`3/3` 全留存）** | **-63.5% 内存**，零 Lost Update |
| 空闲 Metal 权重卸载（`--idle-unload 600`） | `1,622.5 MiB` 常驻 | **`223.6 MiB`**（归还 **`1,398.9 MiB`**） | **`306 ms`** 透明热醒 + 召回 |
| `scripts/eval_mac_metal.py`（5 大场景） | `5.5 s` | **`2.9 s`** | **5/5 PASS，Top-1 6/6** |
| C11 ABI（`test_capi`）+ `pytest` | PASS | **PASS** | **`106/106` 全通过** |

> 关于 M4 量化选择：[`configs/mac_metal_128kb.json`](configs/mac_metal_128kb.json) 默认使用 `q8_0`（610 MB/模型），因 Apple9 Metal 原生 `q8_0` 矩阵乘核比 `q4_k_m`（378 MB/模型）快约 2 倍且无精度损失；内存紧张的 8 GB Mac 可在 `~/.config/memkernel/config.json` 中指向 `q4_k_m` GGUF。

---

## 快速开始（macOS Apple Silicon）

### 1. 环境准备与源码编译

依赖 macOS arm64、Xcode Command Line Tools、`cmake`、`ninja`、Python 3.10+，以及同级目录编译好的 [`flufy3d/llama.cpp`](https://github.com/flufy3d/llama.cpp)（commit `1ca68f57c`，放在 `../llama.cpp`）：

```bash
# 1) 创建 Python 虚拟环境
python3 -m venv ../.venv
../.venv/bin/pip install numpy nanobind pytest pyyaml

# 2) 编译启用 Metal 的 llama.cpp
cmake -S ../llama.cpp -B ../llama.cpp/build-memkernel-mac -G Ninja \
  -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=ON \
  -DGGML_METAL=ON -DGGML_METAL_NDEBUG=ON \
  -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_TOOLS=OFF -DLLAMA_CURL=OFF
cmake --build ../llama.cpp/build-memkernel-mac --target llama ggml ggml-base ggml-cpu ggml-metal ggml-blas -j

# 3) 编译 libmemkernel.dylib、test_capi、memkernel/_native*.so 与 35 KB 原生 C11 memkernel-mcp
cmake -S cpp -B build/mac -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DPython_EXECUTABLE="$(pwd)/../.venv/bin/python" \
  -DLLAMA_CPP_DIR="$(pwd)/../llama.cpp" \
  -DLLAMA_CPP_BUILD_DIR="$(pwd)/../llama.cpp/build-memkernel-mac"
cmake --build build/mac -j

# 4) 验证 C11 ABI、全量单测与真实 Metal 场景
./build/mac/test_capi
../.venv/bin/pytest -q
../.venv/bin/python scripts/eval_mac_metal.py
```

将 `qwen3-embedding-0.6b-q8_0.gguf` 与 `qwen3-reranker-0.6b-q8_0.gguf` 放入 `~/.cache/memkernel/models/`（或通过 `MEMKERNEL_MODEL_DIR` 指定路径）。

### 2. 一键接入主流编码 Agent（本地共享 MCP 记忆总线）

```bash
chmod +x scripts/mcp_server.py scripts/mcp_daemon.py scripts/mk_mem_ctl.py
ln -sf "$(pwd)/scripts/mk_mem_ctl.py" "$HOME/.local/bin/mk-mem"

mk-mem on                 # 一键注册原生 C11 memkernel-mcp 到全部主流 Agent 并链接 /memkernel Skill
mk-mem daemon install     # 可选：安装 macOS launchd 按需托管（开机 0 RAM，闲置 600s 自动释放 Metal 权重）
mk-mem daemon status      # 零唤醒查看守护进程与各命名空间状态
mk-mem daemon unload      # 手动立刻释放 Metal 权重（~1.4 GB）归还系统内存
mk-mem inspect            # 在终端查看当前项目或全局槽活跃记忆
mk-mem forget <id>        # 按 item_id 删除误写条目并刷新可读 Markdown 镜像
mk-mem export             # 刷新 ~/.cache/memkernel/readable/*.md 人类可读镜像
mk-mem check              # Apple Silicon 硬件、Metal 显存与 GGUF 适配预检
mk-mem status             # 查看各 Agent 注册状态与存储路径
mk-mem test               # 原生 C11 Shim + 共享 Daemon + Metal 端到端冒烟测试
mk-mem off codex          # 单独关闭某个目标（agy | claude | codex | cursor | opencode | dim | dsh）
```

所有 Agent 配置文件在修改前都会自动生成 `.bak-memkernel` 备份。

在任意已接入的 Agent 对话框中输入 **`/memkernel`** 即可使用 7 个本地 MCP 工具：
- `mem_recall`：本地 Metal 语义 + CJK 2-gram BM25 + 实体图 + 0-decode 重排召回（项目槽自动合并 `global` 核心规则）
- `mem_write`：原子事实写入，强制 `U > T > A` 信任环分级与 `auto` / `project` / `global` 路由
- `mem_supersede`：覆盖旧事实并归档历史（`T`/`A` 禁止覆写 `U`）
- `mem_ingest_tool`：以 `src=T` 隔离写入不可信的工具/CI/子代理日志
- `mem_forget`：按 `item_id` 删除指定条目用于人工审计纠错
- `mem_status` / `mem_sleep`：查看 5-Zone 物理字节压力与守护进程 RSS，或触发低水位整理

如需在 macOS 菜单栏零唤醒查看状态，可将 `integrations/macos/memkernel.10s.py` 软链至 SwiftBar 插件目录。

### 3. Python、C11 与独立单文件直连用法

```python
from memkernel import MemKernelConfig, MemKernelStore, build_retrieval_stack

cfg = MemKernelConfig.load_default()  # macOS 自动选用 configs/mac_metal_128kb.json
tok, emb, rr = build_retrieval_stack(cfg.retrieval, lazy=False)
store = MemKernelStore(tok, emb, rr, config=cfg.store)
store.write_item("svc-auth listens on port 54321 and requires TLS 1.3.", entities=["svc-auth", "TLS"])
hits = store.read("Which port does svc-auth listen on?", max_items=6)
```

- 独立单文件 MCP 模式：`../.venv/bin/python scripts/mcp_server.py --standalone --snapshot /path/to/memory.npz`
- C / C++ / Rust / Swift 原生嵌入：链接 `build/mac/libmemkernel.dylib` 与 [`include/memkernel.h`](include/memkernel.h)（详见 [`docs/c_api.md`](docs/c_api.md) 与 [`examples/c_embed_example.c`](examples/c_embed_example.c)）。

---

## 完整托管会话模式接入非 DeepSeek 模型

通过上述 MCP 模式使用时，**MemKernel 不调用任何外部 LLM API**。如需使用内置的 `MemKernelSession` / `memkernel chat` / `memkernel ui`，可通过环境变量或 `~/.config/memkernel/config.json` 指向任意 OpenAI 兼容接口：

```bash
export MEMKERNEL_BASE_URL="http://127.0.0.1:11434/v1"   # Ollama / llama-server / vLLM / OpenAI / OpenRouter
export MEMKERNEL_MODEL="qwen3:8b"
../.venv/bin/python -m memkernel.cli chat
```

若上游网关不支持严格的 `response_format.json_schema`，在 `~/.config/memkernel/config.json` 中设置 `"json_schema_mode": "json_object"` 或 `"prompt"` 即可。

---

## 架构与数学文档索引

- Ring-0 统一数学原理（Log-Det 对偶、Facility Location 门控与溯源）：[`docs/v05_ring0_math.md`](docs/v05_ring0_math.md)
- 纯 C11 嵌入 ABI 与实时语音控制：[`docs/c_api.md`](docs/c_api.md)
- 业界横向评测对比：[`docs/industry_comparison.md`](docs/industry_comparison.md)
