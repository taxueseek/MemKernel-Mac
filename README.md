# MemKernel-Mac

English | [简体中文](README_zh.md)

Apple Silicon Metal-optimized fork of [`flufy3d/MemKernel`](https://github.com/flufy3d/MemKernel) with a shared Unix-socket Metal daemon, a 35 KB native C11 MCP shim, and macOS `launchd` integration for Claude Code, Codex, Cursor, OpenCode, Antigravity, `dim`, and DeepSeek Harness (`dsh`).

> Preserves upstream commit history, MIT license, pure C11 ABI (`include/memkernel.h`), and byte-identical Ring-0 core behavior from `flufy3d/MemKernel` `v1.2.1`.

## Upstream Foundation

- **Fixed-byte 128 KB ($O(1)$) semantic paging kernel**: packs compressed token pages, 128-dim `int8` vectors, metadata, entity graph, and atomic Tx buffer into `131,023 B` verified by 8 physical invariants, with zero external databases (no Postgres, Qdrant, Neo4j, or PyTorch).
- **Unified Ring-0 retrieval & eviction math**: incremental Log-Det coarse retrieval, entity-graph diffusion, lock-free BM25, Stage-1 Epistemic Zero-Inject Gate, Stage-2 Facility Location selection, and exact Leave-One-Out Log-Det eviction.
- **Hardware-enforced `U > T > A` trust isolation**: untrusted tool/subagent output (`[T]`) and assistant notes (`[A]`) can never overwrite user rules (`[U]`).
- **Proven benchmarks & interfaces**: LoCoMo `78.15%` (`-95%` prompt tokens), LongMemEval-S `pilot100` `73.00%` (`-98.6%` prompt tokens), SWE-Bench-CL `63.16%`, pure C11 ABI, real-time voice controls, `memkernel serve`, and `dsh-memkernel 0.1.2`.

## What MemKernel-Mac Adds

### Apple Silicon Metal & Core Hardening

- **Metal inference optimization (`Qwen3-Embedding-0.6B` + `Qwen3-Reranker-0.6B`)**: F16 KV cache (avoids Metal Q8 FWHT overhead), persistent LCP KV prefix caching with startup prewarm, roofline-calibrated fused small-batch rerank (`(B - 1) * q_diff <= 24`), margin-aware adaptive cascade rerank, ARM64 NEON SIMD, and direct linking to system `zlib`, `libcurl`, and `Accelerate`.
- **Lean macOS codebase**: removes vendored `miniz` (`-9,454 LOC`) and Win32 / WinHTTP / CUDA / `dlopen` paths (`27%` smaller than upstream; Ring-0 core `9,225 LOC`).
- **Atomic `.npz` persistence & CJK bi-gram BM25**: `mk_npz.cpp` saves via temp file + `fsync` + `rename`; `mk_store.cpp` splits CJK and mixed CJK/ASCII runs into bi-grams while keeping ASCII English tokenization byte-identical.

### Shared Daemon, Native C11 Shim & macOS UX

- **Shared Unix-socket Metal daemon (`scripts/mcp_daemon.py`)**: all Agent windows share one Qwen3-0.6B Metal stack over `~/.cache/memkernel/daemon.sock` (`0600` + `flock`), serializing writes to eliminate lost updates (`-63.5%` RAM across 3 concurrent agents).
- **35 KB native arm64 C11 shim (`build/mac/memkernel-mcp`)**: supports newline and `Content-Length` framing, auto-starts the daemon on demand, attaches `cwd`, and replays `initialize` transparently on reconnect (`3.1 ms` handshake, `1.67 MiB` RSS, `0.055 ms` IPC RTT).
- **Dual-layer `global + project` scopes & idle Metal unload**: `tier="core"` rules stay in `global.npz` and auto-merge into every project profile while repo facts stay isolated per workspace; `--idle-unload 600` reclaims `~1.37 GiB` unified RAM when idle and warm-reloads in `~306 ms`.
- **macOS native operations**: `launchd` Socket Activation (`mk-mem daemon install`), atomic read-only Markdown mirrors (`~/.cache/memkernel/readable/*.md`), `mem_forget` / `mk-mem inspect|forget|export`, `mk-mem check` hardware fit planner, and a zero-wake SwiftBar menu bar plugin (`integrations/macos/memkernel.10s.py`).
- **Dual-mode coexistence**: shared daemon mode is the default; standalone single-file MCP (`--standalone --snapshot`), Python SDK, and C11 ABI remain fully intact and byte-compatible.

## Apple M4 Benchmarks (16 GB Unified RAM, Metal Apple9, `Q8_0`)

| Metric | Baseline | `MemKernel-Mac` | Gain / Result |
| --- | ---: | ---: | --- |
| Dual-model load (`eval_mac_metal.py`) | `711 ms` | **`189 ms`** | **3.8x** |
| Cold `store.read()` (steady-state Q2–Q6) | `269 ms` | **`59.35–78.71 ms`** | **3.4x–4.5x** |
| Hot cached `store.read()` (1,000-run avg) | `269 ms` | **`0.00356 ms`** | **~75,500x** |
| MCP client handshake (C11 shim vs Python) | `26.4 ms` / `23.0 MiB` | **`3.1 ms` / `1.67 MiB`** | **8.5x faster** (`0.055 ms` IPC) |
| 3 concurrent Agents RSS & writes (`Q8_0`) | `4,453 MiB` (`1/3` kept) | **`1,627 MiB` (`3/3` kept)** | **-63.5% RAM**, zero lost updates |
| Idle weight unload (`--idle-unload 600`) | `1,622 MiB` resident | **`224 MiB` idle** (`-1,399 MiB`) | **`306 ms`** wake + recall |
| Metal E2E scenarios (`eval_mac_metal.py`) | `5.5 s` | **`2.9 s`** | **5/5 PASS, Top-1 6/6** |
| Verification gates (`test_capi` + `pytest`) | PASS | **PASS** | Byte-identical ABI + **`106/106`** |

> `q8_0` (610 MB/model) is the default in [`configs/mac_metal_128kb.json`](configs/mac_metal_128kb.json) because Apple9 Metal runs native `q8_0` ~2x faster than `q4_k_m` at full accuracy. On 8 GB Macs, point `~/.config/memkernel/config.json` to `q4_k_m`.

## Quickstart

### 1. Build from Source (macOS arm64)

Requires Xcode Command Line Tools, `cmake`, `ninja`, Python 3.10+, and [`flufy3d/llama.cpp`](https://github.com/flufy3d/llama.cpp) (commit `1ca68f57c`) at `../llama.cpp`. Place `qwen3-embedding-0.6b-q8_0.gguf` and `qwen3-reranker-0.6b-q8_0.gguf` in `~/.cache/memkernel/models/` (or set `MEMKERNEL_MODEL_DIR`).

```bash
# 1) Python venv
python3 -m venv ../.venv
../.venv/bin/pip install numpy nanobind pytest pyyaml

# 2) Build llama.cpp with Metal
cmake -S ../llama.cpp -B ../llama.cpp/build-memkernel-mac -G Ninja \
  -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=ON \
  -DGGML_METAL=ON -DGGML_METAL_NDEBUG=ON \
  -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_TOOLS=OFF -DLLAMA_CURL=OFF
cmake --build ../llama.cpp/build-memkernel-mac --target llama ggml ggml-base ggml-cpu ggml-metal ggml-blas -j

# 3) Build libmemkernel.dylib, test_capi, memkernel/_native*.so, and memkernel-mcp
cmake -S cpp -B build/mac -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DPython_EXECUTABLE="$(pwd)/../.venv/bin/python" \
  -DLLAMA_CPP_DIR="$(pwd)/../llama.cpp" \
  -DLLAMA_CPP_BUILD_DIR="$(pwd)/../llama.cpp/build-memkernel-mac"
cmake --build build/mac -j

# 4) Verify C11 ABI, unit tests, and real Metal scenarios
./build/mac/test_capi && ../.venv/bin/pytest -q && ../.venv/bin/python scripts/eval_mac_metal.py
```

### 2. Enable Local MCP Memory Bus

```bash
chmod +x scripts/mcp_server.py scripts/mcp_daemon.py scripts/mk_mem_ctl.py
ln -sf "$(pwd)/scripts/mk_mem_ctl.py" "$HOME/.local/bin/mk-mem"

mk-mem on                 # Register native C11 shim across all agents + link /memkernel skill (auto-backups .bak-memkernel)
mk-mem daemon install     # Enable macOS launchd Socket Activation (0 RAM at boot, 600s idle Metal unload)
mk-mem check              # Pre-flight Apple Silicon chip, Metal working-set, and GGUF fit check
mk-mem test               # End-to-end C11 shim + shared daemon + Metal smoke test
```

Daily inspection & maintenance: `mk-mem status`, `mk-mem daemon status|unload|stop`, `mk-mem inspect`, `mk-mem forget <id>`, `mk-mem export`, `mk-mem off <target>`. Symlink `integrations/macos/memkernel.10s.py` into SwiftBar for an optional zero-wake menu bar indicator.

MCP tools available via `/memkernel`: `mem_recall`, `mem_write`, `mem_supersede`, `mem_ingest_tool`, `mem_forget`, `mem_status`, `mem_sleep`.

## Standalone & Direct Integration

- **Standalone single-file MCP**: `../.venv/bin/python scripts/mcp_server.py --standalone --snapshot /path/to/memory.npz`
- **C / C++ / Rust / Swift**: link `build/mac/libmemkernel.dylib` with [`include/memkernel.h`](include/memkernel.h) (see [`examples/c_embed_example.c`](examples/c_embed_example.c)).
- **Direct Python**:

```python
from memkernel import MemKernelConfig, MemKernelStore, build_retrieval_stack

cfg = MemKernelConfig.load_default()
tok, emb, rr = build_retrieval_stack(cfg.retrieval, lazy=False)
store = MemKernelStore(tok, emb, rr, config=cfg.store)
store.write_item("svc-auth listens on port 54321 and requires TLS 1.3.", entities=["svc-auth", "TLS"])
hits = store.read("Which port does svc-auth listen on?", max_items=6)
```

- **Non-DeepSeek LLMs in managed session mode** (`memkernel chat` / `ui`; MCP mode calls no external LLM): set `MEMKERNEL_BASE_URL` and `MEMKERNEL_MODEL` (and `"json_schema_mode": "json_object"` in `~/.config/memkernel/config.json` if needed).

## Documentation

- Ring-0 math (Log-Det duality, Facility Location gate, provenance): [`docs/v05_ring0_math.md`](docs/v05_ring0_math.md)
- Pure-C11 ABI & real-time voice controls: [`docs/c_api.md`](docs/c_api.md)
- Industry comparison: [`docs/industry_comparison.md`](docs/industry_comparison.md)
