# MemKernel-Mac

English | [简体中文](README_zh.md)

**Apple Silicon Metal-optimized fork of [MemKernel](https://github.com/flufy3d/MemKernel)** — 27% leaner codebase, 4x faster cold Metal recall, microsecond hot cache hits, shared Unix-socket Metal daemon + 35 KB native C11 shim, and a zero-dependency local **MCP Memory Bus** for Claude Code, Codex, Cursor, OpenCode, Antigravity, `dim`, and DeepSeek Harness (`dsh`).

> **Upstream Attribution**: All core Ring-0 memory algorithms (5-zone fixed-byte layout, 8 physical invariants, atomic Tx rollback, Log-Det read/evict duality, Facility Location gating, and `U > T > A` trust isolation) originate from [`flufy3d/MemKernel`](https://github.com/flufy3d/MemKernel). This fork preserves the upstream commit history and license while specializing the native runtime for macOS Apple Silicon (arm64 + Metal) and adding a model-agnostic local MCP adapter.

---

## What Changed vs. Upstream `flufy3d/MemKernel`

1. **Apple Silicon Metal Inference Optimization (`Qwen3-Embedding-0.6B` + `Qwen3-Reranker-0.6B`)**
   - **F16 KV cache on Metal**: avoids per-layer FWHT Hadamard rotation kernels triggered by Q8 KV on Apple GPUs.
   - **Persistent LCP KV prefix caching**: keeps static system+instruct tokens (~57 tok in Reranker, ~18 tok in Embedder) resident in `seq 0` across queries.
   - **Startup Metal pipeline & prefix prewarm**: warms both the Embedder's 18-token query prefix and the Reranker's 57-token static system+instruct prefix into `seq 0` at GPU init (and asynchronously right after MCP `initialize`), eliminating the cold first-query Metal compile/residency spike (`eval_mac_metal.py` Q1: `115.4 ms -> 66.3–68.5 ms`).
   - **Roofline-calibrated fused 1-pass Metal rerank + zero-cost prefix retention**: uses the empirically calibrated Apple Silicon crossover `(B - 1) * q_diff <= 24` tokens (avoiding wasted query duplication on long queries) and promotes `seq 1`'s newly computed `[lcp, P)` KV back into `seq 0` (`followup_after_b2`: `94.0 ms -> 59.7 ms`).
   - **Margin-aware adaptive cascade rerank + bounded C++ caches**: keeps native Metal reranking inside one `<= 8`-doc chunk with a safe top-`2..3` floor plus all competitive/1-hop/exact-sparse/history candidates (`store.read(max_items=6)` p50: `94.3 ms -> 67.8 ms`), and caches exact embeddings/rerank scores & `mutation_seq_`-validated reads in C++.
   - **ARM64 NEON + macOS native libraries**: NEON `dot_norm_i8_f32` / `dot_f32` / L2-norm kernels, `-O3 -mcpu=native`, and direct linking to system `zlib`, `libcurl`, and `Accelerate`.

2. **Lean macOS-Specialized Codebase (Zero Functional Regressions)**
   - Removed vendored `miniz` (-9,454 LOC) and Win32 / WinHTTP / CUDA / `dlopen` branches.
   - Total tracked LOC: `35,054 -> 25,584` (**-27.0%**, even after adding the shared Unix-socket daemon, native C11 MCP shim, launchd/SwiftBar integration, and 30 new tests); core Ring-0 C++/C11/Python (`cpp/src/` excl. shim + `include/` + `memkernel/`): **`9,225 LOC`**.
   - 100% C11 ABI (`include/memkernel.h`), Python API, CLI, WebUI, standalone MCP mode, and all 106 `pytest` tests preserved intact.

3. **Shared Unix-Socket Daemon, Native C11 Shim & macOS Native Experience**
   - **Single shared Metal daemon (`scripts/mcp_daemon.py`) + native 35 KB C11 shim (`build/mac/memkernel-mcp`)**: all connected Agents share **one** Metal retrieval stack over `~/.cache/memkernel/daemon.sock` (`0600`), cutting per-agent MCP footprint from `~1.4 GB` Python+Metal down to **`< 2 MB` RSS / `< 3 ms` startup** and eliminating multi-agent lost updates.
   - **Idle Metal weight unloading & `launchd` Socket Activation**: automatically unloads GGUF weights after 600s of inactivity (`--idle-unload`, reclaiming ~1.4 GB unified RAM) and transparently warm-reloads (`~189 ms`) on the next query; supports macOS `LaunchAgent` on-demand socket activation (`mk-mem daemon install`).
   - **Atomic `.npz` persistence + dual-layer `global + project` scopes + CJK bi-gram BM25**: `mk_npz.cpp` writes via `tmp + fsync + rename`; `mk_store.cpp` splits CJK runs into bi-grams for Chinese/mixed lexical BM25 without touching ASCII English hashing; `auto` routing keeps `core` rules global while isolating repo facts per workspace.
   - **Human-readable Markdown mirrors & SwiftBar menu bar**: every write atomically updates a read-only mirror in `~/.cache/memkernel/readable/*.md` for instant inspection (`mk-mem inspect` / `mk-mem forget <id>`), paired with a zero-wake SwiftBar plugin (`integrations/macos/memkernel.10s.py`).

---

## Measured Apple M4 Benchmarks (16 GB Unified Memory, Metal Apple9, `Q8_0`)

| Metric | Baseline (Initial Mac Port) | `MemKernel-Mac` | Speedup / Result |
| --- | ---: | ---: | --- |
| Dual-model load (`eval_mac_metal.py`) | 711 ms | **189 ms** | **3.8x** |
| Cold `store.read()` (steady-state Q2–Q6) | 269 ms | **59.35–78.71 ms** | **3.4x–4.5x** |
| Hot cached `store.read()` (1,000-run avg) | 269 ms | **0.00356 ms** | **~75,500x** |
| Cold `embed_query` (prefix KV reuse) | ~20 ms | **10.74 ms** | **~1.9x** |
| Hot `embed_query` (1,000-run avg) | ~20 ms | **0.00061 ms** | **~32,000x** |
| `.npz` persistence (macOS `zlib`, atomic `fsync+rename`) | — | **1.22 ms save / 0.33 ms load** | Peak RSS ~1.5 GB |
| MCP client handshake (35 KB C11 shim vs Python) | 26.4 ms / 23.0 MiB | **3.1 ms / 1.67 MiB** | **8.5x faster**, 0.055 ms IPC RTT |
| 3 concurrent Agents total RSS (real Metal `Q8_0`) | 4,453.1 MiB (lost updates `1/3`) | **1,627.5 MiB (`3/3` preserved)** | **-63.5% RAM**, zero lost updates |
| Idle Metal weight unload (`--idle-unload 600`) | 1,622.5 MiB resident | **223.6 MiB idle** (**1,398.9 MiB reclaimed**) | **306 ms** transparent wake + recall |
| `scripts/eval_mac_metal.py` (5 scenarios) | 5.5 s | **2.9 s** | **5/5 PASS, Top-1 6/6** |
| C11 ABI (`test_capi`) + `pytest` | PASS | **PASS** | `106/106` tests passed |

> Note on quantization on M4: `q8_0` (610 MB/model) is kept as the default in [`configs/mac_metal_128kb.json`](configs/mac_metal_128kb.json) because Apple9 Metal executes native `q8_0` matmul kernels ~2x faster than `q4_k_m` (378 MB/model) while preserving full accuracy. Users on tighter RAM budgets can point `configs/mac_metal_128kb.json` or `~/.config/memkernel/config.json` to `q4_k_m` GGUFs.

---

## Quickstart (macOS Apple Silicon)

### 1. Prerequisites & Build

Requires macOS arm64, Xcode Command Line Tools, `cmake`, `ninja`, Python 3.10+, and [`flufy3d/llama.cpp`](https://github.com/flufy3d/llama.cpp) built at commit `1ca68f57c` alongside this repo (`../llama.cpp`):

```bash
# 1) Create Python venv
python3 -m venv ../.venv
../.venv/bin/pip install numpy nanobind pytest pyyaml

# 2) Build llama.cpp with Metal enabled
cmake -S ../llama.cpp -B ../llama.cpp/build-memkernel-mac -G Ninja \
  -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=ON \
  -DGGML_METAL=ON -DGGML_METAL_NDEBUG=ON \
  -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_TOOLS=OFF -DLLAMA_CURL=OFF
cmake --build ../llama.cpp/build-memkernel-mac --target llama ggml ggml-base ggml-cpu ggml-metal ggml-blas -j

# 3) Build libmemkernel.dylib, test_capi, and memkernel/_native*.so
cmake -S cpp -B build/mac -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DPython_EXECUTABLE="$(pwd)/../.venv/bin/python" \
  -DLLAMA_CPP_DIR="$(pwd)/../llama.cpp" \
  -DLLAMA_CPP_BUILD_DIR="$(pwd)/../llama.cpp/build-memkernel-mac"
cmake --build build/mac -j

# 4) Verify C11 ABI, unit tests, and real Metal scenarios
./build/mac/test_capi
../.venv/bin/pytest -q
../.venv/bin/python scripts/eval_mac_metal.py
```

Place `qwen3-embedding-0.6b-q8_0.gguf` and `qwen3-reranker-0.6b-q8_0.gguf` in `~/.cache/memkernel/models/` (or set `MEMKERNEL_MODEL_DIR`).

### 2. Enable Local MCP Memory Bus Across Mainstream Agents (One Command)

```bash
chmod +x scripts/mcp_server.py scripts/mcp_daemon.py scripts/mk_mem_ctl.py
ln -sf "$(pwd)/scripts/mk_mem_ctl.py" "$HOME/.local/bin/mk-mem"

mk-mem on                 # Register native C11 memkernel-mcp shim across all agents + link /memkernel skill
mk-mem daemon install     # Optional: macOS launchd Socket Activation (0 RAM at boot, 600s idle Metal unload)
mk-mem daemon status      # Zero-wake daemon & scope status inspection
mk-mem daemon unload      # Manually release Metal weights (~1.4 GB) back to macOS immediately
mk-mem inspect            # Inspect active items in current project or global scope
mk-mem forget <id>        # Delete a specific item_id and refresh readable Markdown mirror
mk-mem export             # Refresh ~/.cache/memkernel/readable/*.md human-auditable mirrors
mk-mem check              # Pre-flight Apple Silicon chip, Metal working-set, and GGUF memory fit check
mk-mem status             # Inspect registration state and daemon/store layout
mk-mem test               # End-to-end native C11 shim + shared daemon + Metal smoke test
mk-mem off codex          # Toggle any specific target (agy | claude | codex | cursor | opencode | dim | dsh)
```

All agent config edits automatically create a `.bak-memkernel` backup before writing.

In any supported Agent chat window, type **`/memkernel`** (or ask to recall/remember/supersede facts) to use the 7 MCP tools:
- `mem_recall` — local Metal semantic + CJK bi-gram BM25 + entity graph + 0-decode rerank recall (auto-merges `global` core rules into project scopes)
- `mem_write` — atomic fact write with `U > T > A` trust ring, tiering, and `auto`/`project`/`global` scope routing
- `mem_supersede` — replace outdated facts while archiving history (`T`/`A` blocked from overriding `U`)
- `mem_ingest_tool` — quarantine untrusted tool/CI/subagent logs under `src=T`
- `mem_forget` — delete a specific `item_id` for human audit/correction
- `mem_status` / `mem_sleep` — inspect 5-zone byte pressure + daemon RSS and run low-water eviction

For optional macOS menu bar visibility with zero daemon wake-ups, symlink `integrations/macos/memkernel.10s.py` into your SwiftBar plugins folder.

### 3. Direct Python & C11 Usage

```python
from memkernel import MemKernelConfig, MemKernelStore, build_retrieval_stack

cfg = MemKernelConfig.load_default()  # Auto-selects configs/mac_metal_128kb.json on macOS
tok, emb, rr = build_retrieval_stack(cfg.retrieval, lazy=False)
store = MemKernelStore(tok, emb, rr, config=cfg.store)
store.write_item("svc-auth listens on port 54321 and requires TLS 1.3.", entities=["svc-auth", "TLS"])
hits = store.read("Which port does svc-auth listen on?", max_items=6)
```

For C/C++/Rust/Swift embedding, link `build/mac/libmemkernel.dylib` against [`include/memkernel.h`](include/memkernel.h) (see [`docs/c_api.md`](docs/c_api.md) and [`examples/c_embed_example.c`](examples/c_embed_example.c)).

---

## Using Non-DeepSeek LLMs in Full Managed Session Mode

When using the MCP server above, **no external LLM is called by MemKernel at all**. If you also use `MemKernelSession` / `memkernel chat` / `memkernel ui`, override the OpenAI-compatible endpoint via env vars or `~/.config/memkernel/config.json`:

```bash
export MEMKERNEL_BASE_URL="http://127.0.0.1:11434/v1"   # Ollama / llama-server / vLLM / OpenAI / OpenRouter
export MEMKERNEL_MODEL="qwen3:8b"
../.venv/bin/python -m memkernel.cli chat
```

Set `"json_schema_mode": "json_object"` or `"prompt"` in `~/.config/memkernel/config.json` if your gateway does not support strict `response_format.json_schema`.

---

## Architecture & Mathematical Reference

- Ring-0 unified math (Log-Det duality, Facility Location gate, provenance): [`docs/v05_ring0_math.md`](docs/v05_ring0_math.md)
- Pure-C11 embedding ABI & real-time voice controls: [`docs/c_api.md`](docs/c_api.md)
- Industry comparison: [`docs/industry_comparison.md`](docs/industry_comparison.md)
