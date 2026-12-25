# dsh-memkernel

[![npm](https://img.shields.io/npm/v/dsh-memkernel)](https://www.npmjs.com/package/dsh-memkernel) [![license](https://img.shields.io/npm/l/dsh-memkernel)](https://github.com/flufy3d/MemKernel/blob/main/LICENSE) [![GitHub stars](https://img.shields.io/github/stars/flufy3d/MemKernel?style=flat)](https://github.com/flufy3d/MemKernel)

**Long-term memory for [DeepSeek Harness](https://github.com/deepseek-ai/deepseek-harness) (`dsh`).** Tell it something once, and it knows it in your next session. | [**中文说明**](#中文说明)

```text
Session 1   You:  The staging port of this project is 7443.

Session 2   You:  Which staging port does this project use?
            dsh:  It is 7443.
```

- **Automatic**: matching memories are added to each message you send. You don't have to ask for them.
- **Fixed size**: 128 KB of memory per project, however long you use it. When it is full, less useful facts make room.
- **Separate projects**: each git repository has its own memory.
- **Clear sources**: only what you typed yourself counts as said by you. Tool output can never pass as your words.
- **Kept on your computer**: the memory files and the search are local. No database, no cloud account.

The memory comes from [MemKernel](https://github.com/flufy3d/MemKernel), a small C++ engine that runs as a service on your computer. In its [own benchmark](https://github.com/flufy3d/MemKernel/blob/main/README.md#in-plain-words), it answered as many of 100 long-memory questions as reading the full chat history did (73), with 98.6% fewer input tokens. That test ran MemKernel by itself, not this plugin.

## Install

You need Python 3.12, about 1.3 GB for two local models, and a DeepSeek API key or another [supported model](https://github.com/flufy3d/MemKernel/blob/main/docs/dsh.md#1-start-the-service).

**1. Install MemKernel** (1.2.1 or newer; see the [latest release](https://github.com/flufy3d/MemKernel/releases/latest)). Run the line for your system:

```bash
# Windows x64
pip install https://github.com/flufy3d/MemKernel/releases/download/v1.2.1/memkernel-1.2.1-cp312-cp312-win_amd64.whl
# Linux x86_64 (Ubuntu 24.04 or newer)
pip install https://github.com/flufy3d/MemKernel/releases/download/v1.2.1/memkernel-1.2.1-cp312-cp312-linux_x86_64.whl
# Linux ARM64 (Ubuntu 24.04 or newer)
pip install https://github.com/flufy3d/MemKernel/releases/download/v1.2.1/memkernel-1.2.1-cp312-cp312-linux_aarch64.whl
# macOS 14 or newer, Apple silicon
pip install https://github.com/flufy3d/MemKernel/releases/download/v1.2.1/memkernel-1.2.1-cp312-cp312-macosx_14_0_arm64.whl
```

Do not use `pip install memkernel`: that name on PyPI is a different project.

**2. Download the two models:**

```bash
# Linux and macOS
mkdir -p ~/.cache/memkernel/models && cd ~/.cache/memkernel/models
curl -L -o qwen3-embedding-0.6b-q8_0.gguf https://huggingface.co/Qwen/Qwen3-Embedding-0.6B-GGUF/resolve/main/Qwen3-Embedding-0.6B-Q8_0.gguf
curl -L -o qwen3-reranker-0.6b-q8_0.gguf https://huggingface.co/ggml-org/Qwen3-Reranker-0.6B-Q8_0-GGUF/resolve/main/qwen3-reranker-0.6b-q8_0.gguf
```

```powershell
# Windows
mkdir "$env:LOCALAPPDATA\memkernel\models" -Force; cd "$env:LOCALAPPDATA\memkernel\models"
curl.exe -L -o qwen3-embedding-0.6b-q8_0.gguf https://huggingface.co/Qwen/Qwen3-Embedding-0.6B-GGUF/resolve/main/Qwen3-Embedding-0.6B-Q8_0.gguf
curl.exe -L -o qwen3-reranker-0.6b-q8_0.gguf https://huggingface.co/ggml-org/Qwen3-Reranker-0.6B-Q8_0-GGUF/resolve/main/qwen3-reranker-0.6b-q8_0.gguf
```

**3. Start the service** and keep it running while you use dsh:

```bash
# Linux and macOS
export DEEPSEEK_API_KEY=...
memkernel serve --provider deepseek
```

```powershell
# Windows
$env:DEEPSEEK_API_KEY = "..."
memkernel serve --provider deepseek
```

**4. Install the plugin**, then restart dsh:

```bash
dsh plugin --profile web add dsh-memkernel
```

For `dsh headless`, use `--profile headless`.

**5. Try it**: tell dsh a fact about your project, wait about ten seconds, open a **new** session in the same project and ask for it.

Tested on Windows 11 with dsh 0.3.0-rc.4, 0.3.0-rc.5 and 0.4.0-alpha.1. dsh is a developer preview, so the plugin accepts 0.3.x and 0.4.x only.

**Speed**: the prebuilt Windows and Linux packages above run on the CPU. Once a project has many memories, a recall can add 3 to 4 seconds to a message. An NVIDIA GPU or an Apple silicon Mac is much faster; for NVIDIA, see the [CUDA packages](https://github.com/flufy3d/MemKernel/releases/latest).

## What leaves your computer

- **To the model from step 3**, which turns conversations into short facts: your messages, the agent's replies, and up to 4000 characters of tool output per turn, which can include file contents. Use a [local model](https://github.com/flufy3d/MemKernel/blob/main/docs/dsh.md#1-start-the-service) to avoid this, or set `maxToolChars: 0` to leave tool output out.
- **To the model dsh uses**: recalled memories, as part of your conversation.
- **Nowhere else**: the memory files stay on your computer.

## How it works

- **Recall**: each message you send adds up to eight matching memories to that step, once per message, in a `<memkernel-memory>` block marked as reference data.
- **Profile**: lasting facts and rules you stated become a system-prompt section.
- **Writing**: when a turn ends, your words, the reply and shortened tool output go to the service as separate trust levels (U, A, T). Recalled memory is not stored again.
- **`memory_recall`**: a tool the model can use to look up something else.
- **Failure**: if the service is down or slow, dsh continues without memory and prints one warning per outage.

## Settings

| Setting | Default | Meaning |
|---|---|---|
| `port` | `8849` | Port of `memkernel serve` on this computer |
| `dataDir` | the service's default | Folder with the service's token file |
| `timeoutMs` | `8000` | Longest wait for the service. A full recall with the Q8_0 models took about 4 seconds on a laptop CPU; a GPU is much faster |
| `maxRecalledItems` | `8` | Most memories added to one message (1 to 20) |
| `maxToolChars` | `4000` | Most characters of tool output remembered per turn; `0` for none |
| `trustClientPrompts` | `false` | Treat prompts from SDK and ACP clients as typed by the user |

To change one, add an entry to `$DSH_HOME/profiles/<profile>/cordis.patch.yml`:

```yaml
- id: memkernel
  config:
    timeoutMs: 15000
```

## Problems

If the service is down or slow, dsh works as usual without memory and prints one warning starting with `[memkernel]` in its terminal.

| Warning | What to do |
|---|---|
| `cannot reach MemKernel`, `no MemKernel token` | Start `memkernel serve`. |
| `did not answer within 8000 ms` | Raise `timeoutMs`. |
| `cannot store new memories` | The model from step 3 fails, often because of a missing API key. |

More in the [full guide](https://github.com/flufy3d/MemKernel/blob/main/docs/dsh.md#problems). Questions and bugs: [GitHub issues](https://github.com/flufy3d/MemKernel/issues).

## Whose words count as yours

dsh gives user-role messages a `source`, but several plugins write `{ kind: 'user' }` for text no person typed. The rules in [`src/trust.ts`](https://github.com/flufy3d/MemKernel/blob/main/integrations/dsh/src/trust.ts) are therefore strict:

- In a subagent session, nothing is yours: the parent model wrote the prompts.
- In the web UI, only messages with an `rpcId` are yours, which the browser's prompt call adds.
- In `dsh headless` and other local front ends, plain `user` messages are yours, unless an agent's shell tool started that dsh.
- Messages from another signed-in person are not yours.

All other user-role messages are skipped, not stored with less trust.

One gap remains: in `dsh headless`, a plugin that sends plain `user` messages cannot be told apart from you.

## 中文说明

**给 DeepSeek Harness（`dsh`）加上长期记忆**：说过一次的事，下次新开会话它还记得。

- **自动想起**：你每发一条消息，相关的记忆会自动带上，不用提醒它去查。
- **大小固定**：每个项目 128 KB，用多久都不变大。满了会给更有用的内容腾位置。
- **项目分开**：每个 git 仓库各有一份记忆。
- **来源清楚**：只有你亲手输入的内容才算你说的，工具输出冒充不了你。
- **存在本机**：记忆文件和检索都在你的电脑上，不用数据库，也不用注册云服务。

### 安装

需要 Python 3.12、约 1.3 GB 空间放两个本地模型，以及一个 DeepSeek API key（也可以用[其他模型或本地模型](https://github.com/flufy3d/MemKernel/blob/main/docs/dsh.md#1-start-the-service)）。

**1. 安装 MemKernel**（1.2.1 或更新，见[最新版本](https://github.com/flufy3d/MemKernel/releases/latest)），只运行对应你系统的那一行：

```bash
# Windows x64
pip install https://github.com/flufy3d/MemKernel/releases/download/v1.2.1/memkernel-1.2.1-cp312-cp312-win_amd64.whl
# Linux x86_64（Ubuntu 24.04 及以上）
pip install https://github.com/flufy3d/MemKernel/releases/download/v1.2.1/memkernel-1.2.1-cp312-cp312-linux_x86_64.whl
# Linux ARM64（Ubuntu 24.04 及以上）
pip install https://github.com/flufy3d/MemKernel/releases/download/v1.2.1/memkernel-1.2.1-cp312-cp312-linux_aarch64.whl
# macOS 14 及以上，Apple 芯片
pip install https://github.com/flufy3d/MemKernel/releases/download/v1.2.1/memkernel-1.2.1-cp312-cp312-macosx_14_0_arm64.whl
```

不要用 `pip install memkernel`，PyPI 上的这个名字是别人的项目。

**2. 下载两个模型：**

```bash
# Linux 和 macOS
mkdir -p ~/.cache/memkernel/models && cd ~/.cache/memkernel/models
curl -L -o qwen3-embedding-0.6b-q8_0.gguf https://huggingface.co/Qwen/Qwen3-Embedding-0.6B-GGUF/resolve/main/Qwen3-Embedding-0.6B-Q8_0.gguf
curl -L -o qwen3-reranker-0.6b-q8_0.gguf https://huggingface.co/ggml-org/Qwen3-Reranker-0.6B-Q8_0-GGUF/resolve/main/qwen3-reranker-0.6b-q8_0.gguf
```

```powershell
# Windows
mkdir "$env:LOCALAPPDATA\memkernel\models" -Force; cd "$env:LOCALAPPDATA\memkernel\models"
curl.exe -L -o qwen3-embedding-0.6b-q8_0.gguf https://huggingface.co/Qwen/Qwen3-Embedding-0.6B-GGUF/resolve/main/Qwen3-Embedding-0.6B-Q8_0.gguf
curl.exe -L -o qwen3-reranker-0.6b-q8_0.gguf https://huggingface.co/ggml-org/Qwen3-Reranker-0.6B-Q8_0-GGUF/resolve/main/qwen3-reranker-0.6b-q8_0.gguf
```

**3. 启动服务**，用 dsh 时让它一直开着：

```bash
# Linux 和 macOS
export DEEPSEEK_API_KEY=...
memkernel serve --provider deepseek
```

```powershell
# Windows
$env:DEEPSEEK_API_KEY = "..."
memkernel serve --provider deepseek
```

**4. 安装插件**，然后重启 dsh：

```bash
dsh plugin --profile web add dsh-memkernel
```

用 `dsh headless` 的话，把 `web` 换成 `headless`。

**5. 试一下**：告诉 dsh 一件关于项目的事，等十秒左右，在同一个项目里**新开**一个会话再问它。

### 使用前要知道

- **哪些内容会发出去**：第 3 步选的模型负责把对话整理成一条条事实，所以会收到你的消息、AI 的回复，以及每轮最多 4000 字符的工具输出（可能包含文件内容）。不想发出去，可以换成本地模型，或把 `maxToolChars` 设为 `0`，不发工具输出。想起来的记忆会作为对话的一部分发给 dsh 用的模型。
- **速度**：上面的 Windows 和 Linux 安装包用 CPU 运行，记忆多了以后，每条消息可能多等 3 到 4 秒。用 NVIDIA 显卡或 Apple 芯片的 Mac 会快很多。
- **服务没开时**：dsh 照常能用，只是没有记忆，并在终端里提示一次。

设置项见上面的 [Settings](#settings)。遇到问题请到 [GitHub](https://github.com/flufy3d/MemKernel/issues) 反馈，中文就行。

## Development

Node 24.22.3 or newer.

```bash
npm install --include=dev
npm run typecheck
npm test
```

The end-to-end check runs real dsh and the real service against a fake LLM, in a temporary folder and without API keys. It also needs pnpm and a Python with MemKernel installed:

```bash
npm install --prefix /tmp/dsh-app @deepseek-ai/dsh@latest
npm run e2e -- --dsh /tmp/dsh-app --python python
```

Set `MEMKERNEL_MODEL_DIR` if the GGUF models are not found, or `MEMKERNEL_RETRIEVAL_BACKEND=cpu_hash` to run without them. `--keep` keeps the folder with all captured LLM requests.
