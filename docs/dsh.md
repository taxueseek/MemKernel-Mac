# MemKernel in DeepSeek Harness

This gives [DeepSeek Harness](https://github.com/deepseek-ai/deepseek-harness) (`dsh`) a long-term memory per project. What you say in one session is recalled in later ones, without you or the model having to ask for it.

There are two parts: `memkernel serve`, a small service on your computer that owns the memory files, and a dsh plugin in [`integrations/dsh`](../integrations/dsh).

Tested with dsh 0.3.0-rc.4, 0.3.0-rc.5 and 0.4.0-alpha.1 on Windows 11. dsh is a developer preview, so the plugin only accepts dsh 0.3.x and 0.4.x.

## 1. Start the service

Install MemKernel v1.2.1 or newer and its two GGUF models as described in the [README](../README.md), then:

```bash
export DEEPSEEK_API_KEY=...
memkernel serve --provider deepseek
```

The model named here turns conversations into short facts. Other providers:

| Provider | Setup |
|---|---|
| `opencode_go` | set `OPENCODE_API_KEY` |
| `llama_cpp` | a llama.cpp server on `127.0.0.1:8080`; nothing leaves your computer |
| `vllm` | a vLLM server on `127.0.0.1:8000`; nothing leaves your computer |
| anything OpenAI-compatible | omit `--provider`; set `OPENAI_API_KEY`, `MEMKERNEL_BASE_URL` and `MEMKERNEL_MODEL` |

Keep it running while you use dsh. Ctrl+C writes what is still queued and stops it.

## 2. Install the plugin

```bash
dsh plugin --profile web add dsh-memkernel
```

Use `--profile headless` for `dsh headless`. Each profile needs its own install. Restart dsh afterwards. For a day after a release, dsh may still install the version before it; to get the newest, name it, as in `dsh-memkernel@0.1.2`.

## 3. Check it

1. In a project, tell dsh: "The staging port of this project is 7443."
2. Wait about ten seconds, then open a **new** session in the same project.
3. Ask: "Which staging port does this project use?"

If it does not know, see [Problems](#problems).

## What leaves your computer

- **Sent to the extraction model** (the provider from step 1): your messages, the agent's replies, and up to 4000 characters of tool output per turn, which can include file contents. Use a local provider to avoid this, or set `maxToolChars: 0` to leave tool output out.
- **Sent to the model dsh uses**: recalled memories, as part of your conversation.
- **Never sent anywhere**: the memory files and the recall itself, which uses the local models.

## What is remembered, and how far it is trusted

| Text | Stored as |
|---|---|
| What you typed | U, said by the user |
| The agent's reply | A, said by an assistant |
| Tool output, including subagent results | T, from a tool |
| Prompts for subagents, scheduled prompts, plugin messages | not stored |

Only U facts about you reach the system prompt. Everything recalled is marked as reference data, with its source.

Prompts sent through dsh's SDK or ACP are not stored or used for recall, because dsh cannot tell whether a person typed them. If one does, set `trustClientPrompts: true`.

Each git repository has its own memory, and linked worktrees share it. Outside git, each folder has its own.

## Settings

Add an entry to `$DSH_HOME/profiles/<profile>/cordis.patch.yml`, for example:

```yaml
- id: memkernel
  config:
    maxToolChars: 0
    timeoutMs: 15000
```

The [plugin README](../integrations/dsh/README.md#settings) lists all of them. For the service, see `memkernel serve --help`.

## Files

| System | Folder |
|---|---|
| Windows | `%LOCALAPPDATA%\memkernel\serve` |
| macOS | `~/Library/Application Support/memkernel/serve` |
| Linux | `~/.local/share/memkernel/serve` |

It holds one `.npz` file per project (128 KB of memory each) and the access token, readable only by you. To forget a project, stop the service and delete its file. To move the folder, set `MEMKERNEL_DATA_DIR` for both the service and dsh.

## Problems

If the service is down or slow, dsh works as usual without memory and prints one warning starting with `[memkernel]` in the terminal it runs in.

| Warning | What to do |
|---|---|
| `cannot reach MemKernel`, `no MemKernel token` | Start `memkernel serve`. |
| `did not answer within 8000 ms` | Raise `timeoutMs`. On a CPU, use the Q8_0 models; an NVIDIA GPU or an Apple silicon Mac is much faster. |
| `token mismatch` | `dataDir` or `port` in the settings belongs to another service. |
| `cannot store new memories` | The extraction model fails, often because of a missing API key. |

The exact error of a failed write is in the service's status:

```bash
curl -H "Authorization: Bearer $(cat ~/.local/share/memkernel/serve/token)" http://127.0.0.1:8849/v1/health
```

Failed writes are retried for over an hour. Turns that end while the service is not running are not remembered.
