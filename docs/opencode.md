# Using OpenCode against this server

`scripts/opencode.sh` starts llama-server, waits for it to be healthy, then opens
[OpenCode](https://opencode.ai) against the local endpoint. One command for the
whole loop.

## One command

```sh
./scripts/opencode.sh                        # start the server, open the TUI
./scripts/opencode.sh run "explain logs/build.log"
```

Extra arguments pass straight through to OpenCode, so `run`, `--model` and
`--format json` all work.

## No global install needed

OpenCode is not required on PATH. If the `opencode` command is missing, the
script falls back to `npx --yes @opencode/cli`.

| | |
| --- | --- |
| First npx run | 12.3 s, downloads a 1.1 GB native binary |
| Later runs | 310 to 353 ms |
| Where it lands | `~/.npm/_npx/<hash>/node_modules/@opencode/cli` |
| Inside this repo | nothing |

If you would rather install it once, any of the documented options works:

```sh
curl -fsSL https://opencode.ai/v2/install | bash   # installer script
npm install -g @opencode/cli                       # npm
paru -S opencode-beta                              # AUR
```

The script prefers an `opencode` on PATH and only falls back to npx.

## What the script does

1. Checks the llama-server binary and the three model files exist.
2. Reads the port out of `opencode.jsonc`, so the server and the client
   configuration cannot drift apart. The port has one home.
3. If something already answers `/health` on that port, reuses it instead of
   starting a second server.
4. Otherwise starts `run-llama-server.sh --port <port>` in the background and
   polls `/health` for up to 300 seconds. A server that dies during load is
   reported with the tail of its log.
5. Runs OpenCode from the repository root, so the project config is discovered.
6. Stops the server on exit, but only if this script started it.

| Variable | Effect |
| --- | --- |
| `KEEP_SERVER=1` | Leave llama-server running after OpenCode exits |
| `OPENCODE_AUTO=1` | Pass `--auto`, auto-approving permissions that are not explicitly denied |
| `OPENCODE_STANDALONE=0` | Use the shared OpenCode background service instead of a private one |

`--standalone` is the default because a wrapper that owns the server should not
leave a background service behind pointing at a port that just closed.

## The configuration

`opencode.jsonc` in the repository root is discovered automatically, because
OpenCode searches from the working directory upward and merges a project config.
It declares one provider and one model.

```jsonc
"model": "llamacpp/qwen4",
"providers": {
  "llamacpp": {
    "package": "@opencode/ai/providers/openai-compatible",
    "settings": { "baseURL": "http://127.0.0.1:9931/v1" },
    "models": { "qwen4": { "modelID": "qwen4", ... } }
  }
}
```

Why the settings that are not obvious:

| Field | Reason |
| --- | --- |
| `modelID: qwen4` | Matches `--alias qwen4` in the launch command, which replaces the absolute GGUF path that llama-server would otherwise report. Without the alias the model id would be machine-specific and this file could not be committed. |
| `capabilities.tools: true` | The GGUF chat template implements OpenAI tool calls: a `render_tools` macro emitting `<tools></tools>`, plus `tool_call` and `tool_call_id`. OpenCode would otherwise treat a custom model as tool-less, which would make the agent useless. |
| `capabilities.input` includes `image` | The multimodal projector is loaded, so the endpoint really does accept images. |
| `compatibility.reasoningField` | llama-server streams thinking tokens in `reasoning_content`. |
| `compatibility.maxTokensField` | Pins `max_tokens`, which llama-server accepts, instead of the `max_completion_tokens` default that OpenCode picks for unknown providers. |
| `apiKey` literal | llama-server sets no API key unless started with `--api-key`, but a placeholder avoids clients that reject an empty key. It is not a secret. |
| `limit.context: 262144` | The context the server is started with (`CTX` in `config/models.env`). |

## Checking that it works

```sh
npx --yes @opencode/cli --standalone models | grep llamacpp
# llamacpp/qwen4
```

If that prints nothing, OpenCode did not pick up the project config. Run it from
the repository root, and confirm the port in `opencode.jsonc` matches the port
the server printed at startup.

A non-interactive round trip:

```sh
./scripts/opencode.sh run --format json "Reply with exactly: OK"
```

## Caveats

Agent loops are slow on this setup. Decode runs at about 37 tokens per second
with a warm cache, and an agent turn involves several model calls plus tool
round trips. Expect minutes, not seconds, for anything that edits files.

OpenCode's system prompt is about 8.1k tokens, so a turn pays that much prefill
before any output. That cost is paid once per session, because the slot reuses
the prefix on later turns. See [throughput.md](throughput.md).

Context is 1M tokens and `limit.output` is 32768. Compaction settings may need
attention before long sessions, since OpenCode budgets against
`limit.context`.

Permissions are not auto-approved. Add `OPENCODE_AUTO=1` only when you are
comfortable with the agent acting without asking.
