# Using the model from Pi

The server can be registered as a Pi model, so `qwen4` appears in `/model` and
can be handed to a subagent.

## What was configured

`~/.pi/agent/models.json`, which is Pi's user-level location for OpenAI
compatible endpoints. `scripts/serve-pi.sh` now writes this file, so the numbers
below are the ones it produces rather than something to edit by hand. See
[Switching context with the script](#switching-context-with-the-script).

```json
{
  "$schema": "https://pi.dev/schemas/models.schema.json",
  "providers": {
    "llamacpp": {
      "name": "llama.cpp (local Qwen4)",
      "baseUrl": "http://127.0.0.1:9931/v1",
      "api": "openai-completions",
      "apiKey": "sk-local-no-auth",
      "compat": {
        "maxTokensField": "max_tokens",
        "thinkingFormat": "openai",
        "supportsReasoningEffort": true,
        "supportsUsageInStreaming": true
      },
      "models": [
        {
          "id": "qwen4",
          "name": "Qwen4 35B A3B (IQ3_XXS)",
          "input": ["text", "image"],
          "reasoning": true,
          "contextWindow": 262144,
          "maxTokens": 32768,
          "cost": { "input": 0, "output": 0, "cacheRead": 0, "cacheWrite": 0 },
          "samplingParams": { "temperature": 1.0, "top_p": 0.95, "top_k": 20 },
          "thinkingLevelMap": {
            "off": "off", "minimal": "low", "low": "low",
            "medium": "high", "high": "high", "xhigh": "xhigh", "max": "xhigh"
          }
        }
      ]
    }
  }
}
```

The model is referenced as **`llamacpp/qwen4`**. That matches the provider name
in `opencode.jsonc`, so both clients use one identifier.

The provider id is `llamacpp`, without the dot. Pi's built-in provider is
`llama.cpp`, which expects router mode, so the two do not collide and the
built-in one stays available.

## Why each field

Pi has a built-in provider for llama.cpp, but it requires the router server:
`llama-server` started with no `-m`. This project runs single-model mode with a
tuned command, so it is registered as a generic OpenAI compatible provider
instead. That keeps `scripts/run-llama-server.sh` and all the tuning intact.

| Field | Reason |
| --- | --- |
| `apiKey` literal | Pi hides a custom model from `/model` until credentials resolve. llama-server needs no key, so a placeholder satisfies the check. |
| `maxTokensField: max_tokens` | llama-server accepts `max_tokens`. Pi would otherwise guess `max_completion_tokens` for an unknown URL. |
| `thinkingFormat: openai` | Emits `reasoning_effort`. llama-server copies it into the chat template, which supports `xhigh`, `high`, `low` and `off`. |
| `supportsUsageInStreaming` | llama-server implements `stream_options.include_usage`, so streamed token counts are real. |
| `supportsReasoningEffort` | Verified: a request with `reasoning_effort: high` returned 200 with `reasoning_content` populated. |
| `input` includes `image` | The multimodal projector is loaded, so the endpoint accepts images. |
| `contextWindow` | Written by `scripts/serve-pi.sh` from the context the running server reports on `/props`, not from the value that was requested. See the latency note below for why a smaller value may suit interactive use. |
| `maxTokens: 32768` | Room for long reasoning without approaching the server limit. |
| `thinkingLevelMap` | Maps Pi's seven levels onto the four the model accepts. `minimal` becomes `low` and `max` becomes `xhigh` rather than being dropped. |

`supportsDeveloperRole` and `requiresReasoningContentOnAssistantMessages` were
left unset. The server handles both, but enabling unverified compatibility flags
is what Pi's documentation warns against.

## Verification

The server was running from `scripts/run-llama-server.sh` on port 9931.

| Check | Result |
| --- | --- |
| `pi --list-models` | `llamacpp  qwen4  524.3K  32.8K  yes  yes` |
| `pi --model llamacpp/qwen4 -p "Reply with exactly: OK"` | `OK` |
| `pi --model llamacpp/qwen4 -p "read README.md, report its first heading"` | `qwen4`, so tool calling works |
| `pi --model llamacpp/qwen4 --thinking high -p "17 * 23"` | `391` |
| Direct request with `reasoning_effort: high` | HTTP 200, answer `42`, 56 characters of reasoning |

Tool calling is the part that matters for subagent work, and it round trips.

### What a turn actually costs

The server logs give the real figures for those runs, and they are worse than
the raw numbers in [throughput.md](throughput.md):

The figures below were measured after the micro-batch was raised from 64 to
1024, which is the change that made this usable. See
[throughput.md](throughput.md) for the comparison.

| Request | Prompt tokens | Prefill | Rate |
| --- | --- | --- | --- |
| First turn of a session | 19645 | 46.3 s | 424 tok/s |
| Tool follow-up turn | 226 | 1.6 s | 141 tok/s |
| Whole command, wall clock | 19645 plus generation | 50 s | |

Two conclusions follow.

Pi's own system prompt plus the tool schemas is about **19.6k tokens** when
tools are enabled, and 16.7k without. That is the floor for every new session,
not a large conversation.

The floor is paid once per session, not once per turn. A follow-up turn that
adds 226 tokens costs 1.6 seconds, because the slot reuses the prefix. Before
the micro-batch change the same first turn took 224 seconds, and a subagent
dispatch took 209; both now take 46 and 29.

Decode through Pi runs at roughly 22 to 31 tokens per second depending on
sampling, against 31 for the greedy benchmark. The chat endpoint is also slower
at prefill than a raw `/completion` probe: 89 against 132 tok/s at 2.5k tokens
on the same server.

### A running session needs a reload

`models.json` is read when Pi starts. A session that was already open when the
file was created will not see the model: `Agent({ model: "llamacpp/qwen4" })`
fails with `Model not found` and lists only the models that existed at startup.

The registry is rebuilt on `/reload`, and a new `pi` process reads the file
directly. Both work. This is not a configuration fault.

## Switching context with the script

`scripts/serve-pi.sh` sets the context and the drafting mode, starts the server,
and then declares the same context in `models.json`:

```sh
scripts/serve-pi.sh --ctx 524288 --mtp on     # 512k with MTP drafting
scripts/serve-pi.sh --ctx 262144 --mtp off    # 256k without
scripts/serve-pi.sh --list                    # the validated pairs
scripts/serve-pi.sh --stop
```

The order matters and is the point. The script starts the server, reads
`/props`, and writes the `n_ctx` the server actually reports. If the server
reports something else than requested, or reports an alias other than `qwen4`, it
stops without touching the file. A declaration that the server contradicts is the
one thing this script exists to prevent.

| Flag | Effect |
| --- | --- |
| `--ctx N` | Context in tokens. Suffixes work: `512k` is 524288 |
| `--mtp on\|off` | Sets `SPEC=mtp` or `SPEC=off` |
| `--cache MiB` | Expert cache. Default is derived from `--ctx` |
| `--port N` | Also rewrites `baseUrl`, so the two cannot drift |
| `--models FILE` | A different model file, for testing |
| `--no-pi` | Start the server only |
| `--update-opencode` | Also set `limit.context` in `opencode.jsonc`, which leaves a diff in the repo |
| `--force` | Allow a cache size above the measured budget |
| `--dry-run` | Print the resolved configuration, change nothing |

### Where the cache number comes from

Context and expert cache trade against each other, and the script carries the
measured pairs rather than guessing:

| Context | Suffix | Expert cache | Peak VRAM |
| --- | --- | --- | --- |
| 131072 | 128k | 6500 MiB | not measured |
| 262144 | 256k | 6000 MiB | 14.5 GiB |
| 524288 | 512k | 4500 MiB | 15.32 GiB |
| 1048576 | 1M | 3000 MiB | 15.79 GiB |

Other contexts interpolate between these and clamp at the ends. A `--cache` above
the derived value prints the estimated peak and headroom, and refuses unless you
pass `--force`, because 512k at 5000 MiB measured 0.19 GiB of headroom and 5500
MiB measured none worth having. [tuning.md](tuning.md) has the measurements.

`--ctx` takes tokens, or a suffix where `k` is 1024. That makes 262144 equal to
`256k`, and `262k` equal to 268288, which is a different and valid
configuration. The exact number is the one to trust, and `--list` prints both.

### A reload is still needed

`models.json` is read when Pi starts, so an open session keeps the old context
until `/reload`. The script prints that reminder rather than assuming it.

## Using it as a subagent

With the session reloaded:

```text
Agent({ subagent_type: "general-purpose", model: "llamacpp/qwen4", prompt: "..." })
```

Or pick it interactively with `/model`. The launch command must be running
first; nothing here starts the server for you.

Expect the first turn of a session to take around 50 seconds, because Pi's
system prompt and tool schemas come to about 19.6k tokens. Later turns are
cheap: they reuse the prefix and process only what changed.

## Why 262144, and when to declare less

The server is started with `-c 262144`, so that is the honest number to declare.
Pi budgets its compaction against `contextWindow`, so declaring more than the
server can hold produces requests the server rejects, and declaring much less
makes Pi compact earlier than it has to.

The trade is prefill time. Measured prefill on this machine falls with depth:
626 tokens per second at 1k, 795 at 4k, 745 at 16k and 649 at 32k. A prompt that
really used the whole 262144 tokens would spend about ten minutes in prefill
before the first output token.

So the number to change first for interactive use is not the server, it is this
field. 65536 keeps a long agent session inside one context while capping the
worst-case turn at roughly two minutes. See [throughput.md](throughput.md) for
the depth measurements.

## Removing it

Delete `~/.pi/agent/models.json`, or remove the `llamacpp` provider block, then
run `/reload`. Nothing else changed: the launch command, the expert routing, and
`opencode.jsonc` are untouched.

The file is machine-local user configuration, so it cannot live in this
repository. This page exists so it can be reproduced.
