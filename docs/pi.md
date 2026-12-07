# Using the model from Pi

The server can be registered as a Pi model, so `qwen4` appears in `/model` and
can be handed to a subagent.

## What was configured

`~/.pi/agent/models.json`, which is Pi's user-level location for OpenAI
compatible endpoints. The file did not exist before, so nothing was overwritten.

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
          "contextWindow": 524288,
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
| `contextWindow: 524288` | A deliberate understatement of the 1M the server was started with. See the latency note below. |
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

| Request | Prompt tokens | Prefill | Rate | Decode |
| --- | --- | --- | --- | --- |
| First turn | 16670 | 268.0 s | 62.2 tok/s | 22.6 tok/s |
| Tool follow-up turn | 19644 | 284.5 s | 69.1 tok/s | 23.3 tok/s |
| Second run, first turn | 16681 | 244.4 s | 68.3 tok/s | 22.0 tok/s |
| Short follow-up | 69 | 1.1 s | 62.8 tok/s | 23.2 tok/s |

Three conclusions follow.

Pi's own system prompt plus the tool schemas is about **16.7k tokens**. That is
the floor for every new session, not a large conversation.

Prefill through Pi runs at **62 to 69 tokens per second**, not the 143 that the
raw `/completion` benchmark reached on a similar prompt length. Pi sends a chat
completion with a chat template, tool schemas and non-greedy sampling, and
llama.cpp spends extra time on the template and the tool grammar. Budget for
roughly half the benchmarked prefill rate.

Decode through Pi is **22 to 25 tokens per second**, against 37 for greedy
decoding, for the same reason: sampling at temperature 1.0 with top-k 20 costs
more than picking the top token.

So one agent turn is around four minutes of prompt processing before any output
appears, plus generation.

### A running session needs a reload

`models.json` is read when Pi starts. A session that was already open when the
file was created will not see the model: `Agent({ model: "llamacpp/qwen4" })`
fails with `Model not found` and lists only the models that existed at startup.

The registry is rebuilt on `/reload`, and a new `pi` process reads the file
directly. Both work. This is not a configuration fault.

## Using it as a subagent

With the session reloaded:

```text
Agent({ subagent_type: "general-purpose", model: "llamacpp/qwen4", prompt: "..." })
```

Or pick it interactively with `/model`. The launch command must be running
first; nothing here starts the server for you.

Expect it to be slow. One turn is about four minutes of prompt processing plus
generation, because Pi's system prompt and tool schemas come to roughly 16.7k
tokens, prefill runs near 65 tokens per second through the chat endpoint, and
`--cache-ram 0` means that prompt is reprocessed every turn.

## Why 512k and not 1M

The server was started with `-c 1048576`, and the model does support it. But Pi
budgets its compaction against `contextWindow`, so declaring the full million
means Pi will rarely compact, and a conversation that grows large pays a prefill
cost that grows with it. At the measured 65 tokens per second through Pi, a
512k prompt would take about two hours to process before the first output token.

524288 is the compromise: enough headroom for real work, while Pi still
compacts before the arithmetic becomes hopeless. The more practical lever is
context size for turn latency. Lower `contextWindow` to 32768 or 65536 for
interactive use, and raise `--cache-ram` on the server so repeated prefixes are
not reprocessed. See [throughput.md](throughput.md) for what the cache costs.

## Removing it

Delete `~/.pi/agent/models.json`, or remove the `llamacpp` provider block, then
run `/reload`. Nothing else changed: the launch command, the expert routing, and
`opencode.jsonc` are untouched.

The file is machine-local user configuration, so it cannot live in this
repository. This page exists so it can be reproduced.
