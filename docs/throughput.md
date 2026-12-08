# Prefill and decode throughput

Two numbers describe how fast the model runs, and they behave differently:

- **Prefill** is the prompt pass. The server reads the whole prompt before it
  produces the first token. Throughput is `prompt_n / prompt_ms`.
- **Decode** is the generation loop. Throughput is `predicted_n / predicted_ms`.

Both come from the `timings` object that llama-server returns with every
response, so nothing here depends on parsing log text. Time to first token is
`prompt_ms` plus one decode step.

All figures are in [throughput.csv](throughput.csv), produced by
`scripts/measure-throughput.sh` on 2026-12-07.

## Method

The first request after a load is discarded. It pays first-touch costs on the
batch and graph buffers and measures up to 35% lower than the same prompt on a
warm server.

Every measurement sends `cache_prompt: false`, so the prompt is fully
reprocessed and the figures are pure throughput rather than cache hits.

VRAM is polled every 0.3 seconds during the request, so the reported figure is a
peak. Peak readings carry about half a gigabyte of noise from the compositor, so
treat differences below that as noise rather than signal.

## Three different caches, only one of which matters

The flags that sound similar do different things, and confusing them wastes
time. Measured, on this machine:

| Flag | What it caches | Effect here |
| --- | --- | --- |
| `--cache-ram` | Prompt state for idle slots, in system RAM | None measurable with `-np 1` |
| `--moe-cache-mib` | Recently used MoE experts, in VRAM | Decode 17 to 31 tok/s |
| `-ub` | Nothing: it sets the micro-batch for the prompt pass | Prefill 88 to 549 tok/s |

`--cache-ram` is the least useful of the three. Prefix reuse already works
without it, because with a single slot the slot keeps its own state:

| Scenario | Processed tokens | Time |
| --- | --- | --- |
| Second turn of a session, `--cache-ram 0` | 3384 of 19658 | 55 s |
| Second turn of a session, `--cache-ram 4096` | 69 of 19645 | 1.1 s |
| Brand new session, same system prompt, `--cache-ram 0` | 68 of 16710 | 1.4 s |
| Brand new session, same system prompt, `--cache-ram 4096` | 68 of 16710 | 1.5 s |

The second and third rows show reuse working with the cache disabled entirely,
so `--cache-ram` is not what makes a turn cheap. The first row is a turn whose
new content was two whole files, which is why it processed 3384 tokens. Set it
to 0 and nothing is lost.

## Prefill

At the default configuration, `n-cpu-moe 40` with a 3700 MiB expert cache and a
1024 micro-batch:

| Prompt tokens | Prefill tok/s | Seconds |
| --- | --- | --- |
| 961 | 549 | 1.75 |
| 3841 | 756 | 5.08 |
| 15361 | 746 | 20.6 |
| 30721 | 657 | 46.7 |

Throughput peaks near four thousand tokens and then declines. The marginal cost
of one more prompt token shows it:

| Range | Marginal cost | Implied rate |
| --- | --- | --- |
| 961 to 3841 | 1.16 ms/token | 864 tok/s |
| 3841 to 15361 | 1.35 ms/token | 742 tok/s |
| 15361 to 30721 | 1.70 ms/token | 588 tok/s |

Each token costs more than the one before it, so this is not a fixed overhead
plus a constant rate. Ten of the forty layers are full attention, and each
prompt token must attend to everything before it, so the work per token grows
with context. The growth is gentle because the other thirty layers are Gated
DeltaNet, which is linear in context.

The 961-token rung sits below the peak because at that size the per-request
setup and the first micro-batch are a larger share of the total.

## The micro-batch is the lever

`-ub` sets how many prompt tokens go through the model per pass. The original
command used 64, which is very conservative. Measured on a 14k-token chat
prompt:

| `-ub` | Prefill tok/s | Decode tok/s | Peak VRAM |
| --- | --- | --- | --- |
| 64 | 88 | 30 | 14.49 GiB |
| 512 | 365 | 25 | 15.17 GiB |
| 1024 | 549 | 27 | 15.11 GiB |
| 2048 | 720 | 20 | 15.32 GiB |

Prefill improves by a factor of eight while decode barely moves, because decode
sends one token per pass whatever the micro-batch is. Larger values cost VRAM
for wider compute buffers, and past 1024 they cost decode as well.

That is why the default is 1024. A measured Pi first turn of 19645 tokens takes
46 seconds instead of 334, and a dispatched subagent finishes in 29 seconds
instead of 209.

## Decode

Decode at 481 prompt tokens, averaged over two repeats of 256 generated tokens.
The micro-batch is 1024 for every row.

| `--n-cpu-moe` | `--moe-cache-mib` | Decode tok/s | Peak VRAM |
| --- | --- | --- | --- |
| 40 | 0 | 16.9 | 14.40 GiB |
| 40 | 1100 | 21.3 | 15.46 GiB |
| 40 | 2200 | 31.2 | 14.53 GiB |
| 40 | 3300 | 37.1 | 15.61 GiB |
| 32 | 0 | 20.6 | 14.86 GiB |
| 30 | 0 | 20.1 | 15.52 GiB |

Two comparisons matter.

Moving whole layers to the GPU through `--n-cpu-moe` is a poor trade: ten layers
of experts cost about 1.1 GiB of VRAM and return 3.5 tok/s. The expert cache
spends the same space for 14 tok/s, because it is shared across all forty layers
and hit by whichever experts the current token routes to.

The peak figures are noisy enough that the 1100 and 3300 rows read higher than
2200. The measured spread on a real run is what matters: with the shipped
default the server peaked at 14.61 GiB, leaving 1.31 GiB.

## Decode at depth

Generating 256 tokens immediately after a 30721-token prompt measured **26.1
tok/s**, against 31.2 on the 481-token prompt. Depth costs about 16%.

The depth measurement reuses the slot rather than sending the prompt again, so
no second prefill is paid. Its `prompt_n` is 4, which confirms the reuse.

## Why prefill is not far ahead of decode

A GPU-resident model usually prefills ten to fifty times faster than it decodes.
Here 549 to 746 against 31 is roughly 20 times, which is closer to normal than
it was before the micro-batch was raised. With `-ub 64` the ratio was only four
times, because the prompt pass was wasting most of its passes on overhead.

Decode is still bound by `--n-cpu-moe 40`: every routed expert lives in system
RAM, and 11.7 GiB of experts does not fit in a 16 GB card next to a 5.62 GiB KV
cache. Prefill is less sensitive to that because it amortizes the memory traffic
over many tokens per pass, which is exactly why widening the micro-batch helped
so much.

## Reproducing

```sh
./scripts/measure-throughput.sh
```

The script starts and stops the server itself, writes
[throughput.csv](throughput.csv), and prints the table. It takes about six
minutes. To shorten it, set `PREFILL_TOKENS="1024 4096"`.

## The dataset after speculative decoding

The rows above were measured at 1M context with no draft, on 2026-12-07. The
launch command now runs at 262144 context, with a larger expert cache and the MTP
draft, so its prefill and decode figures are different. They are in
[throughput-262k.csv](throughput-262k.csv), which `scripts/measure-spec.sh`
writes, and [tuning.md](tuning.md) explains what changed and why.

For comparison, both at the same prose prompt:

| Configuration | Prefill at 32k | Decode |
| --- | --- | --- |
| 1M context, cache 2200, no draft | 657 tok/s (1M dataset) | 25 tok/s |
| 262144 context, cache 6000, MTP | 602 tok/s | 41.5 tok/s |

Prefill got slightly slower and decode got much faster. The trade was deliberate:
the KV cache that the smaller context frees goes to the expert cache, and the
expert cache is what decode follows.

The 1M rows stay here because the reasoning in the rest of this page depends on
them, and because a machine with more VRAM can still use that configuration.
