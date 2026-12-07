# Prefill and decode throughput

Two numbers describe how fast the model runs, and they behave differently:

- **Prefill** is the prompt pass. The server reads the whole prompt before it
  produces the first token. Throughput is `prompt_n / prompt_ms`.
- **Decode** is the generation loop. Throughput is `predicted_n / predicted_ms`.

Both come from the `timings` object that llama-server returns with every
response, so nothing here depends on parsing log text. Time to first token is
`prompt_ms` plus one decode step, which is `prompt_per_token_ms`.

All figures are in [throughput.csv](throughput.csv), produced by
`scripts/measure-throughput.sh` on this machine on 2026-12-07.

## Method

Three choices keep the numbers comparable.

The first request after a load is discarded. It pays first-touch costs on the
batch and graph buffers, and it measured up to 35% lower than the same prompt on
a warm server.

Every measurement sends `cache_prompt: false`, so the prompt is fully
reprocessed. Without that, a prompt whose prefix is already in the slot reports
an artificially fast prefill.

VRAM is polled every 0.3 seconds during the request, so the reported figure is a
peak rather than an idle reading. A configuration that fits at idle can still
fail during prompt processing.

## Prefill

Measured at the default configuration, `n-cpu-moe 40` with a 3700 MiB expert
cache:

| Prompt tokens | Prefill tok/s | Seconds | Peak VRAM |
| --- | --- | --- | --- |
| 961 | 133.5 | 7.20 | 14.22 GiB |
| 3841 | 155.4 | 24.72 | 14.22 GiB |
| 15361 | 146.7 | 104.71 | 14.22 GiB |
| 30721 | 142.7 | 215.28 | 14.22 GiB |

Throughput is not a single number. It peaks near four thousand tokens and then
declines slowly. The marginal cost of one more prompt token shows it:

| Range | Marginal cost | Implied rate |
| --- | --- | --- |
| 961 to 3841 | 6.08 ms/token | 164 tok/s |
| 3841 to 15361 | 6.94 ms/token | 144 tok/s |
| 15361 to 30721 | 7.20 ms/token | 139 tok/s |

Each token costs more than the one before it, so this is not a fixed overhead
plus a constant rate. Ten of the forty layers are full attention, and each
prompt token must attend to everything before it, so the work per token grows
with context. The growth is gentle because the other thirty layers are Gated
DeltaNet, which is linear in context.

The 961-token rung sits below the peak for a different reason: at that size the
per-request setup, the first micro-batch and the sampler start are a larger share
of the total.

Note that peak VRAM did not move across the ladder. The KV cache is allocated at
full size when the context is created, so a long prompt writes into memory that
is already reserved rather than asking for more. See
[tuning.md](tuning.md) for the measurements behind that.

## Decode

Decode at 481 prompt tokens, averaged over two repeats of 256 generated tokens:

| `--n-cpu-moe` | `--moe-cache-mib` | Decode tok/s | Peak VRAM | Headroom |
| --- | --- | --- | --- | --- |
| 40 | 0 | 16.1 | 10.59 GiB | 5.33 GiB |
| 40 | 2200 | 33.1 | 12.78 GiB | 3.14 GiB |
| 40 | 3700 | 37.3 | 14.22 GiB | 1.70 GiB |
| 40 | 4400 | 40.5 | 14.88 GiB | 1.04 GiB |
| 40 | 4800 | 42.3 | 15.28 GiB | 0.64 GiB |
| 32 | 0 | 18.4 | 13.04 GiB | 2.88 GiB |
| 30 | 0 | 20.0 | 13.69 GiB | 2.23 GiB |

Two comparisons matter.

Moving whole layers to the GPU through `--n-cpu-moe` is a poor trade: ten layers
of experts cost 3.10 GiB of VRAM and return 3.9 tok/s. The expert cache spends
3.63 GiB for 21.2 tok/s, because it is shared across all forty layers and hit by
whichever experts the current token actually routes to.

Speed keeps rising with the cache to 4800 MiB and beyond, but the headroom runs
out first. The default is 3700 MiB, which keeps 1.70 GiB free. At 4400 MiB
decode reaches 40.5 tok/s with 1.04 GiB left, and the earlier measurement
session in [tuning.md](tuning.md) saw only 0.59 GiB at that setting with a
30k-token prompt. Run-to-run spread on this hardware is about 2 to 3 tok/s, so
the last few hundred MiB buy less than they appear to.

## Decode at depth

Generating 256 tokens immediately after a 30721-token prompt measured **31.8
tok/s**, against 37.3 tok/s on the 481-token prompt. Depth costs about 15%.

That figure is the reason the depth measurement reuses the slot instead of
sending the prompt again. The `prompt_n` for the row is 4, which confirms the
context was reused and no second prefill was paid.

## Why prefill is only four times decode

A GPU-resident model usually prefills ten to fifty times faster than it decodes,
because a prompt pass does many tokens at once while decode is bound by
producing one token at a time. Here the ratio is only about 143 to 37, or 3.9.

The cause is `--n-cpu-moe 40`. Every routed expert lives in system RAM, so both
phases wait on the same CPU memory bandwidth. Moving all the experts to the GPU
would restore the usual ratio, but 11.7 GiB of experts does not fit in a 16 GB
card next to a 5.62 GiB KV cache.

## Prompt caching is off

`--cache-ram 0` disables the host prompt cache, which is visible in every row as
`cache_n: 0`. A client that resends a long system prompt on each turn pays the
full prefill again every time. That is the intended trade for the memory budget,
but it is the first thing to revisit if interactive latency matters more than RAM
headroom. Raising it costs system RAM, and the machine has about 25 GiB
available with the server running at 14 to 15 GiB resident.

## Reproducing

```sh
./scripts/measure-throughput.sh
```

The script starts and stops the server itself, writes
[throughput.csv](throughput.csv), and prints the table. It takes about twelve
minutes, almost all of it in the 15361 and 30721 token rungs. To shorten it, set
`PREFILL_TOKENS="1024 4096"`.
