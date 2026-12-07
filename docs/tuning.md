# Tuning the expert routing

The launch command kept all routed experts on the CPU with `--n-cpu-moe 40` and
left about 5 GiB of VRAM unused. This page records what filled that space, and
why the obvious approach was not the best one.

Decode and prefill figures, the method, and the raw rows are in
[throughput.md](throughput.md) and [throughput.csv](throughput.csv). This page
reuses that one dataset so the two pages cannot disagree.

## First: the 1M KV cache is already in VRAM and already full sized

Before tuning anything it mattered whether the 1M token KV cache is allocated up
front. If it grew on demand, a sweep measured against an empty cache would be
wrong.

The source answers it. `src/llama-kv-cache.cpp` allocates both tensors at the
full `kv_size` when the context is created:

```c
ggml_tensor * k = has_k ? ggml_new_tensor_3d(ctx, type_k, n_embd_k_gqa, kv_size, n_stream) : nullptr;
ggml_tensor * v = has_v ? ggml_new_tensor_3d(ctx, type_v, n_embd_v_gqa, kv_size, n_stream) : nullptr;
```

The allocation size is a constant, so the cache does not grow on demand. The
bookkeeping array beside it is sized the same way, with
`v_cells[s].resize(kv_size)`.

Two measurements confirm it. First, VRAM after load scales with `-c`, at
`--n-cpu-moe 30`:

| `-c` | VRAM after load, before any request |
| --- | --- |
| 65536 | 6.40 GiB |
| 262144 | 7.75 GiB |
| 1048576 | 13.56 GiB |

The cache is sized by `n_ctx`, so it is in VRAM.

Second, filling the cache costs almost nothing. A single prompt of 22501 tokens
was processed against the 1M configuration:

| Moment | VRAM |
| --- | --- |
| After load, cache empty | 13.56 GiB |
| Peak while filling 22501 tokens | 13.61 GiB |
| After the fill | 13.59 GiB |

Filling 22501 of 1048576 cells moved the figure by 0.05 GiB. Writing into
already allocated memory needs no new VRAM. A full 1M fill would take about two
hours of prompt processing at 143 tokens per second and would not change this,
because the allocation is a constant size.

So every measurement on this page already includes the complete 1M KV cache.

## What was actually the bottleneck

The original command set `--cache-ram 0`, which disables the host-side prompt
cache. That looked like the cause of slow turns, so it was measured directly.

It is not the cause. Prefix reuse works with the cache disabled, because a
single slot keeps its own state:

| Scenario | Processed tokens | Time |
| --- | --- | --- |
| Second turn, `--cache-ram 0` | 3384 of 19658 | 55 s |
| Second turn, `--cache-ram 4096` | 69 of 19645 | 1.1 s |
| New session, `--cache-ram 0` | 68 of 16710 | 1.4 s |
| New session, `--cache-ram 4096` | 68 of 16710 | 1.5 s |

The 3384 tokens in the first row are the contents of two files the agent read,
not a repeated prompt. `--cache-ram` governs keeping prompt state for *other*
slots; with `-np 1` there are none.

The real cost was the micro-batch. The command used `-ub 64`, so the prompt pass
went through the model 64 tokens at a time. Raising it to 1024 took prefill from
88 to 549 tokens per second. See [throughput.md](throughput.md).

## Pinning whole layers in VRAM

The first attempt at using the spare VRAM was the obvious one: lower
`--n-cpu-moe` so that some layers keep their experts on the GPU.

| `--n-cpu-moe` | Layers of experts on GPU | Decode tok/s | Peak VRAM |
| --- | --- | --- | --- |
| 40 | 0 | 16.9 | 14.40 GiB |
| 32 | 8 | 20.6 | 14.86 GiB |
| 30 | 10 | 20.1 | 15.52 GiB |

Each layer of routed experts costs about 0.30 GiB of VRAM and buys about
1.5 tokens per second. That is a poor return, because a layer pinned in VRAM
occupies space even when none of its 256 experts is used by the current token.

## The GPU expert cache

`--moe-cache-mib N` sets aside N MiB of VRAM to cache experts that are otherwise
kept in system RAM. Each token routes to 8 of 256 experts per layer, so a cache
of recently used experts hits often, and the space is shared across all 40
layers instead of being welded to particular ones.

This is where the spare VRAM belongs.

| `--moe-cache-mib` | Decode tok/s | Peak VRAM |
| --- | --- | --- |
| 0 | 16.9 | 14.40 GiB |
| 1100 | 21.3 | 15.46 GiB |
| 2200 | 31.2 | 14.53 GiB |
| 3300 | 37.1 | 15.61 GiB |

At `--n-cpu-moe 40`, the expert cache reaches 31.2 tokens per second while
pinning 10 layers on the GPU reaches 20.1. The cache wins with less VRAM.

The peak figures are worth reading with care: they carry about half a gigabyte
of noise from the compositor, which is why 1100 reads higher than 2200. Trust a
real run over a single sweep row, and see below for the measured figure.

## The chosen setting

```sh
--n-cpu-moe 40 --moe-cache-mib 2200 --ub 1024
```

`--n-cpu-moe 40` and `-b 2048` stay as the command had them. Two values changed:

| Flag | Was | Now | Why |
| --- | --- | --- | --- |
| `-ub` | 64 | 1024 | Prefill 88 to 549 tok/s |
| `--moe-cache-mib` | 0 | 2200 | Decode 17 to 31 tok/s |
| `--cache-ram` | 0 | 0 | Left alone, it was never the problem |

The cache sits at 2200 rather than 3300 because the wider micro-batch needs VRAM
for its compute buffers. A real Pi run with this configuration peaked at
about 14.7 GiB, leaving 1.2 GiB free.

## What the tuning gave

| Setting | First turn | Decode | Subagent dispatch |
| --- | --- | --- | --- |
| Original: `-ub 64`, no cache | 334 s | 17 tok/s | 209 s |
| Tuned: `-ub 1024`, cache 2200 | 46 s | 31 tok/s | 29 s |

That is 4.9 times faster on the first turn of a session and 7.2 times faster on
a subagent dispatch, which is what makes the model usable as a working model
rather than a demonstration.

## Reading these numbers

The benchmark sends a fixed, repetitive 481-token prompt and decodes 256 tokens
with greedy sampling. A real request measured 33.3 tokens per second: the one-shot
tic-tac-toe generation, with the command's own sampling settings and 2063 tokens
of output. The gap has two causes. Sampling at temperature 1.0 with top-k 20 costs
more than greedy decoding, and prose routes to a wider spread of experts than
repeated text, so the cache hits less often.

Use the table for comparisons between settings, not as a prediction for a
particular prompt. [throughput.md](throughput.md) covers how speed falls with
context depth.

## Reproducing

```sh
./scripts/measure-throughput.sh          # the shared dataset
N_CPU_MOE=40 MOE_CACHE_MIB=3300 UBATCH=2048 ./scripts/run-llama-server.sh
```

`run-llama-server.sh` reads `N_CPU_MOE`, `MOE_CACHE_MIB`, `UBATCH` and
`MODEL_ALIAS` from the environment, so a setting can be tried without editing
the file.

The script polls `/sys/class/drm/cardN/device/mem_info_vram_used` during the
request and reports the peak, not an idle reading. That distinction found a real
difference: a short prompt once peaked at 15.15 GiB where a 30k-token prompt
peaked at 15.33 GiB on the same configuration.
