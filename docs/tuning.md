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

## Pinning whole layers in VRAM

The first attempt was the obvious one: lower `--n-cpu-moe` so that some layers
keep their experts on the GPU.

| `--n-cpu-moe` | Layers of experts on GPU | Decode tok/s | Peak VRAM |
| --- | --- | --- | --- |
| 40 | 0 | 16.1 | 10.59 GiB |
| 32 | 8 | 18.4 | 13.04 GiB |
| 30 | 10 | 20.0 | 13.69 GiB |
| 26 | 14 | 23.3 | 14.72 GiB |

Each layer of routed experts costs about 0.30 GiB of VRAM and buys about
1.5 tokens per second. The whole range from 40 to 26 doubles VRAM use for a 45%
gain. That is a poor return, because a layer pinned in VRAM occupies space even
when none of its 256 experts is used by the current token.

The rows for 32 and 30 come from the shared dataset. The row for 26 was measured
in an earlier session with the same method; run-to-run spread on this hardware is
about 2 to 3 tokens per second, so treat the ordering as reliable and the exact
values as approximate.

## The GPU expert cache

`--moe-cache-mib N` sets aside N MiB of VRAM to cache experts that are otherwise
kept in system RAM. Each token routes to 8 of 256 experts per layer, so a cache
of recently used experts hits often, and the space is shared across all 40
layers instead of being welded to particular ones.

This is where the spare VRAM belongs.

| `--moe-cache-mib` | Decode tok/s | Peak VRAM | Headroom |
| --- | --- | --- | --- |
| 0 | 16.1 | 10.59 GiB | 5.33 GiB |
| 2200 | 33.1 | 12.78 GiB | 3.14 GiB |
| 3700 | 37.3 | 14.22 GiB | 1.70 GiB |
| 4400 | 40.5 | 14.88 GiB | 1.04 GiB |
| 4800 | 42.3 | 15.28 GiB | 0.64 GiB |

At `--n-cpu-moe 40`, keeping all experts on the CPU with a 3700 MiB cache reaches
37.3 tokens per second, against 20.0 for pinning 10 layers on the GPU. The cache
wins with 0.53 GiB less VRAM.

## The chosen setting

```sh
--n-cpu-moe 40 --moe-cache-mib 3700
```

Two repeat runs at 3700 MiB gave 37.1 and 37.5 tokens per second, at a peak of
14.22 GiB, which leaves 1.70 GiB of headroom.

The reason not to go higher is memory, not speed. 4400 MiB reaches 40.5 tokens
per second but leaves about a gigabyte, and an earlier session measured that
setting at 0.59 GiB of headroom with a 30k-token prompt. A compositor or a
browser can take that. 4800 MiB is faster again and leaves 0.64 GiB, which is
not a margin worth running a long session on.

`--n-cpu-moe 40` stays as the command had it. The only change is the added cache
flag.

## What the tuning gave

| Setting | Decode | Peak VRAM |
| --- | --- | --- |
| Before: `--n-cpu-moe 40` | 16.1 tok/s | 10.59 GiB |
| After: `--n-cpu-moe 40 --moe-cache-mib 3700` | 37.3 tok/s | 14.22 GiB |

That is 2.3 times the speed for 3.63 GiB of the 5.33 GiB that was idle.

## Reading these numbers

The benchmark sends a fixed, repetitive 481-token prompt and decodes 256 tokens
with greedy sampling. A real request measured 33.3 tokens per second: the one-shot
tic-tac-toe generation, with the command's own sampling settings and 2063 tokens
of output. The gap has two causes. Sampling at temperature 1.0 with top-k 20 costs
more than greedy decoding, and prose routes to a wider spread of experts than
repeated text, so the cache hits less often.

Use the table for comparisons between settings, not as a prediction for a
particular prompt. [throughput.md](throughput.md) also covers how speed falls
with context depth.

## Reproducing

```sh
./scripts/measure-throughput.sh          # the shared dataset
N_CPU_MOE=40 MOE_CACHE_MIB=4800 ./scripts/run-llama-server.sh
```

`run-llama-server.sh` reads `N_CPU_MOE`, `MOE_CACHE_MIB` and `MODEL_ALIAS` from
the environment, so a setting can be tried without editing the file.

The script polls `/sys/class/drm/cardN/device/mem_info_vram_used` during the
request and reports the peak, not an idle reading. That distinction found a real
difference: a short prompt peaked at 15.15 GiB where a 30k-token prompt peaked at
15.33 GiB on the same configuration.
