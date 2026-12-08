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

The section above chose `--n-cpu-moe 40 --moe-cache-mib 2200 --ub 1024` at 1M
context. Speculative decoding changed that, because a draft has to be verified in
one batch and the batch fetches experts for every position in it. The current
launch command is:

```sh
-c 262144 --n-cpu-moe 40 --moe-cache-mib 6000 --ub 1024 --spec-type draft-mtp --spec-draft-n-max 3
```

The rest of this page covers the 1M measurements that led there. The next
section covers the draft, and the rows are in
[throughput-262k.csv](throughput-262k.csv).

`--n-cpu-moe 40` and `-b 2048` stayed. The values below changed at 1M context,
before the draft existed:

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

## Speculative decoding, and why the cache had to grow first

Two drafts are available and both were measured. The numbers below come from
`scripts/measure-spec.sh` and are in
[throughput-262k.csv](throughput-262k.csv). Every row uses 262144 context, one
slot, greedy sampling, and a discarded warmup request.

The two prompts matter. `repetitive` is the 481-token repeated sentence the rest
of this repository benchmarks with. `prose` is a 609-token prompt assembled from
these docs. A draft accepts far more of its proposals on the first, and reports
about it are usually measured on text like the first, so both are here.

| Draft | Expert cache | Repeated, tok/s | Prose, tok/s | Acceptance on prose |
| --- | --- | --- | --- | --- |
| off | 2200 MiB | 28.8 | 23.0 | n/a |
| off | 6000 MiB | 34.6 | 32.4 | n/a |
| `draft-mtp` | 2200 MiB | 47.0 | 23.0 | 0.52 |
| `draft-mtp` | 6000 MiB | 72.9 | 41.5 | 0.52 |
| `draft-mtp` | 6500 MiB | 75.8 | 43.9 | 0.52 |
| `draft-dflash2` | 5000 MiB | 59.3 | 19.6 | 0.12 |
| `draft-dflash2`, `n_max 3` | 5000 MiB | 55.8 | 31.2 | 0.35 |

Read the table by column. On repeated text the DFlash2 draft is the better of the
two drafts, and at 2200 MiB the MTP draft already nearly doubles the decode rate.
On prose, DFlash2 with its trained block of 7 is slower than doing no drafting at
all, and MTP is the only draft that pays.

### Why verification needs a large cache

The server prints what it accepted, which is what makes this measurable at all:

```
slot print_timing: id 0 | task 0 | draft acceptance = 0.51667 (155 accepted / 300 generated), mean len = 2.55
```

At 0.52 acceptance, MTP returns about 1.6 tokens per verification step. That
step is a single forward pass over the drafted positions plus the anchor, so it
fetches experts for all of them. A plain decode step fetches experts for one
token. Drafting therefore multiplies expert traffic per step by the batch width
and divides it by the accepted length.

Whether that wins depends entirely on how much of the traffic the expert cache
absorbs. At 2200 MiB it does not: MTP on prose is 23.0 tok/s, the same as no
drafting. At 6000 MiB it does, and the same draft reaches 41.5. The cache was not
tuned here to make decoding faster in itself, although it does; it was tuned
because drafting is worthless without it.

DFlash2 fails the same test from the other side. It accepts 0.12 of what it
proposes on prose, so a step carrying 7 draft positions returns 0.8 tokens. No
cache size recovers that. At `n_max 3` acceptance rises to 0.35 and it becomes
worth about as much as no drafting, which is still short of MTP.

The draft also changes the context decision. llama.cpp creates the draft context
at the target's context size, so `-c` sizes two KV caches, not one. That is why
the default context dropped from 1048576 to 262144 in the same change:

| `-c` | Expert cache | Prose decode | Peak VRAM |
| --- | --- | --- | --- |
| 1048576 | 3000 MiB | 31.5 tok/s (MTP) | 15.79 GiB |
| 262144 | 6000 MiB | 41.5 tok/s (MTP) | 14.48 GiB |

At 1M the KV cache is 6.19 GiB with the MTP layer, which leaves room for almost
no expert cache, and the draft has no space at all. Pass `CTX=1048576` to get the
old behaviour back.

### What the change gave

Against the configuration this page opened with, `-c 1048576`,
`--moe-cache-mib 2200`, no drafting, on the prose prompt:

| Setting | Prose decode | Repeated decode |
| --- | --- | --- |
| 1M context, cache 2200, no draft | 23.0 tok/s | 28.8 tok/s |
| 262144 context, cache 6000, MTP | 41.5 tok/s | 72.9 tok/s |

That is 1.8 times on prose and 2.5 times on repeated text, from two flags that
cost 0.49 GB of weights that were already in the file.

### Reproducing this section

```sh
./scripts/measure-spec.sh                 # the full sweep, about 30 minutes
SPEC_CONFIGS="mtp:6000 off:6000" ./scripts/measure-spec.sh
SECTIONS=decode ./scripts/measure-spec.sh # skip the ladder and the 1M rows
```

`SPEC_CONFIGS` entries are `<spec>:<cache MiB>`, and `dflash2/3:5000` sets
`--spec-draft-n-max 3`. `SPEC`, `MOE_CACHE_MIB`, `CTX`, `DRAFT_N_MAX`,
`DRAFT_CACHE_TYPE` and `FILE_DRAFT` can all be overridden per run through the
environment.

Two measurement notes. Peak VRAM carries about half a gigabyte of noise from the
compositor, so 6000 and 6500 MiB read as 14.4 to 15.1 GiB depending on the run;
treat the ordering of near-identical peaks as noise and the ordering of
throughput as signal. And the prose prompt is assembled from the docs at runtime,
so editing these pages changes the prompt and moves the prose columns slightly.
The repeated column does not move.

## Doubling the context to 524288

512k context works with MTP drafting, and it costs almost nothing in decode. What
it costs is VRAM headroom, because the KV cache doubles.

`scripts/kv-budget.py` gives the arithmetic: the KV cache is 2.81 GiB at 524288
tokens versus 1.41 GiB at 262144, and 3.09 GiB with the MTP layer loaded versus
1.55. So 1.54 GiB has to come out of somewhere, and the only flexible item is the
expert cache.

Measured on the same 609-token prose prompt as the table above, with a 32k-token
prompt for the prefill column, and VRAM polled at 0.3 s for the peak:

| Context | Expert cache | Prose decode | Prefill at 32k | Peak VRAM | Headroom |
| --- | --- | --- | --- | --- | --- |
| 262144 | 6000 MiB | 41.5 tok/s | 602 tok/s | 14.5 GiB | 1.4 GiB |
| 524288 | 4500 MiB | 40.6 to 41.6 tok/s | 574 tok/s | 15.32 GiB | 0.6 GiB |
| 524288 | 5000 MiB | 43.4 to 44.7 tok/s | 577 tok/s | 15.73 GiB | 0.19 GiB |
| 524288 | 5500 MiB | 46.0 tok/s | 382 tok/s | 15.78 GiB | too tight |

4500 MiB is the largest cache that leaves headroom worth having. 5000 MiB is
faster and still starts, but 0.19 GiB of headroom does not survive a browser
window opening or a second monitor waking up, and the failure mode is a load that
dies or a compositor that stutters.

To run 512k:

```sh
CTX=524288 MOE_CACHE_MIB=4500 ./scripts/run-llama-server.sh
```

Decode stays where it is because the expert cache and the context trade against
each other at roughly the same exchange rate: 1.5 GiB of cache buys about as much
decode as 1.5 GiB of KV cache costs. The default stays at 262144 with a 6000 MiB
cache, because that leaves 1.4 GiB free and a 1M-token request is not what this
machine is used for.

One caveat on the numbers: the peak VRAM figures move by up to 0.5 GiB between
runs from the compositor, so 4500 and 5000 MiB are closer together than the table
suggests. The context arithmetic is exact; the headroom is not.
