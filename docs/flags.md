# Flag reference

This page explains every flag in the launch command. Each entry gives the
meaning from the llama.cpp source, then the effect on this machine.

The line numbers refer to `common/arg.cpp` in tag `v1.1.1`. The tag was
published on 2026-12-04, which is the revision pinned in
`config/models.env`.

## Model loading

### `-m <file>` (line 3043)

Path to the model file.

llama.cpp splits one model into numbered shards. When the name ends in
`-00001-of-00002.gguf`, llama.cpp looks for a file named
`-00002-of-00002.gguf` in the same directory. The n-gram table is that second
shard. The GGUF metadata confirms it: `split.count` is 2 and shard 1 declares
911 of 912 tensors.

The repository does not store the table under that name, so the command passes
it with `--ple` instead of renaming it. See the next entry.

### `--ple <file>` (line 3052)

Alias for `--shard`. The help text reads "extra GGUF shards for the model,
comma separated; may be given more than once". The paths may live on different
drives.

The flag name suggests per-layer embeddings, and the model does use per-layer
embeddings: the metadata has `qwen4exp.ple.layers = [1]`,
`ple.ngram_size = 3`, `ple.heads_per_ngram = 8` and
`ple.head_vocab_sizes` summing to 160,003,584. But in this revision the flag
itself is a shard loader.

The file passed here is `ngram/Qwen4-35B-A3B-ngram-BF16.gguf`, the 38.15 GiB
n-gram table. Passing it with `--ple` is equivalent to renaming it to
`Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00002-of-00002.gguf` and letting the automatic
lookup find it. The model card documents both routes.

### `--mmproj <file>` and `--no-mmproj-offload` (lines 2565, 2589)

`--mmproj` loads the multimodal projector, which is the part that turns images
into tokens. `--no-mmproj-offload` keeps that projector on the CPU.

The projector stays on the CPU so that the 15.92 GiB of VRAM goes to the model
instead. Expect slower image encoding as a result.

### `--load-mode mmap` (line 2678)

Maps the model file into memory instead of reading it into anonymous memory.
The kernel then pages model data in and out as needed.

The alternatives in this revision are `auto`, `none`, `mlock`, `mmap+mlock`
and `dio`. `mmap+mlock` would pin the model in RAM, which does not fit in
30 GiB, so plain `mmap` is the correct choice here.

### `--lazy-mode on` (line 2697)

Reads the rows of large tensors from disk when they are needed instead of
keeping them resident. The help text names per-layer embeddings as the example.
The mode requires `--load-mode mmap`.

The alternatives are `auto`, which turns on for tensors larger than 4 GiB, and
`off`. You chose `on`, which applies the behavior to every such tensor.

This flag is what makes the ngram shard affordable. Without it the shard would
have to be resident.

### `-ot "per_layer_token_embd=CPU"` (line 2741)

Overrides the memory buffer for any tensor whose name matches the pattern. Here
the `per_layer_token_embd` tensor goes to CPU memory.

The match is a substring pattern on the tensor name, so it applies to that
tensor in every layer that has one.

This override does take effect, and the target is in shard 2. Measured on both
downloaded shards:

| Shard | Tensors | Matching name |
| --- | --- | --- |
| 1 | 911 | none |
| 2 | 1 | `per_layer_token_embd.weight`, dims 128 by 160003584, BF16 |

Shard 1 has no tensor with that name. Its per-layer embedding tensors are
`blk.1.ple_conv1d`, `blk.1.ple_key`, `blk.1.ple_value`, `blk.1.ple_norm_conv`,
`blk.1.ple_norm_key` and `blk.1.ple_norm_query`, which the pattern does not
match.

So the override moves the 38.15 GiB n-gram table out of VRAM and pins it in
system memory. The model card states that llama.cpp already assigns both lookup
tables to the CPU as input layers whatever `-ngl` is set to, so the flag makes
that assignment explicit rather than enabling it.

### `--cache-ram 0` (line 1707)

Sets the maximum size of the host-side prompt cache in MiB. `0` disables the
cache, `-1` means no limit.

With the cache disabled the server keeps no computed prompt state between
requests, so every request reprocesses its prompt from the start. This trades
latency for lower and more predictable memory use, which matches the rest of
the configuration. The server logs `prompt cache is disabled - use
--cache-ram N to enable it` when it applies this setting.

### `-ngl 99` (line 2797)

Number of layers to keep in VRAM. The value accepts an exact number, `auto`, or
`all`. 99 is larger than the layer count, so every layer is offloaded.

On a CUDA machine this flag alone decides the split. Here the next flag
overrides it for the expert tensors.

### `--n-cpu-moe 40` (line 2754)

Keeps the MoE expert weights of the first 40 layers on the CPU. The source
calls `llm_add_n_cpu_ffn_overrides`, which adds buffer overrides for the expert
tensors. The model has 40 layers with experts, so this keeps every routed expert
in system RAM.

This is the main memory lever. The routed experts are 11.70 GiB of the 14.46 GiB
of tensor data, so 40 layers on the CPU is what allows `-ngl 99` to succeed on a
16 GB card.

Lowering the number moves a whole layer of experts into VRAM at about 0.30 GiB
per layer. That is a poor trade, because a pinned layer occupies VRAM even when
none of its 256 experts is used. The expert cache below is a better use of the
same space. Measurements for both are in [tuning.md](tuning.md).

### `--moe-cache-mib 2200` (line 2764)

Reserves 2200 MiB of VRAM to cache MoE experts that are otherwise kept in system
RAM. The help text reads "GPU cache size in MiB for the MoE experts kept in the
CPU".

Each token routes to 8 of 256 experts per layer, so a cache of recently used
experts hits often and the space is shared across all 40 layers. This flag is
the one addition to the original command, and it is where the spare VRAM went:
decode went from 16.9 to 31.2 tokens per second. A real Pi run with this
configuration peaked at 14.61 GiB, leaving 1.31 GiB free.

2200 rather than more, because the wider micro-batch needs VRAM for compute
buffers. 3300 MiB measured 37.1 tokens per second but pushed the peak to
15.61 GiB, under a third of a gigabyte of headroom. Set the flag to 0 to disable
the cache; `scripts/run-llama-server.sh` then omits it. The full table is in
[tuning.md](tuning.md).

## Context and batching

### `-c 262144` (line 1630)

Context size in tokens. The command used `1048576` before speculative decoding
was added, and `-c` is now the flag that decides how much VRAM is left for the
expert cache and the draft.

The KV cache is allocated at the full `-c` when the context is created, so this
value is a VRAM decision, not a limit on how much text the model can hold. At
`q4_0` the cache is 5.62 GiB for 1048576 tokens and 1.41 GiB for 262144, both
reported by `scripts/kv-budget.py`.

A draft context is created at the same size, so `-c` also decides the draft's
KV cache. Two measurements, with the MTP draft:

| `-c` | Expert cache | Decode | Peak VRAM |
| --- | --- | --- | --- |
| 1048576 | 3000 MiB | 33 tok/s | 15.53 GiB |
| 262144 | 6500 MiB | 51 tok/s | 15.06 GiB |

Pass `CTX=1048576` to get the old context back, or `--max-model-len` style
overrides with `scripts/run-llama-server.sh -c 131072`.

The source comment notes that an explicit value also disables automatic context
reduction, so the server will not quietly shrink the context to fit memory. It
will fail instead. Run `scripts/preflight.sh` to see the arithmetic before you
start.

### `-fa on` (line 1746)

Flash attention, with `on`, `off` and `auto` accepted.

This flag is required by the two cache flags below, not optional. The source
rejects a quantized V cache when flash attention is not enabled:

```
if (ggml_is_quantized(params.type_v) && params.flash_attn_type != LLAMA_FLASH_ATTN_TYPE_ENABLED)
```

That check is in `src/llama-context.cpp`. A `q4_0` V cache with `-fa off` stops
at startup.

### `-np 1` (line 2531)

Number of server slots, which is the number of requests served in parallel.
One slot means one request at a time.

This matters for memory. The KV cache is allocated for the context size, and
more slots mean more concurrent sequences. One slot keeps the footprint at the
minimum.

### `-b 2048` and `-ub 1024` (lines 1660, 1667)

`-b` is the logical maximum batch size. `-ub` is the physical maximum batch
size, which is the micro-batch.

The command originally used `-ub 64`, which runs prompt processing in 32 passes
per 2048-token chunk. That was the real cause of slow turns, not the prompt
cache. Measured on a 14k-token chat prompt:

| `-ub` | Prefill tok/s | Decode tok/s |
| --- | --- | --- |
| 64 | 88 | 30 |
| 512 | 365 | 25 |
| 1024 | 549 | 27 |
| 2048 | 720 | 20 |

Prefill improves by a factor of eight because decode sends one token per pass
whatever the micro-batch is. Past 1024 the extra VRAM for compute buffers starts
to cost decode, so the default is now 1024 and `-b 2048` is unchanged.

### `--cache-type-k q4_0` and `--cache-type-v q4_0` (lines 2433, 2446)

Quantizes the K and V caches to `q4_0`, which stores each block of 32 values in
18 bytes.

Quantizing the cache is what makes a 1M context possible at all. Compare with
`f16`, which needs 2 bytes per element, or 3.5 times more memory.

The source enforces two limits on the V type. The block size of the type must
divide the V head dimension of every layer, and the type must be used with
flash attention. `q4_0` has a block of 32, so a head dimension that is not a
multiple of 32 will fail at load with `V cache type q4_0 with block size 32
does not divide n_embd_head_v`.

K and V may use different types, except on MLA models, where the source rejects
the combination. This command uses `q4_0` for both.

## Sampling

The sampling flags set fixed values instead of llama.cpp defaults.

| Flag | Value | Line | Meaning |
| --- | --- | --- | --- |
| `--temp` | 1.0 | 2007 | Temperature |
| `--top-p` | 0.95 | 2024 | Nucleus sampling cutoff |
| `--top-k` | 20 | 2016 | Top-k candidate limit |
| `--min-p` | 0.0 | 2032 | Min-p threshold, 0 disables it |
| `--presence-penalty` | 0.0 | 2096 | Presence penalty, 0 disables it |
| `--repeat-penalty` | 1.0 | 2082 | Repeat penalty, 1.0 disables it |

The three disabled penalties matter. `--repeat-penalty 1.0` and
`--presence-penalty 0.0` leave the distribution untouched, which is the usual
setting for reasoning models. `--min-p 0.0` disables that filter, so `--top-p`
and `--top-k` do all the truncation.

## Chat and reasoning

### `--jinja` (line 3754)

Uses the Jinja template engine for chat. The model carries its own chat
template, and the server needs this flag to apply it.

### `--reasoning on` (line 3773)

Accepts `on`, `off` and `auto`. The source shows what `on` does: it sets
`enable_reasoning = 1` and puts `enable_thinking = "true"` into the default
template kwargs.

The `enable_thinking` value reaches the chat template. A model whose template
ignores that variable will not change behavior.

### `--reasoning-effort` (line 3791), not in the command

A separate flag that passes a level such as `low`, `high` or `xhigh` to the
chat template. The model card states that every benchmark in it was measured at
`xhigh`, and that the default is `high`.

To reproduce those numbers, add `--reasoning-effort xhigh`. The launch command
does not set it, so the template default applies.

### `--spec-type draft-mtp`, in the command

Every build carries the base model's multi-token-prediction layer, 0.49 GB
inside shard 1. llama.cpp loads it only when asked, and the launch command now
asks:

```sh
--spec-type draft-mtp --spec-draft-n-max 3
```

The model card reports 34% to 55% of drafted tokens accepted and 1.1 to 1.3
times faster generation in a short test on one H200. Measured here, on a prose
prompt at 262144 context with a 6000 MiB expert cache, it is 48.6 tok/s against
37.7 with drafting off, at 0.52 acceptance. `docs/tuning.md` has the sweep.

The draft context is the main model's context: `common/speculative.cpp` sets
`cparams.n_ctx = llama_n_ctx(ctx_tgt)` and an MTP context runs on the main
model's weights, so this layer adds only its own KV cache, 0.57 GiB at 1M and
0.14 GiB at 262144.

### `-md <file>` and `--spec-type draft-dflash2`

`-md` (line 4349) loads a separate draft model. `--spec-type` (line 4357)
picks which speculation implementation to run; the accepted values are listed
by `llama-server --help`. `draft-dflash2` is the block-diffusion draft with the
candidate selector, converted from `RadixArk/Qwen4-35B-A3B-Dflash2` to GGUF by
the repository named in `config/models.env`.

The draft proposes a whole block per forward pass. Its trained block size is 8
(one anchor plus 7 proposals), and `--spec-draft-n-max` (line 4223) is clamped
to that. The draft reads five of the target's layers, listed as
`dflash.target_layers = [20, 24, 28, 32, 36]` in the draft's metadata.

Measured here, this draft accepts 0.61 of what it proposes on repeated text and
0.11 on varied prose. The second figure is why it is not the default: a
verification step that carries 8 tokens of experts costs more than the 0.8
tokens it returns. `docs/tuning.md` has both numbers and the `n_max 3` variant
that does better on prose.

### `--spec-draft-type-k`, `--spec-draft-type-v` (lines 4173, 4186)

KV cache type for the draft context only. The launch command leaves both unset,
which keeps the draft at bf16, the type it was trained with. `DRAFT_CACHE_TYPE=q4_0`
cuts the draft KV cache by about three quarters if VRAM is tight. The same
block-size rule applies: `q4_0` has a block of 32, and the draft's head
dimension is 128.

### `--spec-draft-sampling` (line 4306)

`greedy` or `probabilistic`. The default is greedy, which drafts the most likely
path and lets the target verify it. `probabilistic` keeps the draft's
distribution so the target can accept by rejection sampling. The launch command
does not set it.

## Not in the command

None of the flags sets `--host` or `--port`. The default host is `127.0.0.1`
and the default port in this revision is **9931**, not the 8080 of older
releases. `common/common.h` line 653 holds that default:

```c
int32_t port = 9931;          // server listens on this network port
```

The server prints the exact URL when it starts:

```
I srv  server_on_li: listening on http://127.0.0.1:9931
```

Pass `--host 0.0.0.0` to reach it from another machine, and `--port 8080` if you
want the older default. The server has no API key set by default, so only
expose it on a trusted network.

The command does not set `--threads`, so llama.cpp uses the core count for the
CPU work. With 24 cores and 40 MoE layers on the CPU, `--threads 24` would make
the choice explicit.
