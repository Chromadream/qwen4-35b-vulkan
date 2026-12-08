# Troubleshooting

These are the failure modes this configuration can hit on this machine. Each
entry gives the symptom, the cause, and the fix.

## llama.cpp picks the Intel integrated GPU

Symptom: the server starts but generation is very slow, or the startup log
reports a small VRAM budget.

Cause: the machine has two Vulkan devices. The built binary reports them in this
order:

```
Vulkan0: AMD Radeon RX 9060 XT (RADV GFX1200) (16304 MiB, 14861 MiB free)
Vulkan1: Intel(R) Graphics (ARL) (23638 MiB, 21274 MiB free)
```

The launch command does not name a device, so llama.cpp takes the first one.
`Vulkan0` is the AMD card, so no flag is needed today. A driver update could
change the order.

Check which devices llama.cpp sees:

```sh
vendor/llama.cpp/build/bin/llama-server --list-devices
```

Pick the AMD device by name:

```sh
./scripts/run-llama-server.sh --device Vulkan0
```

Use the exact name that `--list-devices` prints. Extra arguments pass through
to `llama-server`, so no edit to the script is needed.

## Load stops with a V cache error

Symptom: startup fails with
`V cache type q4_0 with block size 32 does not divide n_embd_head_v`.

Cause: the V head dimension of some layer is not a multiple of the `q4_0` block
size, which is 32.

Fix: use `--cache-type-v f16` for that model, or pick a quantized type with a
smaller block. A `f16` V cache uses more memory, so recompute the budget with
`scripts/kv-budget.py`.

## Load stops because flash attention is off

Symptom: startup fails with a message that a quantized V cache needs flash
attention.

Cause: `src/llama-context.cpp` rejects a quantized V cache unless flash
attention is enabled.

Fix: keep `-fa on`. Do not turn it off together with `--cache-type-v q4_0`.

## Out of memory while loading

Symptom: the process is killed, or the server reports a failed buffer
allocation.

Cause: the model, the ngram shard and the KV cache do not fit in 15.92 GiB of
VRAM plus available RAM.

Fix: move more expert layers to the CPU. Raise `--n-cpu-moe` one step at a time.
Each step moves one layer of expert weights out of VRAM.

Second fix: lower `-c`. The KV cache scales linearly with context. Compute the
new size before you change it.

## The machine becomes unresponsive during load

Symptom: the desktop stutters, and the load takes a long time.

Cause: `--load-mode mmap` lets the kernel evict model pages. With 30 GiB of RAM
and zram swap, the kernel spends time compressing and switching pages.

Fix: raise `--n-cpu-moe` or lower `-c` so the working set is smaller than RAM.
Do not switch to `--load-mode mlock`, because the model does not fit in RAM and
the allocation will fail.

## `--lazy-mode on` is rejected

Symptom: startup fails with a message about mmap.

Cause: lazy mode requires memory mapping, and another load mode disables it.

Fix: keep `--load-mode mmap`. Do not combine `--lazy-mode on` with
`--load-mode none` or `--load-mode dio`.

## Prompt processing is very slow

Symptom: a long prompt takes minutes before the first output token.

Cause: the micro-batch is too small. `-ub 64` limits the physical batch to 64
tokens, so with `-b 2048` the server needs 32 passes for each chunk. Raising it
to 1024 took prefill from 88 to 549 tokens per second.

Fix: the shipped default is now `-ub 1024`. Raise it further with
`UBATCH=2048 ./scripts/run-llama-server.sh`, and watch VRAM: the wider batch
needs more for compute buffers and costs decode speed.

## Every request is slow, even with the same prompt

Symptom: repeating a prompt costs the same time as the first run.

Cause: usually the first turn of a new session, which pays the full prompt once.
Measured, later turns reuse the prefix even with `--cache-ram 0`, because the
single slot keeps its own state.

Fix: nothing to fix if it is the first turn. If *every* turn is slow, the
micro-batch is small; see the entry above. Raising `--cache-ram` was measured
and does not help here.

## `--ple` does not load the n-gram file

Symptom: startup reports a shard or tensor mismatch, or the server stops while
trying to find the second shard.

Cause: in this revision `--ple` is a shard loader, not a per-layer embedding
switch. The file must be the n-gram table that matches the model, which is the
one file shard 2 contributes. The metadata of shard 1 declares
`split.count = 2` and 912 tensors total, of which 911 are in shard 1.

Fix: confirm the file name and that the repository revision matches the model
shard. Check that `FILE_NGRAM` in `config/models.env` points at
`ngram/Qwen4-35B-A3B-ngram-BF16.gguf` and not at a partial download.
`scripts/fetch-models.sh` compares the file size with the server, so a truncated
table is caught before the server starts.

## A download produced a small HTML file

Symptom: a file in `models/` is a few kilobytes and does not start with `GGUF`.

Cause: a gated repository returned a login page instead of the file.

Fix: export `HF_TOKEN` and run `scripts/fetch-models.sh` again. The script
deletes a file that fails the magic check and then resumes or restarts it,
depending on the size.

## The n-gram table thrashes against RAM

Symptom: the machine swaps heavily once the server starts, and the load never
settles.

Cause: the BF16 n-gram table is 38.15 GiB, which is larger than the 30 GiB of
RAM. `--lazy-mode on` keeps it memory-mapped and reads rows on demand, but the
page cache still competes with the expert weights that `--n-cpu-moe 40` keeps
resident.

Fix: switch to the Q8_0 table at 20.27 GiB. Change `FILE_NGRAM` in
`config/models.env` to `ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf` and delete the
BF16 file. The model card reports that the table type changes neither VRAM use
nor speed, but that the Q8_0 table was not benchmarked.

## The server is not reachable at port 8080

Symptom: `curl` to `http://127.0.0.1:8080` is refused, although the server
started.

Cause: the default port in this revision is 9931, not the 8080 of older
releases. `common/common.h` line 653 sets `int32_t port = 9931;`. The command
does not pass `--port`, so the server uses that default.

Fix: read the port from the startup log, which prints the full URL, or pin the
port:

```sh
./scripts/run-llama-server.sh --port 8080
```

## The server warns about tensor overrides with mmap

Symptom: `tensor overrides to CPU are used with mmap enabled - consider using
--load-mode none for better performance`.

Cause: `-ot per_layer_token_embd=CPU` puts a tensor in system memory while
`--load-mode mmap` maps the files. The combination costs some performance
because that tensor cannot be mapped straight through.

Fix: keep it. `--load-mode none` would break `--lazy-mode on`, which requires
mmap, and the 38.15 GiB table would then have to be resident. The warning is
informational.

## The server warns about unused blk.40 tensors

Symptom: `model has unused tensor blk.40.attn_k.weight ... -- ignoring`.

Cause: layer 40 is the MTP layer, and llama.cpp loads it only for speculative
decoding.

Fix: nothing. The tensors are ignored by design. The launch command now passes
`--spec-type draft-mtp`, so the warning is gone; if you pass `SPEC=off`, it
returns.

## Speculative decoding makes generation slower

Symptom: with a draft loaded, decode is slower than with `SPEC=off`, and the
server log shows a low acceptance:

```
slot print_timing: id 0 | task 0 | draft acceptance = 0.11765 (110 accepted / 935 generated), mean len = 1.82
```

Cause: the draft proposes tokens the target rejects, and every proposal is
verified in one batch that fetches experts for all of them. Low acceptance on a
memory-bound MoE costs more than it saves.

Two things to try, in order.

1. Raise `--moe-cache-mib`. At 262144 context, MTP on prose measured 23.0 tok/s
   with a 2200 MiB cache and 41.5 with 6000. The same draft, same acceptance,
   different result, because the cache absorbs the wider expert traffic.
2. Change the draft. On prose, DFlash2 accepts 0.12 of a 7-token block, MTP
   accepts 0.52. `SPEC=mtp` is the default for that reason. If you want the
   DFlash2 draft anyway, `SPEC=dflash2 DRAFT_N_MAX=3` accepts 0.35, which is
   about break-even.

The full comparison is in [tuning.md](tuning.md).

## The DFlash2 draft needs more VRAM than expected

Symptom: after enabling `SPEC=dflash2`, the server fails to allocate, or the
machine slows down while a long context is in use.

Cause: llama.cpp creates the draft context at the target's context size
(`cparams.n_ctx = llama_n_ctx(ctx_tgt)`), so the draft allocates its own KV
cache: 5120 bytes per token at bf16, which is 1.37 GiB at 262144 and 5.4 GiB at
1048576.

Fix, in order of preference: lower `CTX`, lower `MOE_CACHE_MIB`, or set
`DRAFT_CACHE_TYPE=q4_0`, which cuts the draft cache to about a quarter.
`scripts/preflight.sh` prints the draft cache size before you start.

## The server is not reachable from another machine

Symptom: `curl` to the port works locally but not from elsewhere.

Cause: the command does not set `--host`, so the server binds `127.0.0.1`.

Fix: `./scripts/run-llama-server.sh --host 0.0.0.0`. The server sets no API key
by default either, so only do this on a trusted network.
