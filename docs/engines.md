# Engine comparison: llama.cpp, vLLM, SGLang

Three serving engines can run Qwen4-35B-A3B. This page records what each one can
do on this hardware, what it measured, and where it stopped. It exists so that the
choice between them rests on numbers rather than on which engine is more
fashionable.

The short version: llama.cpp runs here because it can read the n-gram table from
disk and keep the experts in system RAM. vLLM and SGLang support this model
natively and are faster in principle, but on a 16 GB card with 30 GiB of RAM the
n-gram table is the problem, and only llama.cpp has a working answer for it on
this platform so far.

## What each engine supports for this model

All three support the architecture. The differences that matter are the n-gram
table, the speculative draft, and the platform.

| | llama.cpp | vLLM 0.34 | SGLang |
| --- | --- | --- | --- |
| Qwen4 architecture | `qwen4exp`, native | `Qwen4MoeForConditionalGeneration` | Qwen4 recipe, day-0 PR |
| n-gram table (PLE) | `--ple` shard, memory-mapped, rows read on demand | Engram, host RAM by default, disk mode for `Qwen4Exp` | Engram tables, host RAM, file-backed mode documented for BF16 |
| DFlash2 draft | `--spec-type draft-dflash2`, GGUF | `"method": "dflash"`, safetensors | `--speculative-algorithm DFLASH`, safetensors |
| MTP head | `--spec-type draft-mtp`, in the weights file | `"method": "mtp"` | `NEXTN` |
| MoE experts partly on CPU | `--n-cpu-moe` plus a VRAM expert cache | `--offload-backend prefetch`, whole layers | paged experts, experimental, CUDA only |
| This GPU | Vulkan, working | ROCm, `gfx1200` listed as supported | ROCm recipes target CDNA and gfx1151 only |
| Context in practice | 262144 | 262144 if the memory closes | not attempted |

## Measured: llama.cpp

These are measurements, not estimates. The rows are in
[throughput-262k.csv](throughput-262k.csv), produced by
`scripts/measure-spec.sh` on this machine, at 262144 context, one slot, greedy
sampling, warmup discarded.

| Configuration | Repeated prompt | Prose prompt | Acceptance on prose |
| --- | --- | --- | --- |
| no draft, 2200 MiB expert cache | 28.8 tok/s | 23.0 tok/s | n/a |
| no draft, 6000 MiB expert cache | 34.6 tok/s | 32.4 tok/s | n/a |
| MTP, 6000 MiB | 72.9 tok/s | 41.5 tok/s | 0.52 |
| DFlash2, block 7, 5000 MiB | 59.3 tok/s | 19.6 tok/s | 0.12 |
| DFlash2, block 3, 5000 MiB | 55.8 tok/s | 31.2 tok/s | 0.35 |

Prefill at 262144 context runs from 545 tok/s at 1k tokens to 712 at 4k and 602 at
32k. Peak VRAM is 14.5 GiB of the card's 15.92.

## Not yet measured: vLLM and SGLang

Both need ROCm, and ROCm is not installed on this machine. It is a set of Arch
packages, so installing it needs a password, which is the only reason these two
columns are empty.

What is known before running them, from their own documentation:

| | vLLM | SGLang |
| --- | --- | --- |
| Install size | about 10 GiB of Python packages | about 12 GiB plus a compiled sgl-kernel |
| Checkpoint | 42.6 GiB, W4A16 with an FP8 PLE table | 56 GiB FP8, or 106 GiB BF16 |
| PLE table | 19.5 GiB in host RAM, or disk with `disk_offload` | 19 GiB in host RAM, or file-backed for BF16 |
| Weights offload | about 8 GiB of experts out of 23 GiB | at least 21 GiB of 37 GiB |
| Host RAM available | about 22 GiB | about 22 GiB |
| Card support | `gfx1200` listed for the RX 9000 series | CDNA and gfx1151 recipes only |

The arithmetic does not close without the PLE table moving off host RAM. vLLM
documents a disk mode for that and restricts it to `Qwen4Exp` checkpoints on CUDA;
this checkpoint is `Qwen4Moe`, so the disk mode may refuse to start. SGLang
documents a file-backed PLE mode for the BF16 checkpoint, which needs 106 GiB on
disk and 68 GiB of weights in 15.92 GiB of VRAM.

## How the two attempts are structured

Each has its own branch, so the swap is complete and reviewable on its own:

| Branch | Engine | What it contains |
| --- | --- | --- |
| `feat/vllm-engine` | vLLM | ROCm install, venv, checkpoint fetch, preflight with the memory arithmetic, launch command, `docs/vllm.md` |
| `feat/sglang-engine` | SGLang | sgl-kernel build at the Qwen4 ref, launch command, preflight, `docs/sglang.md` |

Each branch keeps the llama.cpp path in the tree, because it is the baseline the
swap has to beat. Each branch carries a gate table that records the first step
that failed, with the message, if a step fails.

## How the comparison will be made

`scripts/compare-engines.py` times any OpenAI-compatible endpoint from the client
side, because llama-server reports its own timings object and the other two do
not. It measures time to first token, prompt tokens, decode tokens, and decode
rate from the stream itself, so every engine is measured the same way.

The protocol matches what produced the llama.cpp rows above: 262144 context,
one request at a time, greedy sampling, a discarded warmup, a 609-token prose
prompt and a 481-token repeated prompt, two repeats each.

The comparison is honest only if it holds these constant across engines:

- the same prompt, built by `scripts/measure-spec.sh` and reused
- the same context length, which may force a lower value on vLLM and SGLang
- the same sampling, temperature 0 with top-p 1.0
- the same acceptance reporting, which llama.cpp prints and the others expose
  through their own metrics

## What would make an engine win

Decode rate on prose is the number that matters for an agent loop, because that
is what a turn spends its time on. llama.cpp currently gives 41.5 tok/s there.
Time to first token matters for the first turn of a session, where llama.cpp
processes about 19.6k tokens of system prompt and tool schemas.

An engine that cannot hold 262144 context, or that loses the n-gram table, is not
in the same comparison: the n-gram table is a quality feature of this model, and
dropping it changes the answers, not just the speed.
