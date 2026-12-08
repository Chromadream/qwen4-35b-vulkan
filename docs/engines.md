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

## Measured: vLLM, which does not fit

The vLLM attempt ran end to end on this machine and stopped on host memory. It is
not a matter of flags: the two that would have worked around it are refused.

| Gate | Result |
| --- | --- |
| ROCm 10.2 user-space installed | passed |
| `rocminfo` reports `gfx1200` | passed, `AMD Radeon RX 9060 XT`, 15.92 GiB |
| vLLM with a ROCm build of torch | passed, `0.35.0rc1.dev376`, torch `2.14.0+rocm10.1.0` |
| 42.58 GiB checkpoint downloaded | passed, 23.50 GiB W4A16 plus 19.07 GiB FP8 PLE |
| Architecture recognised | passed, `Qwen4MoeForConditionalGeneration` with `ple_layer_ids: [2]` |
| DFlash2 draft | failed: "Qwen4Exp speculative decoding supports only its native MTP checkpoint and linear n-gram proposers" |
| PLE table on disk | failed: "disk_offload requires a Qwen4Exp model on CUDA or XPU" |
| PLE table in host RAM | failed: `hipErrorOutOfMemory` allocating 19.07 GiB pinned |

Two detection bugs had to be fixed first, and both are recorded in
`scripts/vllm-serve.py`: `torch.cuda.device_count()` returns 0 until
`torch.cuda.init()` runs, and `amdsmi` reports no GPUs if HIP was initialized
before its library loaded. Neither is a vLLM bug; both are this machine.

The decisive arithmetic:

| | Needs | Has |
| --- | --- | --- |
| Pinned host memory for the PLE table | 19.07 GiB | |
| Host memory for the experts that do not fit in VRAM | about 11 GiB | |
| Total | about 30 GiB | 22 GiB available of 30 GiB |

The table alone takes 87% of the free RAM. `ulimit -l` is 8 MiB on this machine,
which pinned allocations of that size also run into.

So the answer for vLLM here is no, and the reason is the n-gram table, not the
card. A machine with about 48 GiB of RAM would change that; so would CUDA, where
the table can stay on disk.

## Measured: SGLang, which cannot build for this card

SGLang's attempt stopped earlier than vLLM's, at its own kernel build.

| Gate | Result |
| --- | --- |
| ROCm 10.2 user-space installed | passed |
| `rocminfo` reports `gfx1200` | passed |
| torch for ROCm in a venv | passed, `2.14.0+rocm10.1.0`, CPython 3.14 |
| SGLang source at the Qwen4 ref | passed |
| `sgl-kernel` builds for this card | **failed** |
| Checkpoint, server, measurement | not reached |

`sgl-kernel`'s ROCm build says it in one line and exits 1:

```
Warning: Unsupported GPU architecture detected 'gfx1200'.
Expected 'gfx942', 'gfx950', or 'gfx1250'.
```

It installs nothing, so `import sgl_kernel` fails and the server cannot start.
Those three targets are CDNA: MI300, MI350 and a newer Instinct part. RDNA4 is
not among them, and SGLang's AMD documentation covers Instinct parts plus the
gfx1151 RDNA3.5 iGPU.

The memory problem sits behind that gate and is larger than vLLM's:

| Checkpoint | Weights | PLE table | Why it does not fit |
| --- | --- | --- | --- |
| BF16 | about 68 GiB | 38 GiB, can be file-backed | 68 GiB of weights against 15.92 GiB of VRAM |
| FP8 | about 37 GiB | 19 GiB in unified memory | 21 GiB of weights offloaded beside a 19 GiB table, in 22 GiB of free RAM |
| NVFP4 | about 25 GiB | 19 GiB on the GPU | needs Blackwell |

So SGLang fails on two counts on this machine, and the first one is not a memory
matter at all.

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
