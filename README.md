# qwen4

Run a Qwen4 35B A3B model with llama.cpp on a 16 GB AMD RX 9060 XT.

The project holds the build scripts, the model download scripts, and the
launch command for `llama-server`. It also holds the notes from the
environment audit in [docs/](docs/).

## Where the model lives

The model does not fit in that card. Only about 1.8 GiB of the weights are in
VRAM. The rest sits in system memory or is read from disk as it is needed, and
that split is the point of the repository.

| Memory | Holds | Size |
| --- | --- | --- |
| VRAM | Dense path: attention, SSM, shared experts, indexer, output head | 1.82 GiB |
| VRAM | MoE expert cache, `--moe-cache-mib 6000` | 5.86 GiB |
| VRAM | KV cache at 262144 context, `q4_0` | 1.41 GiB |
| VRAM | Vulkan compute buffers at `-ub 1024` | 5.06 GiB |
| System RAM | Routed experts for all 40 layers, `--n-cpu-moe 40` | 11.70 GiB |
| System RAM | Token embedding, which llama.cpp treats as an input layer | 0.95 GiB |
| System RAM | Multimodal projector, kept on the CPU by `--no-mmproj-offload` | 0.84 GiB |
| Disk, memory-mapped | N-gram table, rows read on demand | 38.15 GiB |

Measured while serving: **14.71 GiB of the card's 15.92 GiB**, and a server
process residing at about **16 GiB of system RAM**.

The context and the expert cache trade against each other, and the exchange rate
is measured rather than assumed. At 262144 context the KV cache is 1.41 GiB
instead of 5.62, and the 4 GiB that frees buys a bigger expert cache, which is
what decode speed follows. Measured on a prose prompt with the MTP draft:

| `-c` | Expert cache | Decode |
| --- | --- | --- |
| 1048576 | 3000 MiB | 31.5 tok/s |
| 262144 | 6500 MiB | 44.4 tok/s |

So the requirement is a 16 GB card plus about 16 GiB of RAM plus 54 GiB of disk,
not a 16 GB card on its own. A machine with less system RAM can still run it,
because `--lazy-mode on` keeps the n-gram table mapped rather than resident, but
it will page.

[hardware.md](docs/hardware.md) has the per-tensor measurements behind these
figures, and [tuning.md](docs/tuning.md) explains why only the dense path earns
a place in VRAM.

## State

The setup is complete and verified. llama-server is built, the models are
downloaded, and the server answered a real request.

| Item | State |
| --- | --- |
| Build tools | installed |
| `llama-server` | built, `v1.1.1-dev`, build 12977, Vulkan backend |
| Vulkan device | `Vulkan0`, AMD Radeon RX 9060 XT |
| Weights | 14.47 GiB of tensor data, split between VRAM and system RAM (above) |
| MTP layer | current (`6c9edd5e`), refreshed with `scripts/patch-mtp.sh` |
| DFlash2 draft | 0.40 GiB, Q8_0, measured and not the default (see tuning.md) |
| n-gram table | 38.15 GiB |
| Projector | 0.84 GiB, `mmproj-F16.gguf` from the unsloth repository |
| Context | `-c 262144` |
| Expert routing | `--n-cpu-moe 40 --moe-cache-mib 6000 --ub 1024` |
| Speculative decoding | `mtp`, 0.52 acceptance on prose and 1.00 on repeated text |
| Decode | 41.5 tokens per second on prose, 71 to 75 on repeated text |
| Prefill | 545 to 712 tokens per second, depending on prompt length |
| One-shot test | `demos/tic-tac-toe.html`, no white color, game logic verified |

The build number 12977 answers the `b12974` or newer requirement. See
[docs/build.md](docs/build.md). The routing and speculative decoding
measurements are in [docs/tuning.md](docs/tuning.md), with the raw rows in
[docs/throughput-262k.csv](docs/throughput-262k.csv). The one-shot test is in
[docs/setup.md](docs/setup.md).

## The other two engines

vLLM and SGLang both support this model natively, including the n-gram table.
Both were attempted on this machine, and neither runs.

vLLM loads the checkpoint and stops on host memory. The FP8 PLE table needs
19.07 GiB of pinned host memory against 22 GiB available, and the two flags that
would avoid it are refused: `disk_offload` is CUDA-only for Qwen4, and a DFlash2
draft is not supported for this model at all.

SGLang stops earlier, at its kernel build, with `Unsupported GPU architecture
detected 'gfx1200'. Expected 'gfx942', 'gfx950', or 'gfx1250'`. Those targets are
all CDNA, so `sgl-kernel` installs nothing here and the server cannot start.

Both failures come back to the same thing: the 19 to 38 GiB n-gram table. This
repository's llama.cpp setup runs the same model on the same card because it
memory-maps that table from disk and reads one row per token.

[docs/engines.md](docs/engines.md) compares all three with the gate tables and
the arithmetic, and the numbers the two engines would have had to beat: 41.5
tokens per second on prose, 602 to 712 prefill, at 262144 context.

## Steps

Run these in order.

```sh
# 1. Install the build tools, if they are missing.
./scripts/setup-deps.sh

# 2. Build llama-server with the Vulkan backend.
./scripts/build-llama.sh

# 3. Download the models. Resumes where it stopped. About 54 GiB, including
#    the 0.40 GiB DFlash2 draft.
./scripts/fetch-models.sh

# 4. Refresh the MTP layer if the weights were downloaded before 2026-12-07.
#    Idempotent: a current file is reported and left alone.
./scripts/patch-mtp.sh

# 5. Check everything before you start the server.
./scripts/preflight.sh

# 6. Start the server.
./scripts/run-llama-server.sh
```

The server picks its own port. In this revision the default is **9931**, not
the 8080 of older releases. The startup log prints the exact URL:

```
I srv  server_on_li: listening on http://127.0.0.1:9931
```

Pass `--port 8080` to pin the old port, or set `LLAMA_ARG_PORT`.

## Driving it from Pi

```sh
./scripts/serve-pi.sh --ctx 524288 --mtp on
```

That starts the server at 512k with MTP drafting and declares the same context in
`~/.pi/agent/models.json`, reading the value back from the running server so the
two cannot disagree. `--list` shows the validated context and cache pairs,
`--stop` stops the server. See [docs/pi.md](docs/pi.md).

## Driving it from OpenCode

```sh
./scripts/opencode.sh
```

That starts the server, waits for it to be healthy, and opens OpenCode against
it. No global install is needed: the script falls back to `npx @opencode/cli`.
See [docs/opencode.md](docs/opencode.md).

## Layout

```
config/models.env            repositories, file names, context, speculative mode
opencode.jsonc               OpenCode provider and model definition
scripts/setup-deps.sh        check and install build dependencies
scripts/build-llama.sh       build llama-server from llama.cpp
scripts/fetch-models.sh      download the GGUF files from Hugging Face
scripts/patch-mtp.sh         refresh the MTP layer in the weights file
scripts/preflight.sh         verify binary, Vulkan device, files, memory budget
scripts/kv-budget.py         read GGUF metadata and compute the KV cache size
scripts/tune-moe.sh          sweep expert routing and report VRAM and speed
scripts/measure-throughput.sh  measure prefill and decode against the cache
scripts/measure-spec.sh      compare speculative methods and cache sizes
scripts/compare-engines.py   time any OpenAI-compatible endpoint from the client
docs/throughput.csv          the 1M rows behind docs/throughput.md
docs/throughput-262k.csv     the speculative decoding rows at 262144
scripts/audit-html.py        check a generated page in Chrome for white colors
scripts/opencode.sh          start the server, then open OpenCode
scripts/serve-pi.sh          start at a chosen context, then update Pi's model file
scripts/run-llama-server.sh  the launch command
demos/                       the one-shot tic-tac-toe page and screenshots
docs/                        audit notes and reference
models/                      the GGUF files
vendor/                      the llama.cpp checkout and build
```

## Documentation

| File | Contents |
| --- | --- |
| [docs/setup.md](docs/setup.md) | What was found, what was done, what is left |
| [docs/hardware.md](docs/hardware.md) | CPU, GPU, memory, disk, and the memory budget |
| [docs/flags.md](docs/flags.md) | Every flag in the launch command, with verified meaning |
| [docs/models.md](docs/models.md) | The four files, their three repositories, and how llama.cpp loads them |
| [docs/build.md](docs/build.md) | The build number, why llama.cpp v1.1.1, and how to build it |
| [docs/tuning.md](docs/tuning.md) | What filled the spare VRAM, and what speculative decoding accepts |
| [docs/engines.md](docs/engines.md) | llama.cpp against vLLM and SGLang on this machine, with the results of each attempt |
| [docs/throughput.md](docs/throughput.md) | Prefill and decode throughput, and how speed falls with context depth |
| [docs/opencode.md](docs/opencode.md) | Driving this server from OpenCode, with no global install |
| [docs/pi.md](docs/pi.md) | Registering the model in Pi, the script that keeps its context honest, and what a turn costs |
| [docs/troubleshooting.md](docs/troubleshooting.md) | Known failure modes on this hardware |
