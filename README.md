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
| VRAM | MoE expert cache, `--moe-cache-mib 2200` | 2.20 GiB |
| VRAM | KV cache at 1M context, `q4_0` | 5.62 GiB |
| VRAM | Vulkan compute buffers at `-ub 1024` | 5.06 GiB |
| System RAM | Routed experts for all 40 layers, `--n-cpu-moe 40` | 11.70 GiB |
| System RAM | Token embedding, which llama.cpp treats as an input layer | 0.95 GiB |
| System RAM | Multimodal projector, kept on the CPU by `--no-mmproj-offload` | 0.84 GiB |
| Disk, memory-mapped | N-gram table, rows read on demand | 38.15 GiB |

Measured while serving: **14.70 GiB of the card's 15.92 GiB**, and a server
process residing at **16.16 GiB of system RAM**.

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
| n-gram table | 38.15 GiB |
| Projector | 0.84 GiB, `mmproj-F16.gguf` from the unsloth repository |
| Expert routing | `--n-cpu-moe 40 --moe-cache-mib 2200 --ub 1024` |
| Decode | 31.2 tokens per second |
| Prefill | 549 to 756 tokens per second, depending on prompt length |
| First turn in Pi | 50 seconds for a 19645-token prompt |
| One-shot test | `demos/tic-tac-toe.html`, no white color, game logic verified |

The build number 12977 answers the `b12974` or newer requirement. See
[docs/build.md](docs/build.md). The routing measurements are in
[docs/tuning.md](docs/tuning.md), and the one-shot test is in
[docs/setup.md](docs/setup.md).

## Steps

Run these in order.

```sh
# 1. Install the build tools, if they are missing.
./scripts/setup-deps.sh

# 2. Build llama-server with the Vulkan backend.
./scripts/build-llama.sh

# 3. Download the models. Resumes where it stopped.
./scripts/fetch-models.sh

# 4. Check everything before you start the server.
./scripts/preflight.sh

# 5. Start the server.
./scripts/run-llama-server.sh
```

The server picks its own port. In this revision the default is **9931**, not
the 8080 of older releases. The startup log prints the exact URL:

```
I srv  server_on_li: listening on http://127.0.0.1:9931
```

Pass `--port 8080` to pin the old port, or set `LLAMA_ARG_PORT`.

## Driving it from OpenCode

```sh
./scripts/opencode.sh
```

That starts the server, waits for it to be healthy, and opens OpenCode against
it. No global install is needed: the script falls back to `npx @opencode/cli`.
See [docs/opencode.md](docs/opencode.md).

## Layout

```
config/models.env            repositories, file names, llama.cpp revision
opencode.jsonc               OpenCode provider and model definition
scripts/setup-deps.sh        check and install build dependencies
scripts/build-llama.sh       build llama-server from llama.cpp
scripts/fetch-models.sh      download the GGUF files from Hugging Face
scripts/preflight.sh         verify binary, Vulkan device, files, memory budget
scripts/kv-budget.py         read GGUF metadata and compute the KV cache size
scripts/tune-moe.sh          sweep expert routing and report VRAM and speed
scripts/measure-throughput.sh  measure prefill and decode, write the CSV
docs/throughput.csv          the measured rows behind docs/throughput.md
scripts/audit-html.py        check a generated page in Chrome for white colors
scripts/opencode.sh          start the server, then open OpenCode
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
| [docs/models.md](docs/models.md) | The three files, their two repositories, and how llama.cpp loads them |
| [docs/build.md](docs/build.md) | The build number, why llama.cpp v1.1.1, and how to build it |
| [docs/tuning.md](docs/tuning.md) | Filling the spare VRAM with the MoE expert cache, and the 1M KV cache measurements |
| [docs/throughput.md](docs/throughput.md) | Prefill and decode throughput, and how speed falls with context depth |
| [docs/opencode.md](docs/opencode.md) | Driving this server from OpenCode, with no global install |
| [docs/pi.md](docs/pi.md) | Registering the model in Pi, and what a turn actually costs |
| [docs/troubleshooting.md](docs/troubleshooting.md) | Known failure modes on this hardware |
