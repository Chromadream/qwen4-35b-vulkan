# Setup notes

This page records the state of the machine, the work that was done, and what
remains.

## What the audit found

The directory `/home/mirakurunchan/repos/qwen4` was empty and was not a git
repository. The machine had no `llama-server`, no `llama.cpp` checkout, and no
GGUF file anywhere on any mounted disk.

The launch command needs three model files. None of them were present. A search
covered `/`, `/home`, `/mnt/old-games2` and `/mnt/media-dump`.

The machine has an AMD Radeon RX 9060 XT with 15.92 GiB of VRAM. The Vulkan
driver stack is installed and reports the card. There is no ROCm and no CUDA.

The build tools `cmake`, `ninja`, `vulkan-headers` and `spirv-headers` were
missing, and `sudo` required a password.

See [hardware.md](hardware.md) for the full inventory.

## What changed during the setup

You installed the four build packages with `pacman`, so the toolchain is now
present.

You named the model source, which turned out to be two repositories:
`ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF` for the weights and the n-gram table,
and `unsloth/Qwen4-35B-A3B-GGUF` for `mmproj-F16.gguf`.

## Three places where the request did not match the repository

The filenames in the original command do not all exist in the repositories, so
the config uses the real ones. These are the differences.

**There is no second weight shard.** The ISTA repository stores only
`-00001-of-00002.gguf`. The file named `-00002-of-00002.gguf` is the n-gram
table, which the repository keeps in `ngram/`. The GGUF metadata confirms it:
`split.count` is 2, shard 1 holds 911 of 912 tensors, and the missing tensor is
the 20.5B-parameter table.

**The projector has a different name and repository.** The command names
`mmproj-F16.gguf`, and that file exists in `unsloth/Qwen4-35B-A3B-GGUF` at
899,283,200 bytes. The ISTA repository has a different projector named
`mmproj-Qwen4-35B-A3B-BF16.gguf`. The config uses the unsloth file at your
instruction.

**The projector needed a per-file repository setting.** `config/models.env` now
carries `HF_REPO` for the weights and the n-gram table, and `HF_REPO_MMPROJ` for
the projector. `scripts/fetch-models.sh` downloads each file from the repository
that owns it.

## What the audit verified about the command

Every flag in the command exists in llama.cpp. The check used `common/arg.cpp`
from tag `v1.1.1`, published 2026-12-04.

Two findings are worth repeating here.

**`--ple` is an alias for `--shard`.** Line 3052. The n-gram table is shard 2 of
the model, so the command loads it without renaming it to
`-00002-of-00002.gguf`. Both routes in the model card reach the same result.

**The `-ot` pattern matches exactly one tensor, in shard 2.** Shard 1 has 911
tensors and none is named `per_layer_token_embd`. Its per-layer embedding
tensors are `blk.1.ple_conv1d`, `blk.1.ple_key`, `blk.1.ple_value` and three
normalisation tensors. Shard 2 holds one tensor, named
`per_layer_token_embd.weight`, at dims 128 by 160003584 in BF16. The override
therefore targets the n-gram table, which is what keeps it in system memory
rather than VRAM.

See [flags.md](flags.md) for each flag and its source line.

## What was built

The project adds seven scripts, one config file and six documents.

`config/models.env` holds both repositories, the three file names, and the
llama.cpp revision. It is the only file you have to edit.

`scripts/lib.sh` holds shared helpers: it finds the project root from any working
directory, loads the config, and defines `log`, `warn`, `die`, `require_cmd` and
`gib`.

`scripts/setup-deps.sh` checks the build dependencies with `pacman -Q`, checks
`glslc`, prints the install command, and verifies that `vulkaninfo` sees a
device.

`scripts/build-llama.sh` clones llama.cpp at the pinned tag into `vendor/`,
fetches the full history so the build number is correct, configures a Release
build with the Vulkan backend, and builds only the `llama-server` target.

`scripts/fetch-models.sh` downloads each file from its own repository. It asks
the server for the expected size and compares it with what is on disk, so it can
tell a complete file from an interrupted one. A partial file starts with the
`GGUF` magic bytes too, so the magic alone is not enough.

`scripts/kv-budget.py` reads the GGUF metadata and tensor table and computes the
KV cache size for a given context and cache type. It reads only the header, so
it runs in a moment and works on a partially downloaded file.

`scripts/preflight.sh` runs every check at once.

`scripts/run-llama-server.sh` starts `llama-server` with the command from the
request. Extra arguments pass through, and `N_CPU_MOE`, `MOE_CACHE_MIB` and
`MODEL_ALIAS` can be overridden from the environment.

`scripts/tune-moe.sh` sweeps `--n-cpu-moe` values and reports peak VRAM and
decode speed for each.

`scripts/measure-throughput.sh` measures prefill and decode across context
lengths and writes `docs/throughput.csv`.

`scripts/audit-html.py` loads a generated page in Chrome, reads the computed
colour of every element and its pseudo-elements, and plays a game to check the
logic.

`scripts/opencode.sh` starts the server and opens OpenCode against it, falling
back to `npx @opencode/cli` when OpenCode is not installed. `opencode.jsonc` in
the repository root defines the provider and model it uses.

## What the build produced

| Item | Result |
| --- | --- |
| Version | `1.1.1-dev` |
| Build number | 12977 |
| Commit | `1579b0254` |
| Compiler | GNU 16.2.1 |
| Backends | CPU (`-march=native`) and Vulkan |
| Binary | `vendor/llama.cpp/build/bin/llama-server` |

Build 12977 is three builds newer than `b12974`. The details, and the commits
that landed after the tag, are in [build.md](build.md).

## The command was tested against the binary

Running the full command with paths that do not exist showed that every flag is
accepted. The server reached model loading and failed only on the missing files:

```
I srv load_model: loading model '/tmp/nonexistent-00001-of-00002.gguf'
E llama_model_load: error loading model: failed to load model
```

No flag produced a parse error. So the command in `scripts/run-llama-server.sh`
has no typo and no option that this revision rejects.

## The server was run and answered requests

The setup was verified end to end. The server started with the command exactly
as written, loaded the model, and answered two chat requests.

| Measurement | Value |
| --- | --- |
| Time to `listening`, from process start | 6.7 s cold, 2.1 s with a warm page cache |
| Endpoint chosen | `http://127.0.0.1:9931` |
| Context reported by `/props` | 1048576 |
| Capabilities | `completion`, `multimodal` |
| Prompt evaluation | 23.5 then 36.5 tokens per second |
| Text generation | 16.5 then 15.0 tokens per second |
| VRAM in use | 10.99 GiB of 15.92 GiB |
| Resident memory of the process | 14.82 GiB |

Those figures are from the command exactly as written. After the expert routing
tuning in [tuning.md](tuning.md), decode measured 31.2 tokens per second in the
benchmark and prefill 549 to 756, at 14.53 GiB of VRAM. A real Pi first turn of
19645 tokens completes in 50 seconds. Prefill and decode across context lengths
are in [throughput.md](throughput.md).

A request for `84 * 3 / 2` returned `126`.

The 6.7 second load is the result of `--load-mode mmap` with
`--lazy-mode on`. The server maps the files instead of reading them, so startup
does not wait for 52 GiB of weights and n-gram table.

Generation runs at about 15 tokens per second. Every routed expert is on the
CPU because of `--n-cpu-moe 40`, so this figure is set by memory bandwidth and
the 24 cores, not by the GPU. See [hardware.md](hardware.md) for the headroom
that would allow moving some experts back to the GPU.

### Warnings the server prints

Three warnings appeared. None is a failure.

```
W llama_model_loader: tensor overrides to CPU are used with mmap enabled
  - consider using --load-mode none for better performance
```

This is the cost of `-ot per_layer_token_embd=CPU` together with
`--load-mode mmap`. Switching to `--load-mode none` would break
`--lazy-mode on`, which requires mmap, and the 38.15 GiB table would then need
to be resident. Keep the current combination.

```
W srv init: --cache-idle-slots requires --cache-ram, disabling
```

Expected. `--cache-ram 0` disables the idle-slot cache, which depends on it.
Measured, that costs nothing here: prefix reuse still works through the single
slot. See [throughput.md](throughput.md).

```
W model has unused tensor blk.40.attn_k.weight ... -- ignoring
```

Layer 40 is the MTP layer. Its attention tensors are ignored until you enable
speculative decoding with `--spec-type draft-mtp`.

## One-shot coding test

The tuned server was tested with a single request. No retry, no follow-up, no
editing of the output.

The request asked for a self-contained playable tic-tac-toe page with one hard
constraint: no element may have white color. It also told the model to check
itself before answering.

| Result | Value |
| --- | --- |
| Tokens generated | 2063 in 67 s, 33.3 tokens per second |
| Output | `demos/tic-tac-toe.html`, 5694 bytes, one file |
| External resources | none |
| Finish reason | `stop` |

The model spent 310 characters on reasoning and spent it on the constraint:

> Need to verify that white is not used at all. Write a dark-themed tic-tac-toe
> with amber/cyan/mint colors. Avoid white keyword, #fff, rgb(255,255,255).
> Use only tinted colors.

### The white check

Grepping the source is not enough, because a color can arrive by inheritance or
from a pseudo-element. `scripts/audit-html.py` loads the page in Chrome and
reads the computed `color`, `backgroundColor`, all four `border*Color`, 
`outlineColor`, `caretColor` and `textDecorationColor` of every element and its
`::before` and `::after`.

| Check | Result |
| --- | --- |
| Color values read | 634, across 22 elements and their pseudo-elements |
| White or near-white, luminance above 0.85 with saturation below 0.12 | none |
| Brightest color | `rgb(111,227,160)`, mint, luminance 0.609 |
| Source-level grep for `white`, `#fff`, `#ffffff`, `rgb(255,255,255)`, 100% lightness | no hits |

White has luminance 1.000. The brightest color in the page reaches 0.609, so
there is no near-white either.

### The game check

The same script clicks cells and reads the result, so the page is tested as a
program and not only as a stylesheet.

```
[ok  ] board found: _|_|_|_|_|_|_|_|_
[ok  ] click 0: TIC-TAC-TOE Player O's turn X Reset
[ok  ] click 3: TIC-TAC-TOE Player X's turn X O Reset
[ok  ] click 1: TIC-TAC-TOE Player O's turn X X O Reset
[ok  ] click 4: TIC-TAC-TOE Player X's turn X X O O Reset
[ok  ] click 2: TIC-TAC-TOE Player X wins! X X X O O Reset
[ok  ] locked after win: cell 5 "" -> ""
[ok  ] reset clears board: 0 cells still filled
```

### Screenshots

`demos/tic-tac-toe-empty.png` and `demos/tic-tac-toe-win.png` were rendered at
900 by 760. The winning row is highlighted with a mint glow, X is mint, O is
cyan, the panel is dark navy, and the background is near black.

Reproduce with:

```sh
python3 scripts/audit-html.py
```

## What remains

Nothing. The setup is complete and verified. To use the model, run
`scripts/run-llama-server.sh` and read the URL from the log.

## What was not changed

No file outside this directory was touched, apart from the four packages you
installed. `sudo` was not used by any script. `docker` was not used, and its
daemon is still not running.

The build writes only into `vendor/`, and the download writes only into
`models/`. Both are in `.gitignore`.
