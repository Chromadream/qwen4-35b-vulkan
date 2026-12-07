# Building llama.cpp

## Version and build number

llama.cpp publishes two kinds of tag. The `bNNNNN` tags are rolling builds, one
per merge. The `vX.Y.Z` tags are stable releases. The build number is the
commit count.

This project pins `v1.1.1`, which is **build 12977**. That answers the question
of whether the build is `b12974` or newer: it is, by three builds.

| Reference | Build number | Date |
| --- | --- | --- |
| `b12974`, the stated minimum | 12974 | 2026-12-04 06:24 UTC |
| `v1.1.1`, pinned here | 12977 | 2026-12-04 08:21 UTC |
| `b13043`, latest at audit time | 13043 | 2026-12-07 04:43 UTC |

Confirm the number from the binary:

```sh
vendor/llama.cpp/build/bin/llama-server --version
# version: 1.1.1-dev (build 12977, commit 1579b0254)
```

The build number comes from `git rev-list --count HEAD`. A shallow clone has one
commit, so the same build reports `build 1` and the number is useless.
`scripts/build-llama.sh` therefore runs `git fetch --unshallow` before it
configures the build. If you build by hand, do the same.

### Commits after the pinned tag

Four commits mentioning `qwen4exp` landed between `v1.1.1` and the audit. None
of them changes the command this project runs.

| Commit | Date | Subject | Relevance here |
| --- | --- | --- | --- |
| `a105b192` | 2026-12-05 | qwen4exp: MTP `eh_proj` as one matmul | MTP layer only, used by speculative decoding |
| `0a069810` | 2026-12-05 | qwen4exp: normalize MTP hidden input | MTP layer only |
| `db7654fe` | 2026-12-05 | model: apply control vectors in qwen4exp | Control vectors are not used |
| `a8fd0643` | 2026-12-06 | cuda: fuse 3-op sigmoid for qwen4exp | CUDA only, this machine uses Vulkan |

The launch command does not enable speculative decoding, so the MTP fixes do not
apply. To take all four anyway, set `LLAMA_CPP_REF="b13043"` in
`config/models.env` and rebuild.

## Why a pinned revision

The launch command uses flags that do not exist in older releases. The build
script pins tag `v1.1.1`, which was published on 2026-12-04.

The pin was chosen after a check of `common/arg.cpp` in the tag. These flags are
present, with their line numbers:

| Flag | Line |
| --- | --- |
| `--ple` | 3052 |
| `--load-mode` | 2678 |
| `--lazy-mode` | 2697 |
| `--cache-ram` | 1707 |
| `--n-cpu-moe` | 2754 |
| `--no-mmproj-offload` | 2589 |
| `--reasoning` | 3773 |
| `--reasoning-effort` | 3791 |

The tag also contains the model support the GGUF files need. PR
`ggml-org/llama.cpp#33626` (`model: qwen4`) merged on 2026-12-03 at 18:18 UTC,
which is one day before the tag. `src/llama-arch.cpp` in `v1.1.1` contains
`LLM_ARCH_QWEN4EXP` with the name string `qwen4exp`, which is the architecture
the GGUF files declare, and `llm_arch_is_hybrid` returns true for it.

To confirm a different revision, download `common/arg.cpp` from that revision
and search for `"--ple"`. Then check that `src/llama-arch.cpp` contains
`qwen4exp`.

## Dependencies

The Vulkan backend needs more than a compiler. The build fails at configure time
without these.

| Package | Purpose |
| --- | --- |
| `cmake` | Build system |
| `ninja` | Build tool |
| `vulkan-headers` | Vulkan C headers |
| `spirv-headers` | CMake config package, required by `ggml-vulkan` |
| `shaderc` | Provides `glslc`, which compiles the compute shaders |

`ggml/src/ggml-vulkan/CMakeLists.txt` calls
`find_package(Vulkan COMPONENTS glslc REQUIRED)` and
`find_package(SPIRV-Headers CONFIG REQUIRED)`. Both packages must resolve, so a
missing `spirv-headers` stops the build even though the Vulkan loader is
installed.

At runtime the Vulkan loader and an installable client driver are needed
separately. Both are already present here as `vulkan-icd-loader`,
`vulkan-radeon` and `vulkan-intel`.

Run `./scripts/setup-deps.sh` to check all of this. It prints one `pacman`
command.

## The build

```sh
./scripts/build-llama.sh
```

The script clones the pinned tag into `vendor/llama.cpp` and configures two
directories under it:

```
vendor/llama.cpp/          source checkout
vendor/llama.cpp/build/    build directory
vendor/llama.cpp/build/bin/llama-server
```

The CMake options are:

| Option | Value | Reason |
| --- | --- | --- |
| `CMAKE_BUILD_TYPE` | `Release` | Optimized code |
| `GGML_VULKAN` | `ON` | AMD GPU support without ROCm |
| `LLAMA_CURL` | `OFF` | No model URL download, fewer dependencies |
| `LLAMA_BUILD_TESTS` | `OFF` | Faster build |
| `LLAMA_BUILD_EXAMPLES` | `OFF` | Faster build |
| `LLAMA_BUILD_SERVER` | `ON` | The target we need |

The build runs `--target llama-server`, so it does not compile the other tools.

Set `JOBS` to limit parallelism, for example `JOBS=8 ./scripts/build-llama.sh`.
The default uses every core, which on 24 cores can use a lot of memory during
the shader compilation step.

`GGML_NATIVE` is left at its default of `ON`, so the CPU kernels target this
machine. Do not copy the binary to another machine.

## Updating the pin

Change `LLAMA_CPP_REF` in `config/models.env`, delete `vendor/llama.cpp`, and
run the build script again. Verify the new revision contains `--ple` and
`--lazy-mode` first, using the check described above. Without `--lazy-mode on`,
the ngram shard must stay resident in memory, which does not fit here.

## Prebuilt alternative

llama.cpp publishes container images, including
`ghcr.io/ggml-org/llama.cpp:server-vulkan`. The docker daemon is installed on
this machine but is not running, and starting it needs sudo. The native build
avoids that dependency and gives direct access to the model directory for
`mmap`.
