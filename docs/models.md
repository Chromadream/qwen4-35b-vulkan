# Model files

The launch command needs four files. Two come from
[`ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF`](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF),
the multimodal projector comes from
[`unsloth/Qwen4-35B-A3B-GGUF`](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF),
and the speculative decoding draft comes from
[`foobarbif/Qwen4-35B-A3B-DFlash2-GGUF`](https://huggingface.co/foobarbif/Qwen4-35B-A3B-DFlash2-GGUF).
Every repository is public and the license is Apache 2.0.

## What the model is

Qwen4-35B-A3B is a sparse mixture-of-experts model with 35B parameters and 3B
active per token. The model card lists these properties.

| Property | Value |
| --- | --- |
| Layers | 40, plus 1 MTP layer in the same file |
| Attention | 30 Gated DeltaNet linear attention layers and 10 Qwen Sparse Attention layers, in a repeating pattern of three linear to one sparse |
| Experts | 256 routed per layer, 8 active per token, plus one shared expert |
| Context | 1M tokens |
| Token embedding | BF16, 248320 by 2048, 1.02 GB |
| N-gram table | 20.5B parameters, 160003584 by 128 |
| MTP layer | 0.49 GB, used only for speculative decoding |

The hybrid attention matters for memory. llama.cpp classifies the `qwen4exp`
architecture as hybrid (`llm_arch_is_hybrid` in `src/llama-arch.cpp`), and only
the 10 sparse-attention layers keep a KV cache. See
[hardware.md](hardware.md) for the KV cache arithmetic.

## The files

| Repository path | Repo | Size | Role |
| --- | --- | --- | --- |
| `Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf` | ISTA-DASLab | 14.47 GiB | Shard 1, the model weights |
| `ngram/Qwen4-35B-A3B-ngram-BF16.gguf` | ISTA-DASLab | 38.15 GiB | Shard 2, the n-gram table |
| `mmproj-F16.gguf` | unsloth | 0.84 GiB | Multimodal projector |
| `dflash2-Qwen4-35B-A3B-Q8_0.gguf` | foobarbif | 0.40 GiB | DFlash2 draft for speculative decoding |

Total download is about 54 GiB. `df -h /` showed 390 GiB free at audit time, so
the download and the build fit without cleanup.

The ISTA repository stores only shard 1 of each build. There is no
`-00002-of-00002.gguf` file to download. The n-gram table is that file, and the
repository keeps it in `ngram/` because every build shares the same table.

The ISTA repository also carries its own projector,
`mmproj-Qwen4-35B-A3B-BF16.gguf`, at 902,822,048 bytes. This project uses
`mmproj-F16.gguf` from the unsloth repository at 899,283,200 bytes, as
requested. The two are different files. The unsloth `mmproj-BF16.gguf` at
902,822,144 bytes is byte-for-byte the same size as the ISTA one apart from 96
bytes of metadata.

All three are 16-bit projectors, and `--no-mmproj-offload` keeps whichever one
you use on the CPU.

## The DFlash2 draft

The draft is not part of the model. It is a 395M-parameter block-diffusion model
trained against Qwen4-35B-A3B, published by `RadixArk` as safetensors and
converted to GGUF by the `foobarbif` repository. Its metadata says what it is:

| Key | Value |
| --- | --- |
| `general.architecture` | `dflash` |
| `dflash.block_size` | 8, one anchor token plus 7 proposals |
| `dflash.block_count` | 5 causal GQA layers |
| `dflash.target_layers` | `[20, 24, 28, 32, 36]` |
| `dflash.attention.sliding_window` | 2048 |
| `dflash.selector_rank`, `dflash.selector_top_k` | 256, 16, which make it DFlash2 rather than DFlash |

The five target layers are the ones whose hidden states the draft reads. That is
why the draft has to be trained per target model and cannot be swapped for a
draft built for another one.

The repository holds three conversions. Q8_0 is the default and the size in the
table above; BF16 is 801,484,832 bytes and measured the same acceptance as Q8_0
to five decimal places on the same prompt, so the smaller file is the one to
keep. There is also a Q4_K_M at 240 MB.

## How the draft loads

`-md` loads it as a second model, and `--spec-type draft-dflash2` picks the
implementation. The draft gets its own context at the target's context size, so
it allocates its own KV cache: 5120 bytes per token, which is 1.37 GiB at
262144.

The MTP layer inside shard 1 is the alternative and needs no extra file.
`--spec-type draft-mtp` uses it. `config/models.env` defaults to MTP because it
accepts twice as much of what it proposes on prose. See [tuning.md](tuning.md).

## The projector

The unsloth repository holds three projectors. The launch command uses
`mmproj-F16.gguf`.

| File | Size |
| --- | --- |
| `mmproj-F16.gguf` | 899,283,200 bytes, 0.84 GiB |
| `mmproj-BF16.gguf` | 902,822,144 bytes, 0.84 GiB |
| `mmproj-F32.gguf` | 1,786,304,768 bytes, 1.66 GiB |

To use a different one, change `FILE_MMPROJ` in `config/models.env`. The two
16-bit options differ in size by less than one percent. Full precision F32
doubles the size and gains little for a projector that runs on the CPU, because
`--no-mmproj-offload` is set.

## How shard 2 is loaded

The model card gives two routes. Both work.

The first route renames the table, which is what the model card shows for
`llama-cli`:

```sh
ln -s ngram/Qwen4-35B-A3B-ngram-BF16.gguf \
      Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00002-of-00002.gguf
```

llama.cpp then finds the table from the `-00001-of-00002` suffix on shard 1.

The second route passes the table explicitly with `--ple`, which the model card
also documents. The launch command in this project uses this route:

```sh
--ple ngram/Qwen4-35B-A3B-ngram-BF16.gguf
```

In llama.cpp `v1.1.1`, `--ple` is an alias for `--shard`, the flag that loads
extra GGUF shards of the model. So both routes do the same thing. The `--ple`
route avoids the rename, which is why `config/models.env` points at
`ngram/Qwen4-35B-A3B-ngram-BF16.gguf` directly.

## Where the tables live in memory

The model card states that llama.cpp keeps both lookup tables in system memory,
not in VRAM, whatever `-ngl` is set to. This affects the memory plan.

The n-gram table is 38.15 GiB at BF16, which is larger than the 30 GiB of RAM
on this machine. That is why the launch command uses `--load-mode mmap` with
`--lazy-mode on`: the table is memory-mapped and its rows are read on demand.

The host-side prompt cache is left disabled with `--cache-ram 0`, which costs
nothing measurable: with a single slot the slot keeps its own state, so later
turns still reuse the prefix. See [throughput.md](throughput.md).

## The smaller n-gram table

The repository also holds `ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf` at 20.27 GiB,
about 18 GiB smaller.

The model card reports that this table is read with one lookup per token from
system memory, so its type changes neither VRAM use nor speed. The card also
states that the Q8_0 table has not been benchmarked, and that every published
result used the BF16 table.

To switch, change `FILE_NGRAM` in `config/models.env` to
`ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf`. Nothing else changes.

This is worth trying if the BF16 table thrashes against 30 GiB of RAM. See
[troubleshooting.md](troubleshooting.md).

## Other builds in the repository

The same repository holds three other quantizations of the same model. They
share the same n-gram table and the same projector.

| Build | bpw | On GPU | File size | Task average vs base |
| --- | --- | --- | --- | --- |
| `IQ2_S` | 2.75 | 11.88 GB | 13.39 GB | 95.3% |
| `Q2_K_XL` | 3.00 | 12.96 GB | 14.46 GB | 96.0% |
| `IQ3_XXS` | 3.25 | 14.03 GB | 15.54 GB | 100.2% |
| `IQ3_S` | 3.50 | 15.11 GB | 16.61 GB | 98.4% |

The launch command uses `IQ3_XXS`. To try another build, change `FILE_WEIGHTS`
in `config/models.env`. Leave `FILE_NGRAM` alone, because one table serves every
build.

`On GPU` is the size llama.cpp places in VRAM with `-ngl 99`, which excludes the
token embedding and the MTP layer. The launch command also moves the expert
weights to system memory with `--n-cpu-moe 40`, so the real VRAM use is smaller
than this column.

## Downloading

```sh
./scripts/fetch-models.sh
```

The script reads `HF_REPO`, `HF_REPO_MMPROJ` and the three paths from
`config/models.env`. It downloads each file to the same relative path under
`models/`, so the n-gram table lands in `models/ngram/`.

The script asks the server for the expected size of each file and compares it
with what is on disk. That check matters for two reasons. A partial file starts
with the `GGUF` magic bytes, so the magic alone cannot tell a complete file from
an interrupted one. And a resumed download of a complete file wastes a request.
The script resumes a smaller file, deletes a file that is larger than the server
version, and skips a file whose size matches.

The model card shows the equivalent command with the `hf` CLI, which is not
installed here. The script uses `curl`, which is.

```sh
hf download ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF \
  --include "*IQ3_XXS*.gguf" "ngram/*BF16*" --local-dir .
hf download unsloth/Qwen4-35B-A3B-GGUF --include "mmproj-F16.gguf" --local-dir .
```

## After the download

`scripts/preflight.sh` checks that each file exists and starts with `GGUF`, then
computes the KV cache size from the real metadata. Run it before you start the
server.

The script checks the magic bytes, not the contents. A file that is complete but
corrupt needs a full re-download: delete it and run `scripts/fetch-models.sh`
again.

The repository publishes a checksum for each file through Git LFS. The full
SHA-256 of shard 1 at revision `main` is
`187f5736fdbb6e5a9446ac3b84f3f161a5c031fb29ebd0d413d62b7ed3d5457d` and the
size is 15537914144 bytes. Compare with `sha256sum` and `stat -c%s` if you want
to confirm the file.
