# Hardware and memory budget

Every number on this page comes from a command on this machine. The date of
the audit is 2026-12-07.

## Summary

| Item | Value |
| --- | --- |
| Host | `aegisfortia` |
| OS | CachyOS, rolling, kernel 7.3.4-1-cachyos |
| CPU | Intel Core Ultra 7 270K Plus, 24 cores, 24 threads |
| RAM | 30 GiB, about 24.8 GiB available |
| Swap | zram, 30.8 GiB |
| GPU | AMD Radeon RX 9060 XT, 15.92 GiB VRAM |
| GPU driver | `amdgpu` with RADV, Vulkan 1.4.363 |
| Second GPU | Intel Arrow Lake-S integrated graphics, `i915` |
| Free disk on `/` | 390 GiB |
| CUDA | absent |
| ROCm | absent |
| Vulkan device 0 | `AMD Radeon RX 9060 XT (RADV GFX1200)`, 16304 MiB |
| Vulkan device 1 | `Intel(R) Graphics (ARL)`, 23638 MiB |

## CPU

`lscpu` reports 24 cores, one thread per core, and a maximum clock of 5600 MHz.

The instruction set flags include `avx2`, `fma`, `avx_vnni`, `sha_ni`, `gfni`
and `vaes`. The flags do not include `avx512f`.

llama.cpp builds with `GGML_NATIVE=ON` by default, so the build targets this
CPU. Expect AVX2 and AVX-VNNI kernels. Do not copy the binary to a machine
without those instructions.

The MoE expert weights run on this CPU because of `--n-cpu-moe 40`. Generation
speed will therefore depend on memory bandwidth and core count more than on
the GPU.

## Memory

`free -h` reports 30 GiB total and about 24.8 GiB available. The swap is a
zram device of 30.8 GiB, which compresses pages in RAM instead of writing to
disk.

The command uses `--load-mode mmap` and reads large tensors on demand because
of `--lazy-mode on`. Under that mode the kernel can drop model pages and read
them again from disk. zram helps when the working set exceeds RAM, but it
costs CPU time for compression.

The command does not use `--load-mode mlock`, so model pages can be evicted.
This is deliberate: the model plus the per-layer embedding shard does not fit
in 30 GiB.

## GPU

The discrete card is an AMD Radeon RX 9060 XT at PCI `04:00.0`, driver
`amdgpu`. Kernel reports 17095983104 bytes of VRAM, which is 15.92 GiB.

`vulkaninfo` lists two devices:

```
AMD Radeon RX 9060 XT (RADV GFX1200)
Intel(R) Graphics (ARL)
```

The launch command uses `-ngl 99`, which asks for all layers on the GPU.
llama.cpp picks `Vulkan0`, which is the AMD card, so no device flag is needed.
The built `llama-server --list-devices` reports:

```
Vulkan0: AMD Radeon RX 9060 XT (RADV GFX1200) (16304 MiB, 14861 MiB free)
Vulkan1: Intel(R) Graphics (ARL) (23638 MiB, 21274 MiB free)
```

If a future driver change reorders that list, see
[troubleshooting.md](troubleshooting.md) for `--device`.

There is no ROCm and no CUDA, so the Vulkan backend is the only GPU path.
`vulkan-radeon` and `vulkan-intel` are installed, and `glslc` from `shaderc` is
present for the build.

## Memory budget for 1M tokens

The KV cache size follows this formula:

```
KV bytes = ctx * kv_layers * kv_heads * (key_length + value_length) * bytes_per_element
```

`bytes_per_element` for `q4_0` is 18/32, or 0.5625 bytes, because each block of
32 values carries a scale and a minimum.

The real metadata of this model, read from the downloaded shard 1, gives these
values:

| Field | Value |
| --- | --- |
| `qwen4exp.block_count` | 41, which is 40 layers plus 1 MTP layer |
| `qwen4exp.attention.head_count` | 16 |
| `qwen4exp.attention.head_count_kv` | 2 |
| `qwen4exp.attention.key_length` | 256 |
| `qwen4exp.attention.value_length` | 256 |
| `qwen4exp.context_length` | 1048576 |
| `qwen4exp.attention.compress_ratios` | 0 for 30 layers, 4 for 11 |
| `qwen4exp.attention.recurrent_layers` | true for the 30 linear-attention layers |

Only the layers with a non-zero compression ratio keep a growing KV cache. They
are layers 3, 7, 11, 15, 19, 23, 27, 31, 35 and 39, which is 10 of the 40
model layers. The other 30 layers are Gated DeltaNet linear attention, which
holds a fixed state instead.

That gives 5760 bytes per token, and these totals:

| Context | KV cache at `q4_0` |
| --- | --- |
| 32768 | 0.18 GiB |
| 131072 | 0.70 GiB |
| 262144 | 1.41 GiB |
| 1048576 | 5.62 GiB |
| 1048576, MTP layer also loaded | 6.19 GiB |

At `f16` the same 1M context needs 20.00 GiB, which does not fit next to the
weights on this card. That is why the launch command quantizes the cache.

A speculative decoding draft adds a second KV cache at the same context size.
The DFlash2 draft has 5 layers, 2 KV heads and head dimensions of 128, which is
5120 bytes per token: 1.37 GiB at 262144 and 5.4 GiB at 1048576. The MTP layer
is cheaper because it lives inside the weights file and adds only its own layer.

## Where the memory goes

The weights are 14.46 GiB of tensor data, but not all of it goes to VRAM.

This table comes from the tensor offsets in shard 1, so the sizes are measured
rather than estimated.

| Group | Size | Goes to |
| --- | --- | --- |
| Routed experts, `ffn_*_exps` | 11.70 GiB | system RAM, because of `--n-cpu-moe 40` |
| Attention and SSM projections | 0.97 GiB | VRAM |
| Token embedding | 0.95 GiB | system RAM, as an input layer |
| Other, including MTP and output head | 0.69 GiB | VRAM |
| Shared experts | 0.13 GiB | VRAM |
| Sparse-attention indexer | 0.03 GiB | VRAM |

The VRAM total is therefore about 1.82 GiB of weights plus the 5.62 GiB KV
cache. Measured while the server was running, the card held 10.99 GiB of
15.92 GiB. The difference from 7.4 GiB is the Vulkan compute and graph buffers
for `-b 2048`, which the estimate above does not count.

VRAM is therefore not the binding constraint. System RAM is. The measured
resident memory of the server process was 14.82 GiB. The expert weights need
about 11.7 GiB of that resident, and the 38.15 GiB n-gram table is
memory-mapped with `--lazy-mode on`, so only the rows a token needs are read
and the rest stays in the page cache.

That plan fits in 30 GiB with zram as a cushion, but with little room. If the
machine thrashes, the first thing to try is the Q8_0 n-gram table at 20.27 GiB.
See [models.md](models.md).

About 5.3 GiB of VRAM stays unused at the original settings, and that space is
now taken by the MoE expert cache, and the rest of the gain came from widening
the micro-batch. `--moe-cache-mib 2200` raised decode from 16.9 to 31.2 tokens
per second, and `-ub 1024` raised prefill from 88 to 549. A real Pi run peaked
at about 14.7 GiB, leaving 1.2 GiB of headroom. Pinning whole layers instead reached
only 20.1 tokens per second. The measurements are in [tuning.md](tuning.md), and
the prefill and decode figures are in [throughput.md](throughput.md).

## Disk

The root filesystem has 390 GiB available. The model files need roughly 15 GiB
for a 35B model at IQ3_XXS, plus the ngram shard and the projector.

The build needs about 3 GiB in `vendor/` for sources and objects.

Both fit. No cleanup is required.
