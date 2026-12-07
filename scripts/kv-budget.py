#!/usr/bin/env python3
"""Report the memory budget for a GGUF model and a KV cache context size.

The script reads only the GGUF metadata block and tensor table at the start of
the file. It does not load the weights, so it runs in a moment even on a 40 GiB
file. You can point it at a partially downloaded file.

Usage:
    kv-budget.py --model FILE --ctx 1048576 --cache-type q4_0 [--json]

Only some layers keep a KV cache. A hybrid model runs linear-attention layers,
which hold a fixed state, next to full-attention layers, which hold a growing
KV cache. The script finds the KV-bearing layers from the metadata instead of
assuming that every layer has one.
"""

import argparse
import json
import struct
import sys

# Bytes per stored element for each llama.cpp KV cache type.
# Quantised types store a block of values with a small header, so the value is
# a fraction: q4_0 stores 32 values in 18 bytes.
BYTES_PER_ELEMENT = {
    "f32": 4.0,
    "f16": 2.0,
    "bf16": 2.0,
    "q8_0": 34 / 32,
    "q5_1": 24 / 32,
    "q5_0": 22 / 32,
    "q4_1": 20 / 32,
    "q4_0": 18 / 32,
    "iq4_nl": 18 / 32,
}

# GGUF metadata value type ids.
# https://github.com/ggml-org/ggml/blob/master/docs/gguf.md
SCALAR_FORMATS = {
    0: "<B",   # uint8
    1: "<b",   # int8
    2: "<H",   # uint16
    3: "<h",   # int16
    4: "<I",   # uint32
    5: "<i",   # int32
    6: "<f",   # float32
    7: "<?",   # bool
    10: "<Q",  # uint64
    11: "<q",  # int64
    12: "<d",  # float64
}
TYPE_STRING = 8
TYPE_ARRAY = 9

# Arrays longer than this are skipped with a seek instead of being read into
# memory. The tokenizer arrays run to hundreds of thousands of entries and are
# not needed here.
MAX_MATERIALIZED_ARRAY = 65536


class Reader:
    """Read GGUF values, and skip values that are not needed."""

    def __init__(self, handle):
        self.handle = handle

    def read(self, size):
        data = self.handle.read(size)
        if len(data) != size:
            raise ValueError(
                "unexpected end of file. A partial download cannot be read "
                "past the metadata block."
            )
        return data

    def skip(self, size):
        if size < 0:
            raise ValueError("invalid length in metadata")
        self.handle.seek(size, 1)

    def scalar(self, type_id):
        fmt = SCALAR_FORMATS[type_id]
        value = struct.unpack(fmt, self.read(struct.calcsize(fmt)))[0]
        return bool(value) if type_id == 7 else value

    def string(self):
        length = struct.unpack("<Q", self.read(8))[0]
        return self.read(length).decode("utf-8", errors="replace")

    def value(self, type_id):
        if type_id in SCALAR_FORMATS:
            return self.scalar(type_id)
        if type_id == TYPE_STRING:
            return self.string()
        if type_id == TYPE_ARRAY:
            return self.array()
        raise ValueError(f"unknown metadata type {type_id}")

    def array(self):
        item_type = struct.unpack("<I", self.read(4))[0]
        count = struct.unpack("<Q", self.read(8))[0]

        # Every element must exist in the file, so reject an absurd count
        # before it turns into a huge seek or allocation.
        if count > 1 << 32:
            raise ValueError(f"implausible array length {count}")

        if item_type in SCALAR_FORMATS:
            size = struct.calcsize(SCALAR_FORMATS[item_type])
            if count <= MAX_MATERIALIZED_ARRAY:
                return [self.scalar(item_type) for _ in range(count)]
            self.skip(size * count)
            return None

        if item_type == TYPE_STRING:
            # String arrays are variable length, so walk the length prefixes.
            for _ in range(count):
                self.skip(struct.unpack("<Q", self.read(8))[0])
            return None

        raise ValueError(f"nested arrays are not part of GGUF (item type {item_type})")


def read_metadata(path):
    """Return the metadata mapping and the size of the tensor data."""
    with open(path, "rb") as handle:
        reader = Reader(handle)
        if reader.read(4) != b"GGUF":
            raise ValueError(f"{path} is not a GGUF file")

        version = struct.unpack("<I", reader.read(4))[0]
        if version < 2:
            raise ValueError(f"GGUF version {version} is not supported")

        n_tensors = struct.unpack("<Q", reader.read(8))[0]
        n_kv = struct.unpack("<Q", reader.read(8))[0]

        meta = {}
        for _ in range(n_kv):
            key = reader.string()
            meta[key] = reader.value(struct.unpack("<I", reader.read(4))[0])

        tensor_bytes = 0
        for _ in range(n_tensors):
            reader.string()
            n_dims = struct.unpack("<I", reader.read(4))[0]
            reader.skip(8 * n_dims)
            reader.skip(4)  # element type
            offset = struct.unpack("<Q", reader.read(8))[0]
            tensor_bytes = max(tensor_bytes, offset)

    return meta, tensor_bytes


def get(meta, *keys):
    for key in keys:
        if key in meta:
            return meta[key]
    return None


def kv_bearing_layers(meta, prefix, n_layer):
    """Return the layer indices that keep a growing KV cache.

    Hybrid models mark the linear-attention layers in one of two ways:
    a boolean array of recurrent layers, or a per-layer compression ratio where
    0 means a recurrent layer. Prefer the explicit markers and fall back to
    every layer.
    """
    compress = get(meta, f"{prefix}attention.compress_ratios")
    if isinstance(compress, list) and compress:
        return [i for i, ratio in enumerate(compress) if ratio]

    recurrent = get(meta, f"{prefix}attention.recurrent_layers")
    if isinstance(recurrent, list) and recurrent:
        return [i for i, is_recurrent in enumerate(recurrent) if not is_recurrent]

    return list(range(n_layer or 0))


def analyse(meta, ctx, cache_type):
    bytes_per_element = BYTES_PER_ELEMENT[cache_type]

    arch = meta.get("general.architecture", "unknown")
    prefix = f"{arch}."

    n_layer = get(meta, f"{prefix}block_count", "general.block_count")
    n_head = get(meta, f"{prefix}attention.head_count")
    head_count_kv = get(meta, f"{prefix}attention.head_count_kv")
    key_length = get(meta, f"{prefix}attention.key_length")
    value_length = get(meta, f"{prefix}attention.value_length")
    n_embd = get(meta, f"{prefix}embedding_length")

    kv_layers = kv_bearing_layers(meta, prefix, n_layer)

    # head_count_kv is a single number for most models and a per-layer array for
    # some. Build a lookup that works for both.
    def heads_at(index):
        if isinstance(head_count_kv, list):
            return head_count_kv[index] if index < len(head_count_kv) else 0
        return head_count_kv

    if key_length is None and n_embd and n_head:
        key_length = n_embd // n_head
    if value_length is None:
        value_length = key_length

    result = {
        "architecture": arch,
        "layers": n_layer,
        "kv_layers": len(kv_layers),
        "kv_layer_indices": kv_layers,
        "kv_heads": head_count_kv,
        "key_length": key_length,
        "value_length": value_length,
        "experts": get(meta, f"{prefix}expert_count"),
        "context_length": get(meta, f"{prefix}context_length"),
        "split_count": meta.get("split.count"),
        "mtp_layers": get(meta, f"{prefix}nextn_predict_layers") or 0,
        "cache_type": cache_type,
        "ctx": ctx,
        "kv_bytes": None,
        "kv_bytes_per_token": None,
    }

    if not kv_layers or not key_length:
        return result

    def bytes_per_token(layers):
        elements = sum(
            (heads_at(i) or 0) * (key_length + value_length) for i in layers
        )
        return elements * bytes_per_element

    # The MTP layer is loaded only for speculative decoding. It is the last
    # block, so it is every index at or above block_count - mtp_layers.
    mtp = result["mtp_layers"]
    if mtp and n_layer:
        main_layers = [i for i in kv_layers if i < n_layer - mtp]
    else:
        main_layers = kv_layers

    per_token = bytes_per_token(main_layers)
    result["kv_bytes_per_token"] = round(per_token, 1)
    result["kv_bytes"] = int(per_token * ctx)

    if mtp and len(main_layers) != len(kv_layers):
        total = bytes_per_token(kv_layers)
        result["kv_bytes_with_mtp"] = int(total * ctx)

    return result


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--model", required=True, help="path to a GGUF file")
    parser.add_argument("--ctx", type=int, default=0, help="context size in tokens")
    parser.add_argument("--cache-type", default="q4_0", help="KV cache type (q4_0, f16, ...)")
    parser.add_argument("--json", action="store_true", help="print JSON instead of a report")
    args = parser.parse_args()

    if args.cache_type not in BYTES_PER_ELEMENT:
        sys.exit(
            f"error: unknown cache type '{args.cache_type}'. "
            f"Known: {', '.join(sorted(BYTES_PER_ELEMENT))}"
        )

    try:
        meta, tensor_bytes = read_metadata(args.model)
    except (OSError, ValueError) as exc:
        sys.exit(f"error: {exc}")

    result = analyse(meta, args.ctx, args.cache_type)
    result["weights_bytes"] = tensor_bytes

    if args.json:
        print(json.dumps(result, indent=2))
        return

    def gib(value):
        return f"{value / 1024 ** 3:.2f} GiB"

    layers = result["kv_layer_indices"]
    shown = ", ".join(str(i) for i in layers[:12])
    if len(layers) > 12:
        shown += ", ..."

    print(f"model            {args.model}")
    print(f"architecture     {result['architecture']}")
    print(f"layers           {result['layers']} blocks"
          + (f" ({result['mtp_layers']} of them MTP)" if result["mtp_layers"] else ""))
    print(f"KV layers        {result['kv_layers']} of {result['layers']} (layers {shown})")
    print(f"KV heads         {result['kv_heads']}")
    print(f"key/value dim    {result['key_length']} / {result['value_length']}")
    print(f"experts          {result['experts'] if result['experts'] else 'not an MoE model'}")
    print(f"max context      {result['context_length'] or 'not declared'}")
    if result["split_count"]:
        print(f"split count      {result['split_count']} (shard 1 of {result['split_count']})")
    print(f"weights          {gib(tensor_bytes)} of tensor data")

    if result["kv_bytes"] is None:
        print("KV cache         not computed (missing metadata, or --ctx was not given)")
        return

    print(f"KV cache         {gib(result['kv_bytes'])} "
          f"for {args.ctx} tokens at {args.cache_type}")
    print(f"                 {result['kv_bytes_per_token']:.0f} bytes per token")
    if "kv_bytes_with_mtp" in result:
        print(f"                 {gib(result['kv_bytes_with_mtp'])} if the MTP layer "
              f"is also loaded for speculative decoding")


if __name__ == "__main__":
    main()
