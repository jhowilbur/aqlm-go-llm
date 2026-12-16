#!/usr/bin/env python3
"""Download the AQLM 2x8 Llama 3.2 1B weights and tokenizer this engine needs.

No single-file copy of this model is published, so this script fetches the
per-tensor files from galqiwi/llama-3.2-1b-aqlm-pv-2x8-f32-int8-and-nf4-emb
(only the 370 tensors the Go code reads, ~1.3 GB) and merges them into one
model.safetensors. The tokenizer comes from unsloth/Llama-3.2-1B-Instruct,
an ungated copy of Meta's tokenizer.

Standard library only. Re-running resumes: finished pieces are skipped.

    python3 scripts/download_model.py               # -> ./models/llama-3.2-1b-aqlm
    python3 scripts/download_model.py --out DIR --keep-parts
"""
import argparse
import json
import os
import shutil
import struct
import sys
import urllib.request

WEIGHTS = "https://huggingface.co/galqiwi/llama-3.2-1b-aqlm-pv-2x8-f32-int8-and-nf4-emb/resolve/main/"
TOKENIZER = "https://huggingface.co/unsloth/Llama-3.2-1B-Instruct/resolve/main/"
NUM_LAYERS = 16
PROJECTIONS = ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj",
               "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"]


def tensor_names():
    names = ["model.embed_tokens.weight", "model.norm.weight"]
    for i in range(NUM_LAYERS):
        p = f"model.layers.{i}"
        names += [f"{p}.input_layernorm.weight", f"{p}.post_attention_layernorm.weight"]
        for proj in PROJECTIONS:
            names += [f"{p}.{proj}.{part}" for part in ("codebooks", "codes", "scales")]
    return names


def fetch(url, dest):
    if os.path.exists(dest) and os.path.getsize(dest) > 0:
        return
    tmp = dest + ".part"
    req = urllib.request.Request(url, headers={"User-Agent": "aqlm-go-llm-downloader"})
    with urllib.request.urlopen(req) as r, open(tmp, "wb") as f:
        shutil.copyfileobj(r, f, 1 << 20)
    os.replace(tmp, dest)


def read_single_tensor(path, name):
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(n))
        if name not in header:
            raise SystemExit(f"{path}: tensor {name} not found (has {list(header)})")
        meta = header[name]
        start, end = meta["data_offsets"]
        f.seek(8 + n + start)
        data = f.read(end - start)
    if len(data) != end - start:
        raise SystemExit(f"{path}: truncated, delete it and re-run")
    return meta, data


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", default=os.path.join("models", "llama-3.2-1b-aqlm"))
    ap.add_argument("--keep-parts", action="store_true", help="keep the per-tensor downloads after merging")
    args = ap.parse_args()

    out = args.out
    parts = os.path.join(out, "parts")
    os.makedirs(parts, exist_ok=True)

    for f in ["tokenizer.json", "config.json"]:
        print(f"fetching {f}")
        fetch(TOKENIZER + f, os.path.join(out, f))

    names = tensor_names()
    for i, name in enumerate(names, 1):
        fetch(WEIGHTS + name + ".safetensors", os.path.join(parts, name + ".safetensors"))
        print(f"\rweights {i}/{len(names)}", end="", flush=True)
    print()

    # First pass: header with offsets. Second pass: stream the data.
    header, offset = {}, 0
    for name in names:
        meta, data = read_single_tensor(os.path.join(parts, name + ".safetensors"), name)
        header[name] = {"dtype": meta["dtype"], "shape": meta["shape"],
                        "data_offsets": [offset, offset + len(data)]}
        offset += len(data)
    h = json.dumps(header, separators=(",", ":")).encode()
    h += b" " * ((8 - len(h) % 8) % 8)

    final = os.path.join(out, "model.safetensors")
    tmp = final + ".part"
    with open(tmp, "wb") as fo:
        fo.write(struct.pack("<Q", len(h)))
        fo.write(h)
        for name in names:
            fo.write(read_single_tensor(os.path.join(parts, name + ".safetensors"), name)[1])
    os.replace(tmp, final)
    print(f"wrote {final}: {len(names)} tensors, {offset / 1e9:.2f} GB")

    if not args.keep_parts:
        shutil.rmtree(parts)
    print("done. run: go run .")


if __name__ == "__main__":
    sys.exit(main())
