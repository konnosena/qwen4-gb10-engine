#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Qwen4 GB10 contributors
"""patch_dflash2.py - write a copy of a Qwen4 .ninfer artifact whose DFlash2 draft weights come from an
HF-layout safetensors file. Only the dflash2-owned physical objects are re-encoded
(q8_g32_fp16 row_split_k128_v1 with the converter's exact MSE quantizer, or bf16 contiguous); shared target
objects (token embedding, output head) are never touched. Needs PYTHONPATH=<repository root>.

  --verify          re-encode the given weights and compare against the source artifact's bytes (no output)
  --out PATH        copy SRC to PATH and overwrite the draft objects
  --keep REGEX      leave matching logical names untouched (e.g. 'candidate_selector/(pre|suc)')
"""
import argparse, json, os, re, shutil, sys, time

import torch
from safetensors.torch import load_file

from tools.artifact.reader import Artifact
from tools.artifact.schema import TensorObject
from tools.artifact.layouts import row_split_geometry
from tools.artifact.codecs.row_split import encode_row_split, dequantize_row_split
from tools.artifact.codecs.direct import encode_direct
from tools.convert.quantization.groupwise import quantize_matrix

ap = argparse.ArgumentParser()
ap.add_argument("--src", required=True)
ap.add_argument("--weights", required=True)
ap.add_argument("--out")
ap.add_argument("--verify", action="store_true")
ap.add_argument("--device", default="cuda")
ap.add_argument("--keep", default="")
a = ap.parse_args()


def hf_name(logical):
    """dflash2 logical parameter -> HF tensor name (inverse of tools/convert/dflash.py add_draft)."""
    n = logical[len("dflash2/"):]
    fixed = {"feature_projection": "fc.weight", "context_norm": "hidden_norm.weight", "final_norm": "norm.weight",
             "candidate_selector/hidden_projection": "candidate_selector.hidden_projection.weight",
             "candidate_selector/predecessor_codebook": "candidate_selector.predecessor_codebook",
             "candidate_selector/successor_codebook": "candidate_selector.successor_codebook"}
    if n in fixed:
        return fixed[n]
    m = re.fullmatch(r"layers/(\d+)/(.+)", n)
    if not m:
        return None
    i, rest = m.groups()
    table = {"input_norm": "input_layernorm.weight", "post_attention_norm": "post_attention_layernorm.weight",
             "attention/query": "self_attn.q_proj.weight", "attention/key": "self_attn.k_proj.weight",
             "attention/value": "self_attn.v_proj.weight", "attention/query_norm": "self_attn.q_norm.weight",
             "attention/key_norm": "self_attn.k_norm.weight", "attention/output": "self_attn.o_proj.weight",
             "mlp/gate": "mlp.gate_proj.weight", "mlp/up": "mlp.up_proj.weight", "mlp/down": "mlp.down_proj.weight",
             "attention_conv/base_kernel": "attention_conv.base_kernel",
             "attention_conv/kernel_projection": "attention_conv.kernel_projection.weight",
             "mlp_conv/base_kernel": "mlp_conv.base_kernel",
             "mlp_conv/kernel_projection": "mlp_conv.kernel_projection.weight"}
    if rest in ("attention/context_key", "attention/context_value"):
        return "SHARED"  # aliases of key/value
    return f"layers.{i}.{table[rest]}" if rest in table else None


W = load_file(a.weights)
art = Artifact(a.src)
objs = {o.id: o for o in art.objects}
bind = art.directory.bindings
keep = re.compile(a.keep) if a.keep else None

# physical object -> list of (row_begin_byte, hf tensor name)
plan = {}
for logical, b in bind.items():
    if not logical.startswith("dflash2/") or logical in ("dflash2/token_embedding", "dflash2/output_head"):
        continue
    name = hf_name(logical)
    if name == "SHARED":
        continue
    if name is None:
        raise SystemExit(f"unmapped draft parameter {logical}")
    if keep and keep.search(logical):
        continue
    if "object" in b:
        plan.setdefault(b["object"], []).append((0, name, logical))
    else:
        assert len(b["parts"]) == 1, logical
        p = b["parts"][0]
        plan.setdefault(p["object"], []).append((p["range"][0], name, logical))

print(f"{len(plan)} physical draft objects to encode", flush=True)
encoded = {}
t0 = time.time()
for oid, parts in sorted(plan.items()):
    o = objs[oid]
    assert isinstance(o, TensorObject)
    parts.sort()
    tensors = [W[name] for _, name, _ in parts]
    if o.format == "bf16":
        assert len(tensors) == 1 and tuple(tensors[0].shape) == tuple(o.shape), (oid, o.shape, tensors[0].shape)
        data = encode_direct(tensors[0].to(torch.bfloat16).contiguous(), "bf16")
    elif o.format == "q8_g32_fp16" and o.layout == "row_split_k128_v1":
        full = torch.cat([t.float() for t in tensors], 0) if len(tensors) > 1 else tensors[0].float()
        assert tuple(full.shape) == tuple(o.shape), (oid, o.shape, full.shape)
        g = row_split_geometry(o.format, o.shape)
        row = 0
        for (begin, name, logical), t in zip(parts, tensors):  # packing order must match byte ranges
            assert begin == row * g.base_row_bytes, (logical, begin, row)
            row += t.shape[0]
        q = quantize_matrix(full, o.format, device=a.device)
        data = encode_row_split(q.codes.cpu(), q.scales.cpu(), o.format, o.shape)
    else:
        raise SystemExit(f"unsupported draft storage {o.format}/{o.layout} for {oid}")
    assert len(data) == o.bytes, (oid, len(data), o.bytes)
    encoded[oid] = data
    if a.verify:
        orig = art.read_range(o.offset, o.bytes)
        same = orig == data
        diff = sum(x != y for x, y in zip(orig, data)) if not same and o.bytes < 3e7 else -1
        print(f"{oid} {o.format} {list(o.shape)} {[l for _, _, l in parts][0]} identical={same} diffbytes={diff}", flush=True)
print(f"encoded {len(encoded)} objects in {time.time()-t0:.0f}s", flush=True)

if a.out:
    if os.path.exists(a.out):
        raise SystemExit(f"{a.out} exists")
    tmp = a.out + ".tmp"
    print(f"copying {a.src} -> {tmp}", flush=True)
    shutil.copyfile(a.src, tmp)
    fd = os.open(tmp, os.O_WRONLY)
    for oid, data in encoded.items():
        os.pwrite(fd, data, art.payload_offset + objs[oid].offset)
    os.fsync(fd); os.close(fd)
    os.rename(tmp, a.out)
    with Artifact(a.out) as check:
        for oid, data in encoded.items():
            assert check.read_range(objs[oid].offset, objs[oid].bytes) == data
    print(f"wrote {a.out}", flush=True)
art.close()
