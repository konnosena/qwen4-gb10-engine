#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Qwen4 GB10 contributors
"""revocab_artifact.py --src A.ninfer --ids ids.i32 --out B.ninfer
Copy a Qwen4 .ninfer artifact and replace its full-vocabulary proposal head (proposal/head, q4_g64_fp16
row_split_k128_v1) by the rows of the given token ids (exact bytes, no re-quantization), add proposal/token_ids
(int32) and declare text.proposal = {domain: indexed, rows: N}. Every other object is copied byte for byte.
Needs PYTHONPATH=<repository root> (stdlib only)."""
import argparse, array, time

from tools.artifact.reader import Artifact
from tools.artifact.writer import ArtifactWriter
from tools.artifact.schema import TensorSpec, ResourceSpec, TensorObject
from tools.artifact.layouts import row_split_geometry

ap = argparse.ArgumentParser()
ap.add_argument("--src", required=True)
ap.add_argument("--ids", required=True)
ap.add_argument("--out", required=True)
a = ap.parse_args()
t0 = time.time()
ids = array.array("i"); ids.frombytes(open(a.ids, "rb").read())
rows = len(ids)
assert rows % 128 == 0 and len(set(ids)) == rows and min(ids) >= 0, "ids must be unique, rows % 128 == 0"
art = Artifact(a.src)
d = art.directory
comp = {k: dict(v) if isinstance(v, dict) else v for k, v in d.components.items()}
if comp["text"].get("proposal", {}).get("domain") != "full":
    raise SystemExit("source proposal head is not full-vocabulary")
head_id = d.bindings["proposal/head"]["object"]
assert sum(1 for b in d.bindings.values() if b.get("object") == head_id) == 1
src = art.object(head_id)
assert isinstance(src, TensorObject) and src.format == "q4_g64_fp16" and src.layout == "row_split_k128_v1"
n, k = src.shape
assert max(ids) < n
gs, gd = row_split_geometry(src.format, (n, k)), row_split_geometry(src.format, (rows, k))
assert gs.high_bytes == 0 and gs.payload_bytes == src.bytes
payload = art.read_object(head_id)
out = bytearray(gd.payload_bytes)
B, S = gs.base_row_bytes, gs.scale_row_bytes
for j, t in enumerate(ids):
    out[gd.base_offset + j * B: gd.base_offset + (j + 1) * B] = payload[gs.base_offset + t * B: gs.base_offset + (t + 1) * B]
    out[gd.scale_offset + j * S: gd.scale_offset + (j + 1) * S] = payload[gs.scale_offset + t * S: gs.scale_offset + (t + 1) * S]
del payload
tok_id = "weight/%06d" % (1 + max(int(o.id.split("/")[1]) for o in art.objects if o.id.startswith("weight/")))
specs = []
for o in art.objects:
    if isinstance(o, TensorObject):
        shape = (rows, k) if o.id == head_id else o.shape
        specs.append(TensorSpec(o.id, shape, o.format, o.layout, o.layout_parameters))
    else:
        specs.append(ResourceSpec(o.id, o.bytes, o.encoding))
specs.append(TensorSpec(tok_id, (rows,), "int32", "contiguous_le_v1"))
bindings = dict(d.bindings)
bindings["proposal/token_ids"] = {"object": tok_id}
comp["text"]["proposal"] = {"domain": "indexed", "rows": rows}
prov = dict(d.provenance)
prov["proposal_revocab"] = {"source_rows": n, "rows": rows, "ids": a.ids}
w = ArtifactWriter(a.out, specs, components=comp, bindings=bindings, uses=list(d.uses), metadata=dict(d.metadata),
                   provenance=prov)
try:
    for o in art.objects:
        if o.id == head_id:
            w.write_object(o.id, bytes(out))
        else:
            w.write_object(o.id, art.iter_object(o.id))
    w.write_object(tok_id, ids.tobytes())
    w.finish()
except BaseException:
    w.abort()
    raise
print(f"wrote {a.out}: proposal rows {rows} (head {gd.payload_bytes} B, was {gs.payload_bytes} B) in {time.time()-t0:.0f}s")
