#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Qwen4 GB10 contributors
"""convert_langfix.py SRC.pt OUT.nlfx - write a language-correction table file
(source: see NOTICE) in the flat format that ninfer::ops::load_langfix reads.

The penalty matrix A [vocabulary, languages] depends only on each token's script class, so it is
stored as its unique rows U [classes, languages] plus one class byte per token.

Layout (little endian): "NLFX", u32 version=1, hidden, languages, classes, vocabulary, flags
(bit 0: confidence gate), f32 beta, gate_t0, gate_t1, gate_rho, then f32 D [languages, hidden],
f32 b [languages], f32 U [classes, languages], u8 class [vocabulary].
"""
import struct
import sys

import torch

src, out = sys.argv[1], sys.argv[2]
# weights_only: the file holds tensors and plain numbers only, never code.
t = dict(torch.load(src, map_location="cpu", weights_only=True))
D = t["D"].float().contiguous()
b = t["b"].float().contiguous()
A = t["A"].float()
langs, hidden = D.shape
vocab = A.shape[0]
assert A.shape[1] == langs and b.shape == (langs,), (A.shape, b.shape)
U, inv = torch.unique(A, dim=0, return_inverse=True)
assert U.shape[0] <= 32 and langs <= 32, (U.shape, langs)
assert torch.equal(U[inv], A), "class rows do not reproduce A"
gate = "gate_t0" in t
flags = 1 if gate else 0
t0, t1, rho = (float(t["gate_t0"]), float(t["gate_t1"]), float(t["gate_rho"])) if gate else (0.0, 1.0, 0.0)
beta = float(t["beta"])
with open(out, "wb") as f:
    f.write(b"NLFX" + struct.pack("<6I4f", 1, hidden, langs, U.shape[0], vocab, flags, beta, t0, t1, rho))
    f.write(D.numpy().astype("<f4").tobytes())
    f.write(b.numpy().astype("<f4").tobytes())
    f.write(U.contiguous().numpy().astype("<f4").tobytes())
    f.write(inv.to(torch.uint8).numpy().tobytes())
print(f"{out}: hidden {hidden}, {langs} languages {t.get('langs')}, {U.shape[0]} classes, vocabulary {vocab}, "
      f"beta {beta}, gate {(t0, t1, rho) if gate else None}")
