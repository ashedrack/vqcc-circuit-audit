# Copyright 2026 Syed Asad Ali. Apache-2.0.
# Credits: Syed Asad Ali with a team of AI agents (GPT-6 Astra Pro, Gemini 4 Argon, Fable 5.2, Mythos 5.2, Opus 5.5).
"""Exact d(error_1^2) of single-bit XOR flips on the one-body cache rows 16e+l (e 0..4, l 0..3), columns 15..74.
Bit 6 flips also flip bit 7 (helper bit7^bit6 kept). Codes are ignored here (census only).
usage: ob_costs.py TABLE.npz"""
import sys, numpy as np
from pathlib import Path
from scipy.optimize import linear_sum_assignment
sys.path.insert(0, str(Path(__file__).resolve().parent))
from fastchem import Ref, Model, decode, N
from core2 import D35

edges = np.load(D35)['tree_edges']
s = np.load(sys.argv[1]); W = s['words'].astype(np.int64); w = s['w']; H2 = s['H2']
ref = Ref(); m = Model(ref); m.set_vectors(decode(W, edges)); e = m.metrics(w, H2)
Woff = H2 - w.sum(1); coef = np.einsum('rbc,rc->rb', w, Woff).reshape(-1)
h1p = ref.h1_base - (m.U.T * coef) @ m.U
lam, phi = np.linalg.eigh(h1p)
V1 = decode(W[:N], edges)
ov = np.abs(V1 @ phi); qi, ii = linear_sum_assignment(-ov)
perm = np.empty(N, dtype=int); perm[qi] = ii
ml = lam[perm]
R1 = (V1.T * ml) @ V1 - h1p
print(f'error_1 {np.sqrt(np.sum(R1*R1))*1e3:.4f} mHa, metrics {e["error_1"]*1e3:.4f}; slack to 19.999: '
      f'{(19.999**2 - np.sum(R1*R1)*1e6):.2f} mHa^2', flush=True)
rows = [16 * e_ + l for e_ in range(5) for l in range(4)]
C = np.zeros((len(rows), 75, 7))
for ri, a in enumerate(rows):
    v = V1[a]; qo = v @ R1 @ v
    for b in range(7):
        X = np.repeat(W[a][None, :], 75, axis=0)
        x = np.arange(75)
        X[x, x] ^= (1 << b) | (128 if b == 6 else 0)
        Vn = decode(X, edges)
        qn = np.einsum('ip,pq,iq->i', Vn, R1, Vn)
        C[ri, :, b] = (2 * ml[a] * (qn - qo) + ml[a] ** 2 * (2 - 2 * (Vn @ v) ** 2)) * 1e6
np.save(Path(sys.argv[1]).with_suffix('').as_posix().replace('/work/', '/work/') + '_obcost.npy', C)
for b in range(7):
    c = C[:, 15:, b]
    print(f'bit {b}: min {c.min():9.3f} p10 {np.percentile(c,10):9.3f} median {np.median(c):9.3f} mHa^2; '
          f'share < 1: {(c < 1).mean():.3f}', flush=True)
for e_ in range(5):
    c = C[4 * e_:4 * e_ + 4, 15:, :]
    print(f'block {e_}: median per bit', np.round(np.median(c, axis=(0, 1)), 2).tolist(), 'ml', np.round(ml[16*e_:16*e_+4], 4).tolist())
