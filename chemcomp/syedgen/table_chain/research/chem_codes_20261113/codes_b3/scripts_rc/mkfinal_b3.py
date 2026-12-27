# Copyright 2026 Syed Asad Ali. Apache-2.0.
"""codes_b3 copy of mkfinal.py (one-body rows of batches 1-2 may change). Add tree_edges to a finished table and check the codes + gates with the official evaluate_words.
   mkfinal.py IN.npz OUT_FINAL.npz"""
import sys, json, numpy as np
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from fastchem import official, N
from parity_code import in_S, in_S2, parity_bit

import os as _os
FB = int(_os.environ.get('FB', '3'))      # first coded batch (3: D35 layout; 1: codes on batches 1-14)
D35 = '/Users/asad.ali/Quantum-Kaggle/research/chem_D35_check_20261112/x/package_D35/submission.npz'
z = np.load(D35); s = np.load(sys.argv[1])
W = s['words'].astype(np.int64); w = s['w']; H2 = s['H2']; edges = z['tree_edges']; B = z['angle_words'].astype(np.int64)
for b in range(FB, 15):
    assert in_S(parity_bit(W, b, 1) ^ parity_bit(W, 7, 1)) and in_S2(parity_bit(W, b, 2) ^ parity_bit(W, 7, 2)), b
assert (W[:, :5] == B[:, :5]).all() and (W[N:, :5 * FB] == B[N:, :5 * FB]).all(), "batch 0 or a two-body row of batches 1-2 changed"  # codes_b3: one-body rows of batches 1-2 may change (68-AND repairs)
from relations import anf, FREE
POP = np.array([bin(l).count('1') for l in range(16)])
msk = np.zeros((77, 16), bool); msk[:, POP >= 2] = True; msk &= ~FREE
for t in range(5 * FB, 75):   # bit 0 stays inside its code: affine in the low address bits per block
    assert anf(((W[:, t] & 1).astype(np.uint8))[:, None])[:, :, 0][msk].sum() == 0, ('lsb code', t)
assert ((((W >> 7) ^ (W >> 6)) & 1) == (((B >> 7) ^ (B >> 6)) & 1)).all(), 'helper changed'
o = official(W, w, H2, edges)
print(json.dumps({k: (float(v) if isinstance(v, (float, np.floating)) else v) for k, v in o.items()} if isinstance(o, dict) else str(o), default=str))
np.savez(sys.argv[2], words=W.astype(np.int64), w=w, H2=H2, tree_edges=edges)
print('saved', sys.argv[2], 'changed batches', sorted({int(t) // 5 for t in np.nonzero((W != B).any(0))[0]}))
