# Copyright 2026 Syed Asad Ali. Apache-2.0.
"""Code-safe one-body re-rounding only (finish.py's first step): IN.npz OUT.npz; prints error_1 before/after."""
import sys, time, numpy as np
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from fastchem import Ref, Model, decode, N
from onebody import reround, coded_columns
from core2 import D35
edges = np.load(D35)['tree_edges']
s = np.load(sys.argv[1]); W = s['words'].astype(np.int64); w = s['w'].astype(float); H2 = s['H2'].astype(float)
ref = Ref(); t0 = time.time(); m = Model(ref); m.set_vectors(decode(W, edges)); e = m.metrics(w, H2)
def par(row, b, bit): return int(np.bitwise_xor.reduce((row[5*b:5*b+5] >> bit) & 1))
def keep(row, mv):
    new = row.copy()
    for t, nv in mv: new[t] = nv
    for b in {t // 5 for t, _ in mv}:
        if b < 3: return False
        if par(new, b, 1) != par(row, b, 1) or par(new, b, 2) != par(row, b, 2): return False
    return True
Woff = H2 - w.sum(1); coef = np.einsum('rbc,rc->rb', w, Woff).reshape(-1)
h1p = ref.h1_base - (m.U.T * coef) @ m.U
W1, e1 = reround(W, edges, h1p, coded_columns(W), set(range(3, 15)), sweeps=int(sys.argv[3]) if len(sys.argv) > 3 else 40, verbose=False, keep=keep)
print(f'one-body re-rounding: error_1 {e["error_1"]*1e3:.4f} -> {e1*1e3:.4f} mHa, cells {int((W1 != W).sum())} ({time.time()-t0:.0f}s)', flush=True)
m2 = Model(ref); m2.set_vectors(decode(W1, edges)); e2 = m2.metrics(w, H2)
print('after: error_1', e2['error_1'] * 1e3, 'error_2', e2['error_2'] * 1e3, 'leff', e2['lambda_eff'], flush=True)
np.savez(sys.argv[2], words=W1, w=w, H2=H2)
