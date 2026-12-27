# Copyright 2026 Syed Asad Ali. Apache-2.0.
"""Experiment 0: additive min-cost coset decode that puts bit-1 parity (affine code S, reference = batch 7)
and bit-2 parity (quadratic code S2, reference = batch 7) on batches in BATCHES of D35. Exact single-move
E2 prices; then the true metrics of the combined table with D35 weights."""
import sys, time, numpy as np
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from fastchem import Ref, Model, decode, N
from flipcost import Coster, price, helper_ok
from parity_code import decode_coset, decode_coset_quad, parity_bit, in_S, in_S2
D35 = '/Users/asad.ali/Quantum-Kaggle/research/chem_D35_check_20261112/x/package_D35/submission.npz'
BATCHES = [int(x) for x in sys.argv[1].split(',')]
out = sys.argv[2]
z = np.load(D35); W = z['angle_words'].astype(np.int64); edges = z['tree_edges']; w = z['W'].astype(float); H2 = z['H2_I'].astype(float)
ref = Ref(); m = Model(ref); m.set_vectors(decode(W, edges)); e0 = m.metrics(w, H2)
print('start', e0, flush=True)
W0 = W.copy()
for bit in (1, 2):
    co = Coster(m, W, edges, w, H2)
    cands = []
    for b in BATCHES:
        for j in range(5):
            t = 5 * b + j; col = W[:, t]
            if bit == 1:   # carry-free +-2: flips bit 1 only
                new = np.where(((col >> 1) & 1) == 0, col + 2, col - 2) % 256
            else:          # carry-free +-4: flips bit 2 only
                new = np.where(((col >> 2) & 1) == 0, col + 4, col - 4) % 256
            ok = helper_ok(col, new)
            cands += [(int(a), t, int(new[a])) for a in np.nonzero(ok)[0]]
    t0 = time.time(); a, t, v, res = price(co, cands); print('priced', len(cands), time.time() - t0, flush=True)
    # cost in E2 units for two-body rows; one-body rows: use d err1^2 scaled so that they are comparable (prefer cheap)
    cost = np.where(a >= N, res[:, 0], res[:, 1] * 1.0)
    Wn = W.copy(); tot = 0
    for b in BATCHES:
        sel = np.nonzero((t >= 5 * b) & (t < 5 * b + 5))[0]
        c = np.full(1220, np.inf); arg = np.full(1220, -1)
        for i in sel:
            if cost[i] < c[a[i]]: c[a[i]] = cost[i]; arg[a[i]] = i
        D = parity_bit(W, b, bit) ^ parity_bit(W, 7, bit)
        cc = np.maximum(c, 1e-12)   # nonnegative decode cost (a flip is forced only by the code)
        val, F, s = (decode_coset if bit == 1 else decode_coset_quad)(D, cc)
        idx = np.nonzero(F)[0]
        print(f'bit {bit} batch {b}: flips {len(idx)} (one-body {int((idx < N).sum())}) additive dE2 {c[idx][idx >= N].sum()*1e6:.3f} mHa^2  d err1^2 {c[idx][idx < N].sum()*1e6:.3f}', flush=True)
        tot += c[idx][idx >= N].sum()
        for ad in idx:
            i = arg[ad]; Wn[a[i], t[i]] = v[i]
    W = Wn
    m = Model(ref); m.set_vectors(decode(W, edges)); e = m.metrics(w, H2)
    print(f'after bit {bit}: additive {tot*1e6:.3f} mHa^2; true dE2 {(e["E2"]-e0["E2"])*1e6:.3f} mHa^2', {k: e[k] for k in ('error_1', 'error_2', 'E_gap', 'lambda_eff')}, flush=True)
for b in BATCHES:
    assert in_S(parity_bit(W, b, 1) ^ parity_bit(W, 7, 1)) and in_S2(parity_bit(W, b, 2) ^ parity_bit(W, 7, 2))
assert ((W & 1) == (W0 & 1)).all()
print('cells changed', int((W != W0).sum()))
np.savez(out, words=W, w=w, H2=H2)
