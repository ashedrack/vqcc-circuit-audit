# Copyright 2026 Syed Asad Ali. Apache-2.0.
"""Discrete coordinate descent inside the code set, two-body rows, columns 15..74, weights fixed.
Moves (all keep bit 0, helper, and the bit-1 / bit-2 XOR of every 5-tuple): single words +-8, +-16; pairs inside
one 5-tuple with steps from {+-2, +-4, +-6}. Every move is priced EXACTLY on E2 (flipcost.Coster.two_body);
dE_gap and dLambda_1 first order are added with the D35 multipliers. One move per row per round; a round is kept
only if the exact objective falls.   cd_rows.py IN.npz OUT.npz [rounds] [nu_rel]
"""
import sys, time, numpy as np
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from fastchem import Ref, Model, decode, N
from flipcost import Coster, price, helper_ok
D35 = '/Users/asad.ali/Quantum-Kaggle/research/chem_D35_check_20261112/x/package_D35/submission.npz'
src, out = sys.argv[1], sys.argv[2]
rounds = int(sys.argv[3]) if len(sys.argv) > 3 else 6
nu = (float(sys.argv[4]) if len(sys.argv) > 4 else 85.0) / 0.0199986 ** 2
import os
KG = float(os.environ.get("KG", "10.0"))
edges = np.load(D35)['tree_edges']
s = np.load(src); W = s['words'].astype(np.int64); w = s['w'].astype(float); H2 = s['H2'].astype(float)
W0 = W.copy(); ref = Ref(); t0 = time.time()
STEPS2 = [(a, b) for a in (2, -2, 4, -4, 6, -6) for b in (2, -2, 4, -4, 6, -6)]

def cand_rows(W):
    """returns rows (n,), new word rows (n,75)."""
    R_, NW = [], []
    T = W[N:]
    rows = np.arange(N, len(W))
    for t in range(15, 75):
        for st in (8, -8, 16, -16):
            new = (T[:, t] + st) % 256
            ok = helper_ok(T[:, t], new)
            X = T[ok].copy(); X[:, t] = new[ok]
            R_.append(rows[ok]); NW.append(X)
    for b in range(3, 15):
        tb = T[:, 5 * b:5 * b + 5]
        p1 = np.bitwise_xor.reduce((tb >> 1) & 1, axis=1); p2 = np.bitwise_xor.reduce((tb >> 2) & 1, axis=1)
        for j1 in range(5):
            for j2 in range(j1 + 1, 5):
                for s1, s2 in STEPS2:
                    n1 = (tb[:, j1] + s1) % 256; n2 = (tb[:, j2] + s2) % 256
                    nb_ = tb.copy(); nb_[:, j1] = n1; nb_[:, j2] = n2
                    ok = (helper_ok(tb[:, j1], n1) & helper_ok(tb[:, j2], n2)
                          & (np.bitwise_xor.reduce((nb_ >> 1) & 1, axis=1) == p1) & (np.bitwise_xor.reduce((nb_ >> 2) & 1, axis=1) == p2))
                    X = T[ok].copy(); X[:, 5 * b:5 * b + 5] = nb_[ok]
                    R_.append(rows[ok]); NW.append(X)
    return np.concatenate(R_), np.concatenate(NW)

def J(e): return e['Lambda'] + nu * e['E2'] + KG * e['E_gap']
m = Model(ref); m.set_vectors(decode(W, edges)); e = m.metrics(w, H2)
print(f'start E2 {1e6*e["E2"]:.3f} mHa^2 err1 {1e3*e["error_1"]:.4f} leff {e["lambda_eff"]:.6f}', flush=True)
def reprice(co, rows, NWs):
    dJ = np.empty(len(rows)); dE = np.empty(len(rows))
    for i0 in range(0, len(rows), 4096):
        sl = slice(i0, i0 + 4096)
        dE2, derr, dg, dl = co.two_body(rows[sl] - N, decode(NWs[sl], edges))
        dJ[sl] = nu * dE2 + dl + KG * dg; dE[sl] = dE2
    return dJ, dE

BUDGET = float(sys.argv[5]) if len(sys.argv) > 5 else 600.0
for rd in range(rounds):
    co = Coster(m, W, edges, w, H2)
    rows, NWs = cand_rows(W)
    dJ, dE = reprice(co, rows, NWs)
    n_neg = int((dJ < -1e-4).sum())
    keep = np.argsort(dJ)[:min(60000, n_neg)]
    rows, NWs, dJ = rows[keep], NWs[keep], dJ[keep]
    print(f'round {rd}: full pricing, {n_neg} negative candidates, shortlist {len(rows)} ({time.time()-t0:.0f}s)', flush=True)
    chunk, applied, tr = 16, 0, time.time()
    while len(rows) and time.time() - tr < BUDGET:
        order = np.argsort(dJ); used = set(); pick = []
        for i in order:
            if dJ[i] > -1e-4 or len(pick) >= chunk: break
            if int(rows[i]) in used: continue
            used.add(int(rows[i])); pick.append(int(i))
        if not pick: break
        Wn = W.copy(); Wn[rows[pick]] = NWs[pick]
        m2 = Model(ref); m2.set_vectors(decode(Wn, edges)); e2 = m2.metrics(w, H2)
        if J(e2) < J(e):
            W, m, e = Wn, m2, e2; applied += len(pick); chunk = min(chunk * 2, 256)
            ok = ~np.isin(rows, rows[pick])
            rows, NWs = rows[ok], NWs[ok]
            co = Coster(m, W, edges, w, H2)
            dJ, _ = reprice(co, rows, NWs)
        else:
            if chunk == 1:
                dJ[pick[0]] = 0.0
            chunk = max(1, chunk // 4)
    print(f'round {rd}: applied {applied} row moves; E2 {1e6*e["E2"]:.3f} mHa^2 leff {e["lambda_eff"]:.6f} J {J(e):.4f} ({time.time()-t0:.0f}s)', flush=True)
    np.savez(out, words=W, w=w, H2=H2)
    if applied == 0: break
for b in range(3, 15):
    for bit in (1, 2):
        f = lambda X: np.bitwise_xor.reduce((X[:, 5*b:5*b+5] >> bit) & 1, axis=1)
        assert (f(W) == f(W0)).all()
assert ((W & 1) == (W0 & 1)).all() and (W[:, :15] == W0[:, :15]).all()
print(f'END cells changed {int((W != W0).sum())}; E2 {1e6*e["E2"]:.3f} mHa^2 error_2 {1e3*e["error_2"]:.5f} error_1 {1e3*e["error_1"]:.4f} E_gap {e["E_gap"]:.7f} leff {e["lambda_eff"]:.6f}', flush=True)
