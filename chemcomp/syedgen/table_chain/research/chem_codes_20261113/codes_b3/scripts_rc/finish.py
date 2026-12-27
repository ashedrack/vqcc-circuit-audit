# Copyright 2026 Syed Asad Ali. Apache-2.0.
"""Finish a coded candidate: code-safe one-body re-rounding (error_1), then D35's exact-h1 weight refit
(E_gap on floor + 2e-7, E2 on its target, minimum lambda). Reports the model metrics and the official physics.
    finish.py IN.npz OUT.npz [nu_rel] [outer] [inner]"""
import sys, time, numpy as np
from pathlib import Path
from scipy.optimize import minimize
sys.path.insert(0, str(Path(__file__).resolve().parent))
from fastchem import Ref, Model, decode, N, official
from exact_refit2 import Valley2, show
from exact_refit import feasible
from onebody import reround, coded_columns
D35 = '/Users/asad.ali/Quantum-Kaggle/research/chem_D35_check_20261112/x/package_D35/submission.npz'
src, out = sys.argv[1], sys.argv[2]
nu = float(sys.argv[3]) if len(sys.argv) > 3 else 85.0
outer = int(sys.argv[4]) if len(sys.argv) > 4 else 5
inner = int(sys.argv[5]) if len(sys.argv) > 5 else 800
edges = np.load(D35)['tree_edges']
s = np.load(src); W = s['words'].astype(np.int64); w = s['w'].astype(float); H2 = s['H2'].astype(float)
ref = Ref(); t0 = time.time()
m = Model(ref); m.set_vectors(decode(W, edges)); e = m.metrics(w, H2); show('start', e)
def par(row, b, bit): return int(np.bitwise_xor.reduce((row[5*b:5*b+5] >> bit) & 1))
def keep(row, mv):
    new = row.copy()
    for t, nv in mv: new[t] = nv
    for b in {t // 5 for t, _ in mv}:
        if b >= 3 and (par(new, b, 1) != par(row, b, 1) or par(new, b, 2) != par(row, b, 2)): return False
        if b < 3: return False                      # batches 0-2 stay untouched (loaders 0-2 reused)
    return True
Woff = H2 - w.sum(1); coef = np.einsum('rbc,rc->rb', w, Woff).reshape(-1)
h1p = ref.h1_base - (m.U.T * coef) @ m.U
W1, e1 = reround(W, edges, h1p, coded_columns(W), set(range(3, 15)), sweeps=40, verbose=False, keep=keep)
print(f'one-body re-rounding: error_1 {e["error_1"]*1e3:.4f} -> {e1*1e3:.4f} mHa, cells {int((W1 != W).sum())} ({time.time()-t0:.0f}s)', flush=True)
W = W1
m = Model(ref); m.set_vectors(decode(W, edges)); show('after one-body', m.metrics(w, H2))
vy = Valley2(m, w, H2); x = vy.x0; rho = 1e4; best = None
for k in range(outer):
    res = minimize(vy.fun, x, args=(nu, rho), jac=True, method='L-BFGS-B', bounds=vy.bounds,
                   options={'maxiter': inner, 'maxfun': 3 * inner, 'maxcor': 20, 'ftol': 1e-15, 'gtol': 1e-10})
    x = res.x; vy.fun(x, nu, rho); c = vy.last[2]
    wB, H2B, _ = vy.build(x); ex = m.metrics(wB, H2B)
    show(f'outer {k} (nu {nu:.2f} rho {rho:.3g} c {c:+.3e} its {res.nit} {time.time()-t0:.0f}s)', ex)
    np.savez(out.replace('.npz', '_last.npz'), words=W, w=wB, H2=H2B)
    if feasible(ex) and (best is None or ex['lambda_eff'] < best):
        best = ex['lambda_eff']; np.savez(out, words=W, w=wB, H2=H2B)
        print('   kept feasible', best, 'official:', official(W, wB, H2B, edges), flush=True)
    nu = max(0.0, nu + rho * c); rho = min(rho * 4, 1e8)
print('BEST feasible lambda_eff', best, flush=True)
