# Copyright 2026 Syed Asad Ali. Apache-2.0.
# Credits: Syed Asad Ali with a team of AI agents (GPT-6 Astra Pro, Gemini 4 Argon, Fable 5.2, Mythos 5.2, Opus 5.5).
"""Weight refit for frozen words at a FIXED multiplier (codes_b2).

Same construction as D35's exact-h1 refit (exact_refit2.Valley2: coef and h1' held, step A puts E_gap on
floor + 2e-7, free signs/zeros), but with rho = 0: minimise Lambda + nu_rel * (E2 - G2) / G2, i.e. the same J the word
descent uses. With a target mode (nu_rel < 0 given as 'gate') it runs the augmented Lagrangian on E2 = G2 instead.
   refit_nu.py IN.npz OUT.npz nu_rel iters [outer]
"""
import sys, time, numpy as np
from pathlib import Path
from scipy.optimize import minimize
sys.path.insert(0, str(Path(__file__).resolve().parent))
from fastchem import Ref, Model, decode, official
from exact_refit2 import Valley2, show
from exact_refit import feasible
from core2 import D35, G2

src, out = sys.argv[1], sys.argv[2]
mode = sys.argv[3]
iters = int(sys.argv[4]) if len(sys.argv) > 4 else 1500
outer = int(sys.argv[5]) if len(sys.argv) > 5 else 1
edges = np.load(D35)['tree_edges']
s = np.load(src); W = s['words'].astype(np.int64); w = s['w'].astype(float); H2 = s['H2'].astype(float)
ref = Ref(); t0 = time.time()
m = Model(ref); m.set_vectors(decode(W, edges)); show('start', m.metrics(w, H2))
vy = Valley2(m, w, H2)
x = vy.x0
wA, H2A, _ = vy.build(x); eA = m.metrics(wA, H2A); show('step A', eA)
if mode == 'gate':
    import os
    nu, rho = float(os.environ.get('NU0', '85')), float(os.environ.get('RHO0', '1e4'))
else:
    nu, rho = float(mode), 0.0
best = None
for k in range(outer):
    res = minimize(vy.fun, x, args=(nu, rho), jac=True, method='L-BFGS-B', bounds=vy.bounds,
                   options={'maxiter': iters, 'maxfun': 3 * iters, 'maxcor': 20, 'ftol': 1e-15, 'gtol': 1e-10})
    x = res.x; vy.fun(x, nu, rho); c = vy.last[2]
    wB, H2B, _ = vy.build(x); ex = m.metrics(wB, H2B)
    show(f'outer {k} (nu {nu:.2f} rho {rho:.3g} c {c:+.3e} its {res.nit} {time.time()-t0:.0f}s) E2 {ex["E2"]*1e6:.4f} J {ex["Lambda"] + nu * ex["E2"] / G2:.5f}', ex)
    if mode != 'gate':
        np.savez(out, words=W, w=wB, H2=H2B)
    else:
        np.savez(out.replace('.npz', '_last.npz'), words=W, w=wB, H2=H2B)
        if feasible(ex) and (best is None or ex['lambda_eff'] < best):
            best = ex['lambda_eff']; np.savez(out, words=W, w=wB, H2=H2B)
            print('   kept feasible', best, 'official:', official(W, wB, H2B, edges), flush=True)
        nu = max(0.0, nu + rho * c); rho = min(rho * 4, 1e8)
print('END', best, flush=True)
