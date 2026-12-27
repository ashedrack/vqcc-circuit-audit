# Experiment: how much does re-optimising the moved row's own 44 weights (E2 only) add to a word move?
import sys, time, numpy as np
sys.path.insert(0, 'scripts')
from scipy.optimize import minimize
from fastchem import Ref, Model, decode, N
from exact_refit import e2_and_grad
from core2 import FastCoster, D35, G2, price_rows, gap_price
from flipcost import helper_ok
edges = np.load(D35)['tree_edges']
s = np.load(sys.argv[1]); W = s['words'].astype(np.int64); w = s['w']; H2 = s['H2']
ref = Ref(); m = Model(ref); m.set_vectors(decode(W, edges)); e0 = m.metrics(w, H2)
R, B, C = w.shape
def row_opt(mm, b):
    r, bb = divmod(b, B)
    def f(z):
        ww = w.copy(); ww[r, bb] = z
        E2, g = e2_and_grad(mm, ww)
        return E2 * 1e6, g[r, bb] * 1e6
    res = minimize(f, w[r, bb], jac=True, method='L-BFGS-B', options={'maxiter': 60})
    return res.fun
rng = np.random.default_rng(5)
rows = rng.choice(np.arange(N, 1220), 25, replace=False)
out = []
t0 = time.time()
for a in rows:
    b = a - N
    base_opt = row_opt(m, b)                       # E2 after optimising w_b on the unmoved table
    best = None
    for t in rng.choice(np.arange(15, 75), 6, replace=False):
        for d in (8, -8):
            new = (W[a, t] + d) % 256
            if not helper_ok(W[a, t], new): continue
            Wn = W.copy(); Wn[a, t] = new
            m2 = Model(ref); m2.set_vectors(decode(Wn, edges))
            E2f = m2.metrics(w, H2, need_err1=False)['E2'] * 1e6
            E2a = row_opt(m2, b)
            out.append((E2f - e0['E2'] * 1e6, E2a - base_opt))
print('n', len(out), 'time', time.time() - t0)
o = np.array(out)
print('fixed-weight dE2 quantiles', np.quantile(o[:, 0], [0, .1, .5, .9, 1]).round(4))
print('adapted   dE2 quantiles', np.quantile(o[:, 1], [0, .1, .5, .9, 1]).round(4))
print('ratio adapted/fixed median', np.median(o[:, 1] / o[:, 0]).round(3), 'frac negative fixed', (o[:, 0] < 0).mean(), 'adapted', (o[:, 1] < 0).mean())
