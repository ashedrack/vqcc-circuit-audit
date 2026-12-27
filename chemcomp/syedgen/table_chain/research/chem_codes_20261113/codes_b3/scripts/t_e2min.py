# E2-only minimisation over the weights: coef free vs coef fixed (Valley2 at huge nu), words frozen.
import sys, time, numpy as np
sys.path.insert(0, 'scripts')
from scipy.optimize import minimize
from fastchem import Ref, Model, decode
from exact_refit import e2_and_grad
from exact_refit2 import Valley2
from core2 import D35, G2
edges = np.load(D35)['tree_edges']
s = np.load(sys.argv[1]); W = s['words'].astype(np.int64); w = s['w']; H2 = s['H2']
ref = Ref(); m = Model(ref); m.set_vectors(decode(W, edges))
print('start E2', m.metrics(w, H2)['E2'] * 1e6, flush=True)
def f(x):
    E2, g = e2_and_grad(m, x.reshape(w.shape)); return E2 * 1e6, g.ravel() * 1e6
t = time.time()
r = minimize(f, w.ravel(), jac=True, method='L-BFGS-B', options={'maxiter': 3000, 'maxcor': 30, 'ftol': 1e-15, 'gtol': 1e-12})
print('coef FREE: E2 min', r.fun, 'its', r.nit, time.time() - t, flush=True)
vy = Valley2(m, w, H2); x = vy.x0; t = time.time()
r2 = minimize(vy.fun, x, args=(1e5, 0.0), jac=True, method='L-BFGS-B', bounds=vy.bounds, options={'maxiter': 3000, 'maxfun': 9000, 'maxcor': 30, 'ftol': 1e-15, 'gtol': 1e-12})
vy.fun(r2.x, 1e5, 0.0); print('coef FIXED (nu 1e5): E2', vy.last[1] * 1e6, 'lam2', vy.last[0], 'its', r2.nit, time.time() - t, flush=True)
