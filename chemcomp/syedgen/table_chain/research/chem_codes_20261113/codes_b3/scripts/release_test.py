# Copyright 2026 Syed Asad Ali. Apache-2.0.
"""Release test: how much error_2^2 comes back when the two-body angles of columns C0..74 are continuous again
(start = the integer table), weights free or fixed.  E2-only objective (no lambda term): an upper bound of the budget."""
import sys, time, warnings, numpy as np
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
warnings.filterwarnings('ignore', category=RuntimeWarning)
import rcore as K
src, c0, iters, fixw = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4] == 'fixw'
D35 = '/Users/asad.ali/Quantum-Kaggle/research/chem_D35_check_20261112/x/package_D35/submission.npz'
z = np.load(D35); edges = z['tree_edges'].astype(np.int64)
s = np.load(src); W = (s['words'] if 'words' in s.files else s['angle_words']).astype(np.int64)
w = (s['w'] if 'w' in s.files else s['W']).astype(float)
R = K.Ref(); P = K.Problem(R.Tp, R.T2, w.shape, edges, 128.0)
Wt = W[76:].astype(float); Wt = np.where(Wt >= 128, Wt - 256, Wt)   # signed steps
theta = Wt / 128.0
frozen = np.zeros(theta.shape, bool); frozen[:, :c0] = True
t0 = time.time(); e = P.error2_exact(theta, w); print('start E2 mHa^2', 1e6 * e * e, flush=True)
if fixw:
    from scipy.optimize import minimize
    free = np.flatnonzero(~frozen.ravel()); base = theta.ravel().copy()
    def fun(x):
        th = base.copy(); th[free] = x
        eps, gth, gw = P.fg(th.reshape(theta.shape), w)
        return 1e6 * eps * eps, 1e6 * 2 * eps * gth.ravel()[free]
    res = minimize(fun, base[free], jac=True, method='L-BFGS-B', options={'maxiter': iters, 'maxfun': 2 * iters, 'maxcor': 30})
    th = base.copy(); th[free] = res.x; th = th.reshape(theta.shape); ww = w
else:
    th, ww, res = K.lbfgs(P, theta, w, frozen, Wt, iters)
e1 = P.error2_exact(th, ww)
d = (th - theta)[:, c0:] * 128
lam2 = lambda w_: 0.25 * np.sum((np.abs(w_).sum(1)) ** 2)
print(f'released cols {c0}..74 fixw={fixw}: E2 {1e6*e*e:.2f} -> {1e6*e1*e1:.2f} mHa^2 its {res.nit} {time.time()-t0:.0f}s; angle move rms {np.sqrt((d**2).mean()):.2f} steps max {np.abs(d).max():.1f}; sum|w| part of lam2 {lam2(w):.4f} -> {lam2(ww):.4f}', flush=True)
np.savez(sys.argv[5], theta=th, w=ww)
