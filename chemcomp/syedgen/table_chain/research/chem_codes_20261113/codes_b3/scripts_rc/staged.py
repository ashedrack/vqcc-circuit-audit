# Copyright 2026 Syed Asad Ali. Apache-2.0.
"""Route B pilot: staged coded re-rounding of the two-body angles of columns 15..74 (batches 3-14) at FIXED weights.
Batches 0-2 and all one-body rows stay as in the input table. Code set kept pointwise from the input table:
bit 0 of every word, bit7^bit6 helper (box bounds), and per (row, batch) the XOR of the five words at bit 1 and bit 2.
Stages: free words with the largest impact (GN diagonal x offset^2 to the nearest allowed word) are frozen; a 5-tuple
with <= 2 free words left is completed jointly (enumeration inside the code); then L-BFGS-B on the free angles.
    staged.py IN.npz OUT.npz [iters] [init_iters]
"""
import sys, time, itertools, warnings, numpy as np
from pathlib import Path
from scipy.optimize import minimize
sys.path.insert(0, str(Path(__file__).resolve().parent))
warnings.filterwarnings('ignore', category=RuntimeWarning)
import rcore as K
D35 = '/Users/asad.ali/Quantum-Kaggle/research/chem_D35_check_20261112/x/package_D35/submission.npz'
src, out = sys.argv[1], sys.argv[2]
iters = int(sys.argv[3]) if len(sys.argv) > 3 else 150
init_iters = int(sys.argv[4]) if len(sys.argv) > 4 else 300
SCHED = [0.005, 0.01, 0.02, 0.035, 0.05, 0.075, 0.1, 0.14, 0.2, 0.27, 0.35, 0.45, 0.55, 0.65, 0.75, 0.85, 0.93, 1.0]
C0 = 15
z = np.load(D35); edges = z['tree_edges'].astype(np.int64)
s = np.load(src); Wfull = s['words'].astype(np.int64); w = s['w'].astype(float); H2 = s['H2'].astype(float)
W = Wfull[76:]
hlp = ((W >> 7) ^ (W >> 6)) & 1
S0 = np.where((hlp == 0) & (W >= 192), W - 256, W).astype(float)          # contiguous signed steps
lo = np.where(hlp == 0, -64.0, 64.0); hi = np.where(hlp == 0, 63.0, 191.0)
b0 = W & 1
nb = (75 - C0) // 5
tup = W[:, C0:].reshape(len(W), nb, 5)
P1 = np.bitwise_xor.reduce((tup >> 1) & 1, axis=2); P2 = np.bitwise_xor.reduce((tup >> 2) & 1, axis=2)
R = K.Ref(); P = K.Problem(R.Tp, R.T2, w.shape, edges, 128.0)
theta = S0 / 128.0
frozen = np.ones(theta.shape, bool); frozen[:, C0:] = False
q = S0.copy()
t0 = time.time()
def say(x): print(x, flush=True)
say(f'start E2 {1e6 * P.error2_exact(theta, w) ** 2:.3f} mHa^2')

def refit(theta, frozen, n):
    free = np.flatnonzero(~frozen.ravel())
    if not len(free): return theta, 0
    base = np.where(frozen, q / 128.0, theta).ravel().copy()
    bnd = list(zip((lo.ravel()[free] + 0.02) / 128.0, (hi.ravel()[free] - 0.02) / 128.0))
    def fun(x):
        th = base.copy(); th[free] = x
        eps, gth, _ = P.fg(th.reshape(theta.shape), w)
        return 1e6 * eps * eps, 1e6 * 2 * eps * gth.ravel()[free]
    x0 = np.clip(base[free], [b[0] for b in bnd], [b[1] for b in bnd])
    res = minimize(fun, x0, jac=True, method='L-BFGS-B', bounds=bnd, options={'maxiter': n, 'maxfun': 2 * n, 'maxcor': 30})
    th = base.copy(); th[free] = res.x
    return th.reshape(theta.shape), res.nit

def nearest_coset(x, bit0):
    """nearest integer with the given bit 0."""
    v = 2 * np.round((x - bit0) / 2) + bit0
    return v

theta, nit = refit(theta, frozen, init_iters)
e_c = 1e6 * P.error2_exact(theta, w) ** 2
say(f'continuous (cols {C0}..74 free, weights fixed): E2 {e_c:.3f} mHa^2 its {nit} ({time.time()-t0:.0f}s)')
OFFS = np.array([-4, -2, 0, 2, 4])
n = int((~frozen).sum())
done0 = int(frozen.sum())
for st, fr in enumerate(SCHED):
    need = int(round(fr * n)) - (int(frozen.sum()) - done0)
    now = np.where(frozen, q / 128.0, theta)
    x = now * 128.0
    c = P.gn_diag(now, w)[0] / 128.0 ** 2
    v = np.clip(nearest_coset(x, b0), lo + (b0 != (lo.astype(int) & 1)), hi - (b0 != (hi.astype(int) & 1)))
    impact = c * (v - x) ** 2 + 1e-30 * c
    impact[frozen] = -np.inf
    pick = np.argsort(-impact, axis=None)[:max(need, 0)]
    pm = np.zeros(theta.shape, bool); pm.flat[pick] = True
    ncomp = 0
    rows, bs = np.nonzero(pm[:, C0:].reshape(len(W), nb, 5).any(axis=2))
    for r, b in zip(rows, bs):
        cols = np.arange(C0 + 5 * b, C0 + 5 * b + 5)
        fz = frozen[r, cols]; pk = pm[r, cols]
        rest = (~fz) & (~pk)
        sel = pk | rest if rest.sum() <= 2 else pk
        complete = (fz | sel).all()
        if not complete:
            q[r, cols[sel]] = v[r, cols[sel]]
        else:
            ks = np.flatnonzero(sel)
            fixed = np.flatnonzero(~sel)
            f1 = int(np.bitwise_xor.reduce((q[r, cols[fixed]].astype(np.int64) >> 1) & 1)) if len(fixed) else 0
            f2 = int(np.bitwise_xor.reduce((q[r, cols[fixed]].astype(np.int64) >> 2) & 1)) if len(fixed) else 0
            cand = v[r, cols[ks]][:, None] + OFFS[None, :]                     # (k,5)
            okb = (cand >= lo[r, cols[ks]][:, None]) & (cand <= hi[r, cols[ks]][:, None])
            cost = c[r, cols[ks]][:, None] * (cand - x[r, cols[ks]][:, None]) ** 2
            cost = np.where(okb, cost, np.inf)
            ci = cand.astype(np.int64)
            g1 = (ci >> 1) & 1; g2 = (ci >> 2) & 1
            best = (np.inf, None)
            for combo in itertools.product(range(5), repeat=len(ks)):
                idx = (np.arange(len(ks)), combo)
                if (np.bitwise_xor.reduce(g1[idx]) ^ f1) != P1[r, b] or (np.bitwise_xor.reduce(g2[idx]) ^ f2) != P2[r, b]:
                    continue
                t = cost[idx].sum()
                if t < best[0]: best = (t, combo)
            assert best[1] is not None, (r, b)
            q[r, cols[ks]] = cand[np.arange(len(ks)), best[1]]
            ncomp += 1
        frozen[r, cols[sel]] = True
    e_s = 1e6 * P.error2_exact(np.where(frozen, q / 128.0, theta), w) ** 2
    theta, nit = refit(theta, frozen, iters)
    e = 1e6 * P.error2_exact(np.where(frozen, q / 128.0, theta), w) ** 2
    say(f'stage {st:2d}: frozen {(frozen.sum()-done0)/n:.4f} (target {fr}) tuples completed {ncomp}: E2 {e_s:.3f} -> {e:.3f} mHa^2 its {nit} ({time.time()-t0:.0f}s)')
    np.savez(out.replace('.npz', '_ckpt.npz'), theta=theta, frozen=frozen, q=q, stage=st)
assert frozen.all()
Wn = np.mod(np.round(q).astype(np.int64), 256)
assert ((Wn & 1) == b0).all() and ((((Wn >> 7) ^ (Wn >> 6)) & 1) == hlp).all() and (Wn[:, :C0] == W[:, :C0]).all()
tn = Wn[:, C0:].reshape(len(W), nb, 5)
assert (np.bitwise_xor.reduce((tn >> 1) & 1, axis=2) == P1).all() and (np.bitwise_xor.reduce((tn >> 2) & 1, axis=2) == P2).all()
Wout = Wfull.copy(); Wout[76:] = Wn
from fastchem import Ref, Model, decode
m = Model(Ref()); m.set_vectors(decode(Wout, edges)); e = m.metrics(w, H2)
say(f'FINAL (code checks pass; cells changed vs input {int((Wout != Wfull).sum())}): E2 {1e6*e["E2"]:.3f} mHa^2 ' + str({k: e[k] for k in ("error_1", "error_2", "E_gap", "lambda_eff")}))
np.savez(out, words=Wout, w=w, H2=H2)
