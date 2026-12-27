# Copyright 2026 Syed Asad Ali. Apache-2.0.
# Credits: Syed Asad Ali with a team of AI agents (GPT-6 Astra Pro, Gemini 4 Argon, Fable 5.2, Mythos 5.2, Opus 5.5).
"""Weight refit for frozen words with coef FREE (h1' moves) -- codes_b2.

D35's exact-h1 refit holds coef_rb = w_rb . Woff_r (so h1', lambda_1, error_1 stay). Measured here: on the codes table
the E2-only minimum over the weights is 400.77 mHa^2 with coef held and 395.85 with coef free (scripts/t_e2min.py).
This refit minimises  F = Lambda + nu_rel (E2 - G2)/G2 + mu (E_gap - FLOOR - MARGIN)^2  over w = P - N (P, N >= 0)
and H2, with the exact eigenvalue gradient of lambda_1 and of the gap (dlam_i/dcoef_b = -(phi_i . u_b)^2), then puts
the gap exactly on the floor (step A). error_1 is NOT in F: the one-body words are re-rounded afterwards (finish).
   refit_free.py IN.npz OUT.npz nu_rel iters [mu] [gate: G2 target via augmented Lagrangian outers]
"""
import sys, time, numpy as np
from pathlib import Path
from scipy.optimize import minimize
sys.path.insert(0, str(Path(__file__).resolve().parent))
from fastchem import Ref, Model, decode, N
from exact_refit import e2_and_grad, feasible
from exact_refit2 import show
from core2 import D35, G2, FLOOR, MARGIN, pin

src, out = sys.argv[1], sys.argv[2]
nu = float(sys.argv[3]); iters = int(sys.argv[4]) if len(sys.argv) > 4 else 1500
mu = float(sys.argv[5]) if len(sys.argv) > 5 else 1e6
outer = int(sys.argv[6]) if len(sys.argv) > 6 else 1
import os
E1CAP = float(os.environ.get('E1CAP', '0'))          # mHa; 0 = start value
MU1 = float(os.environ.get('MU1', '1e3'))
HOLD = os.environ.get('HOLD_PERM', '0') == '1'
EPS = float(os.environ.get('SMOOTH_EPS', '0'))   # codes_b3: |lam| ~ sqrt(lam^2 + eps^2) (0 = exact)
edges = np.load(D35)['tree_edges']
s = np.load(src); W = s['words'].astype(np.int64); w0 = s['w'].astype(float); H20 = s['H2'].astype(float)
ref = Ref(); t0 = time.time()
m = Model(ref); m.set_vectors(decode(W, edges))
e0 = m.metrics(w0, H20); show('start', e0)
R, B, C = w0.shape
n = R * B * C
Ug = m.U
V1 = m.V1
from scipy.optimize import linear_sum_assignment
cap2 = ((E1CAP * 1e-3) if E1CAP > 0 else e0['error_1']) ** 2
print('error_1 cap (mHa)', np.sqrt(cap2) * 1e3, 'mu1', MU1, flush=True)


def unpack(x):
    P = x[:n].reshape(R, B, C); Nn = x[n:2 * n].reshape(R, B, C); H2 = x[2 * n:].reshape(R, C)
    return P, Nn, H2


def fun(x, nu, rho):
    P, Nn, H2 = unpack(x)
    w = P - Nn; absw = P + Nn
    Woff = H2 - w.sum(1)
    coef = np.einsum('rbc,rc->rb', w, Woff)
    h1p = ref.h1_base - (Ug.T * coef.reshape(-1)) @ Ug
    lam, phi = np.linalg.eigh(h1p)
    if EPS > 0:
        alam = np.sqrt(lam * lam + EPS * EPS); sg = lam / alam
    else:
        alam = np.abs(lam); sg = np.sign(lam)
    lam1 = float(alam.sum())
    s_ = absw.sum(1) + np.abs(H2)
    lam2 = 0.25 * float(np.sum(s_ * s_))
    E2, gE2 = e2_and_grad(m, w)
    E_SOS = ref.ecore - ref.eta * ref.beta_1 - (lam1 - float(lam.sum())) - 0.5 * float(np.sum(Woff ** 2))
    gap = ref.E_upper - E_SOS
    c = (E2 - G2) / G2
    dg = gap - FLOOR - MARGIN
    F = lam1 + lam2 + nu * c + 0.5 * rho * c * c + mu * dg * dg
    # gradients
    Pib = (phi.T @ Ug.T) ** 2                                   # (76, 1144): (phi_i . u_b)^2
    dlam1_dcoef = -(sg @ Pib)                                   # (1144,)
    dgap_dcoef = (1 - sg) @ Pib                                 # dE_gap/dcoef = -dE_SOS/dcoef
    Gc = (dlam1_dcoef + 2 * mu * dg * dgap_dcoef).reshape(R, B)  # dF/dcoef
    Gwoff = 2 * mu * dg * Woff                                  # dF/dWoff via gap (+0.5||Woff||^2)
    # coef_rb = sum_c w_rbc Woff_rc ; Woff_rc = H2_rc - sum_b w_rbc
    gw = Gc[:, :, None] * Woff[:, None, :] - np.einsum('rb,rbc->rc', Gc, w)[:, None, :] - Gwoff[:, None, :]
    gw = gw + ((nu + rho * c) / G2) * gE2
    gH2 = np.einsum('rb,rbc->rc', Gc, w) + Gwoff + 0.5 * s_ * np.sign(H2)
    ga = 0.5 * np.broadcast_to(s_[:, None, :], w.shape)         # d lam2 / d|w|
    gP = gw + ga; gN = -gw + ga
    # error_1 with the one-body words fixed (assignment of eigenvalues to rows by overlap, held locally)
    if HOLD and getattr(fun, 'perm', None) is not None:
        perm = fun.perm                     # codes_b3: assignment held within an outer (smooth penalty)
    else:
        ov = np.abs(V1 @ phi); qi, ii = linear_sum_assignment(-ov)
        perm = np.empty(N, dtype=int); perm[qi] = ii
        fun.cur_perm = perm
    ml = lam[perm]
    R1 = (V1.T * ml) @ V1 - h1p
    e1sq = float(np.sum(R1 * R1))
    ex1 = e1sq - cap2
    if ex1 > 0:
        F += MU1 * (ex1 / cap2) ** 2
        vRv = np.einsum('jp,pq,jq->j', V1, R1, V1)
        uRu = np.einsum('bp,pq,bq->b', Ug, R1, Ug)
        de1_dcoef = 2 * (-(vRv @ Pib[perm]) + uRu)               # d e1^2 / d coef_b
        Gc1 = (MU1 * 2 * ex1 / cap2 ** 2) * de1_dcoef.reshape(R, B)
        gw1 = Gc1[:, :, None] * Woff[:, None, :] - np.einsum('rb,rbc->rc', Gc1, w)[:, None, :]
        gw = gw + gw1; gP = gP + gw1; gN = gN - gw1
        gH2 = gH2 + np.einsum('rb,rbc->rc', Gc1, w)
    fun.last = (lam1 + lam2, E2, gap, c, np.sqrt(e1sq))
    return F, np.concatenate([gP.ravel(), gN.ravel(), gH2.ravel()])


x = np.concatenate([np.maximum(w0, 0).ravel(), np.maximum(-w0, 0).ravel(), H20.ravel()])
bounds = [(0.0, None)] * (2 * n) + [(None, None)] * (R * C)
rng = np.random.default_rng(1)
d = rng.standard_normal(len(x)) * 1e-6
f0, g0 = fun(x, nu, 0.0); fp, _ = fun(x + d, nu, 0.0); fm, _ = fun(x - d, nu, 0.0)
print(f'gradient check: fd {(fp - fm) / 2:.6e} analytic {g0 @ d:.6e}', flush=True)
rho = 0.0 if outer == 1 else 1e4
best = None
for k in range(outer):
    if HOLD:
        fun.perm = None; fun(x, nu, rho); fun.perm = fun.cur_perm
    r = minimize(fun, x, args=(nu, rho), jac=True, method='L-BFGS-B', bounds=bounds,
                 options={'maxiter': iters, 'maxfun': 3 * iters, 'maxcor': 30, 'ftol': 1e-15, 'gtol': 1e-11})
    x = r.x
    P, Nn, H2 = unpack(x); w = P - Nn
    wq, H2q, eq, a = pin(m, w, H2)
    ex = m.metrics(wq, H2q)
    show(f'outer {k} (nu {nu:.1f} rho {rho:.3g} its {r.nit} {time.time()-t0:.0f}s) E2 {ex["E2"]*1e6:.4f} J {ex["Lambda"] + nu * ex["E2"] / G2:.5f} a-1 {a-1:.2e}', ex)
    if outer == 1:
        np.savez(out, words=W, w=wq, H2=H2q)
    else:
        # codes_b3: keep the best FEASIBLE outer (caps from exact_refit.feasible), last one in *_last.npz
        np.savez(out.replace('.npz', '_last.npz'), words=W, w=wq, H2=H2q)
        if os.environ.get('SAVE_EACH'):
            np.savez(out.replace('.npz', f'_o{k}.npz'), words=W, w=wq, H2=H2q)
        if feasible(ex) and (best is None or ex['lambda_eff'] < best):
            best = ex['lambda_eff']; np.savez(out, words=W, w=wq, H2=H2q)
            print('   kept feasible', best, flush=True)
    if outer > 1:
        # codes_b3 fix: re-evaluate at the accepted x (fun.last may hold a rejected line-search trial point)
        fun(x, nu, rho)
        c = fun.last[3]; nu = max(0.0, nu + rho * c); rho = min(rho * 4, 1e8)
print('END', best, flush=True)
