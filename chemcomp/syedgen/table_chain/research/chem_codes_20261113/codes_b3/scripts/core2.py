# Copyright 2026 Syed Asad Ali. Apache-2.0.
# Credits: Syed Asad Ali with a team of AI agents (GPT-6 Astra Pro, Gemini 4 Argon, Fable 5.2, Mythos 5.2, Opus 5.5).
"""Shared pieces of the codes_b2 descent: gap pin (exact step A), pinned objective, move pricing.

Pinned objective: J = Lambda + nu * E2 evaluated after the exact gap rescaling (Woff -> a Woff, w -> w / a,
coef and h1' unchanged) that puts E_gap on FLOOR + MARGIN. A word move changes E_gap through h1' (first order in
flipcost.Coster.two_body); its price at the pinned point is nu dE2 + dLambda_1 - pG dE_gap, where
pG = dJ/dE_gap along the step-A line (finite difference). Acceptance is always on the exact pinned J.
"""
import sys, numpy as np
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from fastchem import Ref, Model, decode, N
from flipcost import Coster, helper_ok

FLOOR = 3.914898
MARGIN = 2e-7
D35 = '/Users/asad.ali/Quantum-Kaggle/research/chem_D35_check_20261112/x/package_D35/submission.npz'
import os as _os
ERR_CAP = float(_os.environ.get('ERR_CAP', '0.01999999'))      # owner decision 14 Nov (was 0.019999 gate)
ERR2_TARGET = float(_os.environ.get('ERR2_TARGET', '0.01999999'))  # gate-refit target (was 0.0199986)
G2 = ERR2_TARGET ** 2


def scale(w, H2, a):
    Woff = H2 - w.sum(1)
    w2 = w / a
    return w2, a * Woff + w2.sum(1)


def pin(m, w, H2, margin=MARGIN):
    """exact step A: returns w, H2, metrics with E_gap = FLOOR + margin."""
    e = m.metrics(w, H2, need_err1=False)
    Woff = H2 - w.sum(1)
    q = 0.5 * float(np.sum(Woff ** 2))
    a = float(np.sqrt(1.0 - (e['E_gap'] - (FLOOR + margin)) / q))
    w2, H22 = scale(w, H2, a)
    return w2, H22, m.metrics(w2, H22, need_err1=False), a


def Jof(e, nu):
    return e['Lambda'] + nu * e['E2']


def gap_price(m, w, H2, nu, h=1e-5):
    """dJ/dE_gap along the step-A line at the current weights."""
    ep = m.metrics(*scale(w, H2, 1 + h), need_err1=False)
    em = m.metrics(*scale(w, H2, 1 - h), need_err1=False)
    return (Jof(ep, nu) - Jof(em, nu)) / (ep['E_gap'] - em['E_gap'])


def price_rows(co, rows, NWs, edges, nu, pG, chunk=4096):
    """rows: absolute row ids (>= N); NWs: full new word rows. Returns dJ (pinned, linearised gap) and dE2."""
    dJ = np.empty(len(rows)); dE = np.empty(len(rows))
    for i0 in range(0, len(rows), chunk):
        sl = slice(i0, i0 + chunk)
        dE2, derr, dg, dl = co.two_body(rows[sl] - N, decode(NWs[sl], edges))
        dJ[sl] = nu * dE2 + dl - pG * dg
        dE[sl] = dE2
    return dJ, dE


def parities(T, b):
    tb = T[:, 5 * b:5 * b + 5]
    return (np.bitwise_xor.reduce((tb >> 1) & 1, axis=1), np.bitwise_xor.reduce((tb >> 2) & 1, axis=1))


class State:
    """words + pinned weights + model; exact J."""
    def __init__(self, ref, W, w, H2, edges, nu):
        self.ref, self.edges, self.nu = ref, edges, nu
        self.W = W.copy()
        self.m = Model(ref); self.m.set_vectors(decode(self.W, edges))
        self.w, self.H2, self.e, _ = pin(self.m, w, H2)
        self.J = Jof(self.e, nu)

    def trial(self, Wn):
        m2 = Model(self.ref); m2.set_vectors(decode(Wn, self.edges))
        w2, H22, e2, _ = pin(m2, self.w, self.H2)
        return m2, w2, H22, e2, Jof(e2, self.nu)

    def accept(self, Wn, m2, w2, H22, e2, J2):
        self.W, self.m, self.w, self.H2, self.e, self.J = Wn, m2, w2, H22, e2, J2

    def coster(self, fast=True):
        co = (FastCoster if fast else Coster)(self.m, self.W, self.edges, self.w, self.H2)
        pG = gap_price(self.m, self.w, self.H2, self.nu)
        return co, pG

    def show(self, tag, t0=None):
        import time
        e = self.e
        s = f'{tag}: E2 {1e6*e["E2"]:.4f} mHa^2 err2 {1e3*e["error_2"]:.5f} Lam {e["Lambda"]:.5f} gap-floor {e["E_gap"]-FLOOR:.2e} leff {e["lambda_eff"]:.6f} J {self.J:.5f}'
        if t0 is not None:
            s += f' ({time.time()-t0:.0f}s)'
        print(s, flush=True)


def apply_chunks(st, groups, gdJ, t0, budget=600.0, chunk0=16, label=''):
    """groups: list of (rowsabs array, newrows array) disjoint-row groups with predicted dJ gdJ.
    Greedy chunked exact acceptance (pinned J). Returns number of groups applied."""
    import time
    order = list(np.argsort(gdJ))
    order = [i for i in order if gdJ[i] < -1e-6]
    chunk, applied, tr, pos = chunk0, 0, time.time(), 0
    pending = order
    while pending and time.time() - tr < budget:
        pick, used = [], set()
        for i in pending:
            rs = groups[i][0]
            if any(int(r) in used for r in rs):
                continue
            pick.append(i); used.update(int(r) for r in rs)
            if len(pick) >= chunk:
                break
        Wn = st.W.copy()
        for i in pick:
            Wn[groups[i][0]] = groups[i][1]
        m2, w2, H22, e2, J2 = st.trial(Wn)
        if J2 < st.J - 1e-9:
            st.accept(Wn, m2, w2, H22, e2, J2)
            applied += len(pick)
            ps = set(pick)
            pending = [i for i in pending if i not in ps and not any(int(r) in used for r in groups[i][0])]
            chunk = min(chunk * 2, 256)
        else:
            if len(pick) == 1:
                pending = [i for i in pending if i != pick[0]]
            chunk = max(1, chunk // 4)
    return applied


# ---------------------------------------------------------------------------------------------------------------
# Faster pricing (same exact formula as flipcost.Coster.two_body for dE2, dE_gap, dLambda_1; no error_1 term):
# the T-part uses Z = Tp Y^T Wm (2926 x 352) instead of the full new row of A, and the self term
# y'^T Tp y' = A_bb + 2 dy.TY_b + dy^T Tp dy with the last (small) term from a rank-RK eigen-factorisation of Tp.
# Only for ranking/shortlists: every acceptance is on the exact pinned J of the full model.
_TPF = {}


def tp_factor(ref, rk):
    if rk not in _TPF:
        e, Q = np.linalg.eigh(ref.Tp)
        o = np.argsort(-np.abs(e))[:rk]
        _TPF[rk] = (Q[:, o] * np.sqrt(np.abs(e[o]))[None, :], np.sign(e[o]))
    return _TPF[rk]


class FastCoster(Coster):
    RK = 1000

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        m = self.m
        self.Z = m.ref.Tp @ (m.Y.T @ self.Wm)
        self.AW = m.A @ self.Wm
        self.Qe, self.sg = tp_factor(m.ref, self.RK)
        self.Adiag = np.diag(m.A).copy()

    def two_body(self, rows, newV):
        m = self.m; ref = m.ref
        Ynew = ref.pack(newV)
        TYo = m.TY[rows]
        dY = Ynew - m.Y[rows]
        cross_old = np.einsum('ij,ij->i', Ynew, TYo)
        P = dY @ self.Qe
        aSelf = self.Adiag[rows] + 2 * np.einsum('ij,ij->i', dY, TYo) + (P * P) @ self.sg
        wb = self.Wm[rows]
        WdA = Ynew @ self.Z - self.AW[rows] + (aSelf - cross_old)[:, None] * wb
        dAii = aSelf - self.Adiag[rows]
        ww = np.einsum('ij,ij->i', wb, wb)
        term_t = 2 * np.einsum('ij,ij->i', wb, WdA) - dAii * ww
        idx = np.arange(len(rows))
        kNew = (newV @ m.U.T) ** 2
        kNew[idx, rows] = 1.0
        dK = kNew - m.K[rows]
        dK[idx, rows] = 0.0
        s = dK @ self.Wm
        gs = s @ self.g
        term_g = 4 * np.einsum('ij,ij->i', wb, gs) + 2 * (ww * np.einsum('ij,ij->i', s, s) + np.einsum('ij,ij->i', wb, s) ** 2)
        dE2 = term_g - 2 * term_t
        cb = self.coef[rows]
        pn = newV @ self.phi; po = m.U[rows] @ self.phi
        dlam = -cb[:, None] * (pn ** 2 - po ** 2)
        dLam1 = (dlam * np.sign(self.lam)[None, :]).sum(1)
        dEgap = ((np.sign(self.lam) - 1)[None, :] * dlam).sum(1)
        return dE2, None, dEgap, dLam1
