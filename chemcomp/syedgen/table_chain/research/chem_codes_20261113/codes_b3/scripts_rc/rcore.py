# Copyright 2026 Syed Asad Ali. Apache-2.0. Credits: Opus and Astra.
"""REROUND core (pure numpy, own code): exact error_2 of a DF-THC table, analytic gradients in the tree angles
and the weights, Gauss-Newton diagonals, L-BFGS refit.  Same definitions as the official verifier
(dfthcsos/scoreinfra/dfthc_math.py): theta/pi = word / 2^(brot-1) on the Givens tree, error_2 = ||sum X(x)X - T||_F
with T = tei + (S(x)I + I(x)S)/2 and the baseline shift S.  The official evaluate_dfthc_angle_words is the judge.
"""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

VER = '/Users/asad.ali/Quantum-Kaggle/data/competition/verifiers'
HERE = Path('/Users/asad.ali/Quantum-Kaggle/research/chem_brot7_20261112/agents/reround')
CACHE = HERE / 'cache' / 'ref_packed.npz'
N = 76
M1 = N - 1
IL = np.tril_indices(N)
SM = np.sqrt(np.where(IL[0] == IL[1], 1.0, 2.0))


def official_modules():
    if VER not in sys.path:
        sys.path.insert(0, VER)
    from dfthcsos.scoreinfra import dfthc_math, reference
    return dfthc_math, reference


class Ref:
    """Packed target T (lower triangle, sqrt(multiplicity) weights) so that <M, N>_F = m . n."""

    def __init__(self):
        if CACHE.exists():
            z = np.load(CACHE)
            self.Tp, self.T2 = z['Tp'], float(z['T2'])
            return
        dm, rf = official_modules()
        ref = rf.load_reference(rf.check_fcidump())
        sh = rf.load_fixed_shifts()
        S = np.asarray(dm.symmetric_from_lower(sh['Hsym_lower'], N), dtype=np.float64)
        tei = np.asarray(ref['tei'], dtype=np.float64)
        T = tei[IL[0], IL[1]][:, IL[0], IL[1]].copy()
        eye = (IL[0] == IL[1]).astype(np.float64)
        Sp = S[IL]
        T += 0.5 * (Sp[:, None] * eye[None, :] + eye[:, None] * Sp[None, :])
        T = SM[:, None] * T * SM[None, :]
        self.Tp, self.T2 = np.ascontiguousarray(T), float(np.sum(T * T))
        CACHE.parent.mkdir(parents=True, exist_ok=True)
        np.savez(CACHE, Tp=self.Tp, T2=self.T2)


def log_depth_tree(n: int = N) -> np.ndarray:
    edges, level, depth = [], [0], 0
    while len(edges) < n - 1:
        nxt = []
        for label in level:
            nxt.append(label)
            right = label + (1 << depth)
            if right < n:
                edges.append((label, right))
                nxt.append(right)
        level, depth = nxt, depth + 1
    return np.asarray(edges, dtype=np.int64)


def signed_angles(vectors, edges):
    """theta/pi in [-1/2, 1/2) such that the tree maps e_0 to each row up to a global sign."""
    a = np.array(vectors, dtype=np.float64)
    a /= np.linalg.norm(a, axis=1, keepdims=True)
    theta = np.zeros((len(a), len(edges)))
    for t in range(len(edges) - 1, -1, -1):
        p, q = edges[t]
        s = np.where(a[:, p] > 0, 1.0, np.where(a[:, p] < 0, -1.0, np.where(a[:, q] > 0, -1.0, 1.0)))
        theta[:, t] = np.arctan2(s * a[:, q], s * a[:, p])
        a[:, p] = s * np.hypot(a[:, p], a[:, q])
        a[:, q] = 0.0
    return theta / np.pi


def decode(th, edges, want_mass=False):
    """th (M,75) in units of pi -> unit vectors (M,N); also cos, sin and (optionally) the mass each rotation acts on."""
    c, s = np.cos(np.pi * th), np.sin(np.pi * th)
    v = np.zeros((th.shape[0], N))
    v[:, 0] = 1.0
    mass = np.zeros_like(th) if want_mass else None
    for k, (p, q) in enumerate(edges):
        a, b = v[:, p].copy(), v[:, q].copy()
        v[:, p] = c[:, k] * a - s[:, k] * b
        v[:, q] = s[:, k] * a + c[:, k] * b
        if want_mass:
            mass[:, k] = a * a + b * b
    return v, c, s, mass


def decode_grad(v, c, s, edges, g):
    """Reverse sweep: g = dE/dv (M,N) -> dE/dth (M,75), th in units of pi."""
    v, g = v.copy(), g.copy()
    out = np.zeros_like(c)
    for k in range(len(edges) - 1, -1, -1):
        p, q = edges[k]
        vp, vq, gp, gq = v[:, p].copy(), v[:, q].copy(), g[:, p].copy(), g[:, q].copy()
        out[:, k] = np.pi * (gq * vp - gp * vq)
        v[:, p], v[:, q] = c[:, k] * vp + s[:, k] * vq, -s[:, k] * vp + c[:, k] * vq
        g[:, p], g[:, q] = c[:, k] * gp + s[:, k] * gq, -s[:, k] * gp + c[:, k] * gq
    return out


def tangents(th, edges):
    """du/dth_t for every row and angle: (M, 75, N), th in units of pi."""
    v, c, s, _ = decode(th, edges)
    M = th.shape[0]
    # state right after rotation t is needed: recompute forward, storing post-rotation (vp, vq)
    T = np.zeros((M, len(edges), N))
    w = np.zeros((M, N)); w[:, 0] = 1.0
    for t, (p, q) in enumerate(edges):
        a, b = w[:, p].copy(), w[:, q].copy()
        w[:, p] = c[:, t] * a - s[:, t] * b
        w[:, q] = s[:, t] * a + c[:, t] * b
        T[:, t, p] = -np.pi * w[:, q]
        T[:, t, q] = np.pi * w[:, p]
        # all earlier tangents pass through this rotation too (only t' < t have support on p, q so far)
        if t:
            a, b = T[:, :t, p].copy(), T[:, :t, q].copy()
            T[:, :t, p] = c[:, t, None] * a - s[:, t, None] * b
            T[:, :t, q] = s[:, t, None] * a + c[:, t, None] * b
    return v, T


def pack(u):
    return u[..., IL[0]] * u[..., IL[1]] * SM


def unpack_sym(x):
    """packed (..., 2926) with sqrt(m) weights -> symmetric (..., N, N)."""
    out = np.zeros(x.shape[:-1] + (N, N))
    val = x / SM
    out[..., IL[0], IL[1]] = val
    out[..., IL[1], IL[0]] = val
    return out


class Problem:
    """error_2 for a table of shape (Rr, B, C) against a packed target Tp (T2 = ||Tp||^2).
    For one group with the other groups fixed, pass Tp = T - A_o^T A_o."""

    def __init__(self, Tp, T2, shape, edges, scale):
        self.Tp, self.T2, self.shape, self.edges, self.scale = Tp, T2, shape, edges, float(scale)
        self.nfev = 0

    def build_A(self, u, w):
        Rr, B, C = self.shape
        P = pack(u).reshape(Rr, B, -1)
        A = np.stack([w[r].T @ P[r] for r in range(Rr)])
        return P, A.reshape(Rr * C, -1)

    def error2_exact(self, th, w):
        u = decode(th.reshape(-1, M1), self.edges)[0]
        _, A = self.build_A(u, w)
        res = A.T @ A - self.Tp
        return float(np.linalg.norm(res))

    def fg(self, th, w):
        """returns eps (Ha), d eps/d th (units of pi), d eps/d w."""
        Rr, B, C = self.shape
        self.nfev += 1
        th2 = th.reshape(-1, M1)
        u, c, s, _ = decode(th2, self.edges)
        P, A = self.build_A(u, w)
        G = A @ A.T
        TA = A @ self.Tp
        E2 = float(np.sum(G * G) - 2.0 * np.sum(A * TA) + self.T2)
        gA = (4.0 * (G @ A - TA)).reshape(Rr, C, -1)
        gw = np.stack([P[r] @ gA[r].T for r in range(Rr)])
        gP = np.concatenate([w[r] @ gA[r] for r in range(Rr)]) * SM
        S = np.zeros((u.shape[0], N, N))
        S[:, IL[0], IL[1]] = gP
        S[:, IL[1], IL[0]] += gP
        gu = np.einsum('mij,mj->mi', S, u)
        gth = decode_grad(u, c, s, self.edges, gu)
        eps = float(np.sqrt(max(E2, 1e-30)))
        return eps, gth.reshape(th.shape) / (2 * eps), gw / (2 * eps)

    def gn_diag(self, th, w):
        """Exact GN diagonals of error_2^2: angles (units of pi) and weights (round_coded's formulas)."""
        Rr, B, C = self.shape
        th2 = th.reshape(-1, M1)
        u, c, s, mass = decode(th2, self.edges, want_mass=True)
        P, A = self.build_A(u, w)
        A3 = A.reshape(Rr, C, -1)
        cth = np.zeros_like(th2)
        cw = np.zeros((Rr, B, C))
        ur = u.reshape(Rr, B, N)
        for r in range(Rr):
            gram = A3[r] @ A3[r].T
            z2 = np.einsum('bc,cd,bd->b', w[r], gram, w[r])
            X = unpack_sym(A3[r])                                   # (C, N, N)
            Xu = np.einsum('cij,bj->bci', X, ur[r])                 # (B, C, N)
            m = np.einsum('bc,bci->bi', w[r], Xu)                   # Z_b u_b
            dm = decode_grad(ur[r], c[r * B:(r + 1) * B], s[r * B:(r + 1) * B], self.edges, m)
            cth[r * B:(r + 1) * B] = 4 * (np.pi ** 2) * mass[r * B:(r + 1) * B] * z2[:, None] + 8 * dm ** 2
            uXu = np.einsum('bci,bi->bc', Xu, ur[r])
            cw[r] = 2 * np.diag(gram)[None, :] + 2 * uXu ** 2
        return cth.reshape(th.shape), cw, mass.reshape(th.shape)


def lbfgs(P: Problem, theta, w, frozen, qsteps, iters, refit_theta=True, floor_rel=1e-6, maxcor=30):
    """round_coded.lbfgs: L-BFGS-B on the free angles and w, variables scaled by 1/sqrt(GN diagonal). Objective mHa."""
    fflat = frozen.ravel()
    free = np.flatnonzero(~fflat) if refit_theta else np.array([], dtype=np.int64)
    base = theta.ravel().copy()
    base[fflat] = qsteps.ravel()[fflat] / P.scale
    nf = len(free)
    cth, cw, _ = P.gn_diag(base.reshape(theta.shape), w)
    cw = cw.ravel()
    swv = 1 / np.sqrt(np.maximum(cw, floor_rel * cw.max()))
    if nf:
        ct = cth.ravel()[free] / P.scale ** 2
        sth = 1 / np.sqrt(np.maximum(ct, floor_rel * ct.max()))
    else:
        sth = np.ones(0)

    def unpack(x):
        th = base.copy()
        th[free] = x[:nf] * sth / P.scale
        return th.reshape(theta.shape), (x[nf:] * swv).reshape(w.shape)

    def fun(x):
        th, ww = unpack(x)
        eps, gth, gw = P.fg(th, ww)
        g = np.concatenate([gth.ravel()[free] * sth / P.scale, gw.ravel() * swv])
        return 1e3 * eps, 1e3 * g

    x0 = np.concatenate([theta.ravel()[free] * P.scale / sth, w.ravel() / swv])
    res = minimize(fun, x0, jac=True, method='L-BFGS-B',
                   options={'maxiter': iters, 'maxfun': 2 * iters, 'maxcor': maxcor, 'ftol': 1e-15, 'gtol': 1e-12,
                            'maxls': 40})
    th, ww = unpack(res.x)
    return th, ww, res


def load_start(path, edges):
    z = np.load(path)
    U, w = np.asarray(z['U'], np.float64), np.asarray(z['W'], np.float64)
    U = U / np.linalg.norm(U, axis=-1, keepdims=True)
    th = signed_angles(U.reshape(-1, N), edges)
    return U, w, th


def group_problem(R: Ref, th, w, g, edges, scale):
    """Problem for group g alone with the other groups fixed at (th, w): target T - A_o^T A_o."""
    Rr, B, C = w.shape
    full = Problem(R.Tp, R.T2, (Rr, B, C), edges, scale)
    u = decode(th.reshape(-1, M1), edges)[0]
    _, A = full.build_A(u, w)
    keep = np.ones(Rr * C, bool)
    keep[g * C:(g + 1) * C] = False
    Ao = A[keep]
    Tg = R.Tp - Ao.T @ Ao
    return Problem(Tg, float(np.sum(Tg * Tg)), (1, B, C), edges, scale)
