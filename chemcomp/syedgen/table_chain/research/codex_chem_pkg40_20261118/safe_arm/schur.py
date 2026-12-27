# Copyright 2026 Syed Asad Ali. Licensed under Apache-2.0. Credits: Syed Asad Ali, working with a team of AI agents (GPT-6 Astra Pro, Gemini 4 Argon, Fable 5.2, Mythos 5.2 and Opus 5.5), with Claude Science supporting the research.
"""Numerical kernels copied from the team's own kit, with no CLI or import-time file access."""
from __future__ import annotations
from local import own
import gc
import time
from typing import Any
import numpy as np
from scipy.optimize import linear_sum_assignment, lsq_linear
from dfthcsos.scoreinfra import dfthc_math, reference
from dfthcsos.verify import E_GAP_FLOOR
def lambda_slack_breakdown(
    words: np.ndarray,
    w_ten: np.ndarray,
    h2_i: np.ndarray,
    edges: np.ndarray,
    ref_dict: dict[str, Any],
    s_mat: np.ndarray,
    beta_1: float,
) -> dict[str, float]:
    """Exact verifier-consistent lambda_eff floor & slack breakdown (matches lam_floor_check.py)."""
    w_off = h2_i - w_ten.sum(axis=1)  # inp.W in verifier notation
    met = dfthc_math.evaluate_dfthc_angle_words(
        words, w_ten, w_off, s_mat, beta_1, ref_dict, brot=8, tree_edges=edges, energy_upper=reference.UPPER_ENERGY
    )
    vec = dfthc_math.reconstruct_u_vectors(np.asarray(words, dtype=np.float64) / 128.0, edges)
    vec = np.asarray(vec, dtype=np.float64)
    vec /= np.linalg.norm(vec, axis=1, keepdims=True)
    _, ub = dfthc_math.split_u_vectors(vec, w_ten)
    x_rc = dfthc_math.reconstruct_x(ub, w_ten)
    x_rc = np.tril(x_rc) + np.swapaxes(np.tril(x_rc, k=-1), -1, -2)
    h1p = dfthc_math.build_h1_prime(ref_dict["h1_thc"], s_mat, beta_1, int(ref_dict["electrons"]), w_off, x_rc)
    ev = np.linalg.eigvalsh(h1p)
    nu = float(-ev[ev < 0.0].sum())
    pos_eig = float(ev[ev > 0.0].sum())
    lh2 = float(dfthc_math.lambda_h2(w_ten, w_off))
    qw2 = 0.25 * float(np.sum(w_off * w_off))
    sign_mixing = float(lh2 - qw2)
    k_const = float(reference.UPPER_ENERGY - ref_dict["ecore"] + int(ref_dict["electrons"]) * beta_1)
    hard_floor = float(np.sqrt(-k_const * E_GAP_FLOOR))
    return {
        "K_Ha": k_const,
        "hard_lambda_floor": hard_floor,
        "nu_Ha": nu,
        "pos_eig_Ha": pos_eig,
        "lambda_h2_Ha": lh2,
        "quarter_Woff2_Ha": qw2,
        "sign_mixing_Ha": sign_mixing,
        "total_Lambda_slack_Ha": pos_eig + sign_mixing,
        "Lambda": float(met["Lambda"]),
        "E_gap": float(met["E_gap"]),
        "error_1_mHa": float(met["error_1"]) * 1e3,
        "error_2_mHa": float(met["error_2"]) * 1e3,
        "e2_sq_mHa2": (float(met["error_2"]) * 1e3) ** 2,
        "lambda_eff": float(met["lambda_eff"]),
        "gap_in_domain": bool(met["gap_in_domain"]),
    }


def orthogonal_column_designmix(w_in: np.ndarray, h2_in: np.ndarray, sweeps: int = 8, seed: int = 42) -> tuple[np.ndarray, np.ndarray]:
    """Exact Gauge-Invariant Orthogonal Copy-Column Rotation within each group r = 0..7!
    Let M_r = [w_r ; w_off_r] of shape (B + 1, C). Any orthogonal C x C rotation M_r' = M_r @ O_r
    keeps:
      - sum_c w_{r,b,c} w_{r,b',c}  ==>  sum_{r,c} X_{rc} (x) X_{rc} (error_2 100% invariant!)
      - sum_c w_{r,b,c} w_off_{r,c} ==>  h1_prime & error_1 100% invariant!
      - sum_c w_off_{r,c}^2         ==>  E_SOS & E_gap 100% invariant!
    WHILE changing lambda_h2 = 1/4 sum_{r,c} (||w_{r,:,c}||_1 + |w_off_{r,c}|)^2 (sign mixing)!
    Performs exact 1D Givens-angle line search over all C*(C-1)/2 column pairs per group.
    """
    rng = np.random.default_rng(seed)
    w = w_in.astype(np.float64).copy()
    h2 = h2_in.astype(np.float64).copy()
    r_dim, b_dim, c_dim = w.shape
    grid = np.linspace(-0.25 * np.pi, 0.25 * np.pi, 65)
    cg = np.cos(grid)
    sg = np.sin(grid)

    for r in range(r_dim):
        mat = np.vstack([w[r], h2[r : r + 1]])  # (144, 44): sum(|col|)^2 == 4 * lambda_h2_rc!
        for sw in range(sweeps):
            pairs = [(i, j) for i in range(c_dim) for j in range(i + 1, c_dim)]
            rng.shuffle(pairs)
            improved = False
            for i, j in pairs:
                ci = mat[:, i]
                cj = mat[:, j]
                cur_val = float(np.sum(np.abs(ci)) ** 2 + np.sum(np.abs(cj)) ** 2)
                # Vectorized 65-point exact evaluation + golden-section refine around best grid angle!
                ri = ci[:, None] * cg[None, :] - cj[:, None] * sg[None, :]
                rj = ci[:, None] * sg[None, :] + cj[:, None] * cg[None, :]
                vals = np.sum(np.abs(ri), axis=0) ** 2 + np.sum(np.abs(rj), axis=0) ** 2
                bi = int(np.argmin(vals))
                th_lo = grid[max(0, bi - 1)]
                th_hi = grid[min(len(grid) - 1, bi + 1)]
                # 14-step golden section search on [th_lo, th_hi]
                invphi = (np.sqrt(5.0) - 1.0) / 2.0
                x1 = th_hi - invphi * (th_hi - th_lo)
                x2 = th_lo + invphi * (th_hi - th_lo)

                def _f_ang(th: float) -> float:
                    c, s = np.cos(th), np.sin(th)
                    return float(np.sum(np.abs(ci * c - cj * s)) ** 2 + np.sum(np.abs(ci * s + cj * c)) ** 2)

                f1, f2 = _f_ang(x1), _f_ang(x2)
                for _ in range(14):
                    if f1 < f2:
                        th_hi, x2, f2 = x2, x1, f1
                        x1 = th_hi - invphi * (th_hi - th_lo)
                        f1 = _f_ang(x1)
                    else:
                        th_lo, x1, f1 = x1, x2, f2
                        x2 = th_lo + invphi * (th_hi - th_lo)
                        f2 = _f_ang(x2)
                th_best = x1 if f1 < f2 else x2
                f_best = min(f1, f2)
                if f_best < cur_val - 1e-12:
                    cb, sb = np.cos(th_best), np.sin(th_best)
                    ni = ci * cb - cj * sb
                    nj = ci * sb + cj * cb
                    mat[:, i] = ni
                    mat[:, j] = nj
                    improved = True
            if not improved:
                break
        w[r] = mat[:b_dim]
        h2[r] = mat[b_dim]

    return w, h2


class SchurActiveFaceEngine:
    """Clean-room DF-THC Corank-k Schur-Complement + Active-Orthant-Zero-Set Reduced-Gradient L-BFGS."""

    def __init__(self, words: np.ndarray, edges: np.ndarray, w_init: np.ndarray, h2_init: np.ndarray, ref_dict: dict, tp_mat: np.ndarray, s_mat: np.ndarray, beta: float):
        self.words = words.astype(np.int64).copy()
        self.edges = edges.astype(np.int64).copy()
        self.ref = ref_dict
        self.tp = tp_mat
        self.s_mat = s_mat
        self.beta = float(beta)
        self.electrons = int(ref_dict["electrons"])
        self.ecore = float(ref_dict["ecore"])
        self.e_upper = float(reference.UPPER_ENERGY)

        self.w_shape = w_init.shape  # (8, 143, 44)
        self.h_shape = h2_init.shape  # (8, 44)
        self.r_dim, self.b_dim, self.c_dim = self.w_shape
        self.n_w = w_init.size
        self.n_h = h2_init.size

        u_all = dfthc_math.reconstruct_u_vectors(self.words / 128.0, self.edges)
        u_all /= np.linalg.norm(u_all, axis=1, keepdims=True)
        self.v_one = u_all[:76].copy()
        self.u_two = u_all[76:].reshape(self.r_dim, self.b_dim, 76).copy()
        self.u_two_2d = np.ascontiguousarray(self.u_two.reshape(self.r_dim * self.b_dim, 76))

        self.h1_const = dfthc_math.build_h1_prime(
            ref_dict["h1_thc"],
            s_mat,
            self.beta,
            self.electrons,
            np.zeros(self.h_shape, dtype=np.float64),
            np.zeros((self.r_dim, self.c_dim, 76, 76), dtype=np.float64),
        )

        ii, jj = np.triu_indices(76)
        ps = np.where(ii == jj, 1.0, np.sqrt(2.0))
        self.p_pair = self.u_two[:, :, ii] * self.u_two[:, :, jj] * ps[None, None, :]  # (8, 143, 2926)
        p_all_2d = self.p_pair.reshape(self.r_dim * self.b_dim, 2926)
        gram_4d = (p_all_2d @ p_all_2d.T).reshape(self.r_dim, self.b_dim, self.r_dim, self.b_dim)
        self.gram_blocks = np.ascontiguousarray(gram_4d.transpose(2, 0, 1, 3)).reshape(
            self.r_dim, self.r_dim * self.b_dim, self.b_dim
        )

        self.w_ref = w_init.astype(np.float64).copy()
        self.f_ref = np.empty((self.r_dim * self.c_dim, 2926), dtype=np.float64)
        self.g_ref = np.empty((self.r_dim * self.c_dim, self.r_dim * self.c_dim), dtype=np.float64)
        self.pf_ref = np.empty((self.r_dim, self.b_dim, self.r_dim * self.c_dim), dtype=np.float64)
        self.e2_ref_sq = 0.0
        self.k_ref = np.empty((self.r_dim, self.c_dim, self.b_dim), dtype=np.float64)
        self.r_pair_ref = np.empty((self.r_dim, self.b_dim, self.b_dim), dtype=np.float64)
        self.recenter_gram(self.w_ref)

        self.q_null = np.empty((76, 0), dtype=np.float64)
        self.q_range = np.eye(76, dtype=np.float64)
        self.update_schur_chart(self.pack_vec(w_init, h2_init))

    def pack_vec(self, w: np.ndarray, h2: np.ndarray) -> np.ndarray:
        return np.concatenate([w.ravel(), h2.ravel()])

    def unpack_vec(self, theta: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return theta[: self.n_w].reshape(self.w_shape), theta[self.n_w :].reshape(self.h_shape)

    def _pack_wa_grad(self, gw: np.ndarray, ga: np.ndarray) -> np.ndarray:
        return np.concatenate([(gw - ga[:, None, :]).ravel(), ga.ravel()])

    def recenter_gram(self, w_anchor: np.ndarray) -> None:
        self.w_ref = w_anchor.copy()
        f3 = np.einsum("rbc,rbp->rcp", self.w_ref, self.p_pair)
        self.f_ref = f3.reshape(self.r_dim * self.c_dim, 2926)
        self.g_ref = self.f_ref @ self.f_ref.T
        p_2d = self.p_pair.reshape(self.r_dim * self.b_dim, 2926)
        self.pf_ref = np.ascontiguousarray((p_2d @ self.f_ref.T).reshape(self.r_dim, self.b_dim, self.r_dim * self.c_dim))
        res0 = self.f_ref.T @ self.f_ref - self.tp
        self.e2_ref_sq = float(np.sum(res0 * res0))
        for r in range(self.r_dim):
            pr_res = self.p_pair[r] @ res0
            self.k_ref[r] = f3[r] @ pr_res.T
            self.r_pair_ref[r] = pr_res @ self.p_pair[r].T
        del res0
        gc.collect()

    def eval_e2(self, w: np.ndarray, need_grad: bool = True) -> tuple[float, np.ndarray | None]:
        dw = w - self.w_ref
        nc = self.r_dim * self.c_dim
        g_dw = np.empty((self.r_dim, self.r_dim * self.b_dim, self.c_dim), dtype=np.float64)
        for s in range(self.r_dim):
            g_dw[s] = self.gram_blocks[s] @ dw[s]
        g_dw_3 = np.ascontiguousarray(g_dw.transpose(1, 0, 2)).reshape(self.r_dim, self.b_dim, nc)

        g_dd = np.empty((self.r_dim, self.c_dim, nc), dtype=np.float64)
        g_0d_t = np.empty((self.r_dim, self.c_dim, nc), dtype=np.float64)
        for r in range(self.r_dim):
            g_dd[r] = dw[r].T @ g_dw_3[r]
            g_0d_t[r] = dw[r].T @ self.pf_ref[r]
        g_dd_2 = g_dd.reshape(nc, nc)
        g_0d = g_0d_t.reshape(nc, nc).T
        m2 = g_0d + g_dd_2
        q4 = float(np.sum(self.g_ref * g_dd_2) + 2.0 * np.sum(g_0d * m2.T) + np.sum(g_dd_2 * (self.g_ref + g_0d + m2.T)))
        q12 = 0.0
        for r in range(self.r_dim):
            q12 += 2.0 * float(np.sum(self.k_ref[r].T * dw[r])) + float(np.sum(dw[r] * (self.r_pair_ref[r] @ dw[r])))
        val = max(0.0, self.e2_ref_sq + 2.0 * q12 + q4)
        if not need_grad:
            return val, None
        m12 = (self.g_ref + g_0d.T) + m2
        m2_r = m2.reshape(self.r_dim, self.c_dim, nc)
        m12_r = m12.reshape(self.r_dim, self.c_dim, nc)
        gw = np.empty_like(w)
        for r in range(self.r_dim):
            gw[r] = 4.0 * (self.k_ref[r].T + self.r_pair_ref[r] @ dw[r] + self.pf_ref[r] @ m2_r[r].T + g_dw_3[r] @ m12_r[r].T)
        return val, np.concatenate([gw.ravel(), np.zeros(self.n_h, dtype=np.float64)])

    def build_h1p(self, w: np.ndarray, a: np.ndarray) -> np.ndarray:
        coef = (w * a[:, None, :]).sum(axis=2).ravel()
        return self.h1_const - (self.u_two_2d * coef[:, None]).T @ self.u_two_2d

    def _pullback_h1p(self, sym_m: np.ndarray, w: np.ndarray, a: np.ndarray, add_ga: np.ndarray | None = None) -> np.ndarray:
        quad = ((self.u_two_2d @ sym_m) * self.u_two_2d).sum(axis=1).reshape(self.r_dim, self.b_dim)
        gw = -quad[:, :, None] * a[:, None, :]
        ga = -np.matmul(quad[:, None, :], w)[:, 0, :]
        if add_ga is not None:
            ga = ga + add_ga
        return self._pack_wa_grad(gw, ga)

    def update_schur_chart(self, theta: np.ndarray, eig_tol: float = 1e-5) -> int:
        w, h2 = self.unpack_vec(theta)
        a = h2 - w.sum(axis=1)
        ev, eigvecs = np.linalg.eigh(self.build_h1p(w, a))
        mask0 = np.abs(ev) < eig_tol
        self.q_null = eigvecs[:, mask0].copy()
        self.q_range = eigvecs[:, ~mask0].copy()
        return int(mask0.sum())

    def schur_constraints(self, theta: np.ndarray, need_grad: bool = True) -> tuple[np.ndarray, np.ndarray | None]:
        k = self.q_null.shape[1]
        if k == 0:
            return np.empty(0, dtype=np.float64), (np.empty((0, theta.size), dtype=np.float64) if need_grad else None)
        w, h2 = self.unpack_vec(theta)
        a = h2 - w.sum(axis=1)
        h_mat = self.build_h1p(w, a)
        blk_00 = self.q_null.T @ h_mat @ self.q_null
        blk_10 = self.q_range.T @ h_mat @ self.q_null
        blk_11 = self.q_range.T @ h_mat @ self.q_range
        inv_10 = np.linalg.solve(blk_11, blk_10)
        s_comp = blk_00 - blk_10.T @ inv_10
        ri, ci = np.triu_indices(k)
        wt = np.where(ri == ci, 1.0, np.sqrt(2.0))
        c_vals = s_comp[ri, ci] * wt
        if not need_grad:
            return c_vals, None
        dressed = self.q_null - self.q_range @ inv_10  # (76, k)
        proj = self.u_two @ dressed  # (8, 143, k)
        rows = []
        for idx_l, idx_r, sc in zip(ri, ci, wt):
            uv = proj[:, :, idx_l] * proj[:, :, idx_r] * sc
            gw = -uv[:, :, None] * a[:, None, :]
            ga = -np.matmul(uv[:, None, :], w)[:, 0, :]
            rows.append(self._pack_wa_grad(gw, ga))
        return c_vals, np.vstack(rows)

    def eval_state(self, theta: np.ndarray, smooth_w: float = 0.0, need_grad: bool = True) -> dict[str, Any]:
        w, h2 = self.unpack_vec(theta)
        a = h2 - w.sum(axis=1)
        e2_sq, g_e2 = self.eval_e2(w, need_grad=need_grad)
        h1p = self.build_h1p(w, a)
        ev, u_eig = np.linalg.eigh(h1p)
        _, match_col = linear_sum_assignment(-np.abs(self.v_one @ u_eig))
        u_m = u_eig[:, match_col]
        ev_m = ev[match_col]
        res1 = (self.v_one.T * ev_m) @ self.v_one - h1p
        e1_sq = float(np.sum(res1 * res1))

        lam1 = float(np.sum(np.abs(ev)))
        z_rc = np.abs(w).sum(axis=1) + np.abs(h2)
        lam2 = 0.25 * float(np.sum(z_rc * z_rc))
        lam_tot = lam1 + lam2
        e_sos = float(self.ecore - self.electrons * self.beta - (lam1 - float(np.sum(ev))) - 0.5 * float(np.sum(a * a)))
        e_gap = float(self.e_upper - e_sos)
        lam_eff = float(np.sqrt(max(0.0, e_gap * (2.0 * lam_tot - e_gap))))

        m = {
            "error_1": float(np.sqrt(max(0.0, e1_sq))),
            "error_2": float(np.sqrt(max(0.0, e2_sq))),
            "e1_sq": e1_sq,
            "e2_sq": e2_sq,
            "Lambda": lam_tot,
            "E_SOS": e_sos,
            "E_gap": e_gap,
            "lambda_eff": lam_eff,
            "gap_in_domain": bool(0.0 < e_gap <= 2.0 * lam_tot),
        }
        if not need_grad:
            return {"metrics": m, "ev": ev}

        if smooth_w == 0.0:
            shift = 0.0
            sgn_ev = np.sign(ev)
        else:
            hyp = np.sqrt(ev * ev + smooth_w * smooth_w)
            shift = float(np.sum(hyp - np.abs(ev)))
            sgn_ev = ev / hyp

        s_lam = lam_tot + shift
        s_gap = e_gap + shift
        s_leff = float(np.sqrt(max(1e-30, s_gap * (2.0 * s_lam - s_gap))))

        diag_r1 = (self.v_one @ res1 * self.v_one).sum(axis=1)
        g_e1 = self._pullback_h1p(2.0 * (-res1 + (u_m * diag_r1) @ u_m.T), w, a)
        g_lam1 = self._pullback_h1p((u_eig * sgn_ev) @ u_eig.T, w, a)
        g_lam2 = np.concatenate([(0.5 * z_rc[:, None, :] * np.sign(w)).ravel(), (0.5 * z_rc * np.sign(h2)).ravel()])
        g_gap = self._pullback_h1p((u_eig * (sgn_ev - 1.0)) @ u_eig.T, w, a, add_ga=a)

        g_leff = (s_gap * (g_lam1 + g_lam2) + (s_lam - s_gap) * g_gap) / s_leff
        l1_pen = (s_gap / s_leff) * np.concatenate(
            [np.broadcast_to(0.5 * z_rc[:, None, :], self.w_shape).ravel(), (0.5 * z_rc).ravel()]
        )
        sc_val, sc_jac = self.schur_constraints(theta, need_grad=True)
        jac = np.vstack([g_e2, g_e1, g_gap, sc_jac])
        return {"metrics": m, "grad": g_leff, "jac": jac, "l1_pen": l1_pen, "schur_val": sc_val}


def run_schur_active_face_refit(
    engine: SchurActiveFaceEngine,
    theta_start: np.ndarray,
    budget_seconds: float = 150.0,
    err_cap: float = 0.019999988,
    gap_floor: float = 3.914898003,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Run two-stage Active-Orthant + Schur-Complement Reduced-Gradient L-BFGS (m=64)."""
    t0 = time.monotonic()
    deadline = t0 + budget_seconds
    cap_sq = err_cap ** 2

    w0, h0 = engine.unpack_vec(theta_start)
    col_scale = engine.pack_vec(
        np.full_like(w0, max(1e-6, float(np.sqrt(np.mean(w0 * w0))))),
        np.full_like(h0, max(1e-6, float(np.sqrt(np.mean(h0 * h0))))),
    )

    def feasible_check(m: dict[str, Any]) -> bool:
        return (
            m["error_1"] <= 0.01999999
            and m["error_2"] <= 0.01999999
            and m["E_gap"] >= 3.914898 + 1e-9
            and m["Lambda"] > 49.0
            and m["gap_in_domain"]
        )

    def restore_manifold(
        th_in: np.ndarray,
        active_mask: np.ndarray,
        target_e1_sq: float,
        target_e2_sq: float | None = None,
        target_gap: float | None = None,
        relax_feasible: bool = False,
    ) -> tuple[np.ndarray, dict[str, Any]] | None:
        t_e2 = cap_sq if target_e2_sq is None else target_e2_sq
        t_gap = gap_floor if target_gap is None else target_gap
        n_sc = engine.q_null.shape[1] * (engine.q_null.shape[1] + 1) // 2
        tols = np.r_[1e-15, 1e-15, 2e-12, np.full(n_sc, 1e-12)]
        targets = np.r_[t_e2, target_e1_sq, t_gap, np.zeros(n_sc)]
        cur = th_in.copy()
        for _ in range(18):
            if time.monotonic() > deadline:
                return None
            st = engine.eval_state(cur, smooth_w=0.0, need_grad=True)
            m = st["metrics"]
            res_vec = np.r_[m["e2_sq"], m["e1_sq"], m["E_gap"], st["schur_val"]] - targets
            merit = float(np.max(np.abs(res_vec) / tols))
            if merit <= 1.0 and (relax_feasible or feasible_check(m)):
                return cur, m
            b_sub = (st["jac"] * col_scale)[:, active_mask]
            rn = np.maximum(np.linalg.norm(b_sub, axis=1), 1e-25)
            b_norm = b_sub / rn[:, None]
            step_sub = -col_scale[active_mask] * (b_norm.T @ np.linalg.lstsq(b_norm @ b_norm.T, res_vec / rn, rcond=1e-12)[0])
            max_step_norm = 2.0 if relax_feasible else 0.30
            if np.linalg.norm(step_sub) > max_step_norm or not np.isfinite(step_sub).all():
                return None
            accepted_ls = False
            for alpha_ls in (1.0, 0.5, 0.25, 0.125, 0.0625, 0.03125):
                cand = cur.copy()
                cand[active_mask] += alpha_ls * step_sub
                st_c = engine.eval_state(cand, smooth_w=0.0, need_grad=False)
                mc = st_c["metrics"]
                sc_c, _ = engine.schur_constraints(cand, need_grad=False)
                rc = np.r_[mc["e2_sq"], mc["e1_sq"], mc["E_gap"], sc_c] - targets
                merit_c = float(np.max(np.abs(rc) / tols))
                if merit_c <= 1.0 and (relax_feasible or feasible_check(mc)):
                    return cand, mc
                if merit_c < merit * 0.999:
                    cur = cand
                    accepted_ls = True
                    break
            if not accepted_ls:
                return None
        return None

    def reduced_stationarity(th_vec: np.ndarray, st: dict[str, Any]):
        free = np.abs(th_vec) > 1e-9
        b_all = st["jac"] * col_scale
        rn = np.maximum(np.linalg.norm(b_all[:, free], axis=1), 1e-25)
        a_lsq = b_all[:, free].T / rn
        n_sc = st["jac"].shape[0] - 3
        lb = np.r_[0.0, 0.0, -np.inf, np.full(n_sc, -np.inf)]
        ub = np.r_[np.inf, np.inf, 0.0, np.full(n_sc, np.inf)]
        sol = lsq_linear(a_lsq, -(st["grad"] * col_scale)[free], bounds=(lb, ub), tol=1e-12, lsq_solver="exact")
        lag = st["grad"] + (sol.x / rn) @ st["jac"]
        sm_part = lag - st["l1_pen"] * np.sign(th_vec)
        red = lag.copy()
        red[~free] = np.sign(sm_part[~free]) * np.maximum(np.abs(sm_part[~free]) - st["l1_pen"][~free], 0.0)
        return red, free, b_all

    def project_tangent(vec: np.ndarray, b_all: np.ndarray, mask: np.ndarray) -> np.ndarray:
        out = vec.copy()
        out[~mask] = 0.0
        a_sub = b_all[:, mask]
        rn = np.maximum(np.linalg.norm(a_sub, axis=1), 1e-25)
        a_sub = a_sub / rn[:, None]
        out[mask] -= a_sub.T @ np.linalg.lstsq(a_sub @ a_sub.T, a_sub @ out[mask], rcond=1e-12)[0]
        return out

    def lbfgs_two_loop(g_vec: np.ndarray, hist: list[tuple[np.ndarray, np.ndarray, float]]) -> np.ndarray:
        q = g_vec.copy()
        alphas = []
        for s_i, y_i, rho_i in reversed(hist):
            a_i = rho_i * float(s_i @ q)
            alphas.append(a_i)
            q -= a_i * y_i
        if hist:
            s_last, y_last, _ = hist[-1]
            yy = float(y_last @ y_last)
            if yy > 1e-30:
                q *= float(np.clip(float(s_last @ y_last) / yy, 1e-5, 1e5))
        for (s_i, y_i, rho_i), a_i in zip(hist, reversed(alphas)):
            q += s_i * (a_i - rho_i * float(y_i @ q))
        return q

    theta = theta_start.copy()
    st0 = engine.eval_state(theta, smooth_w=0.0, need_grad=False)
    m_cur = st0["metrics"]
    print(f"  [Schur Refit Start] leff={m_cur['lambda_eff']:.6f} e1={m_cur['error_1']*1e3:.5f} e2={m_cur['error_2']*1e3:.5f} gap={m_cur['E_gap']:.7f} nullity={engine.q_null.shape[1]}", flush=True)

    # Smoothly homotopy-ramp (e2_sq, e1_sq, E_gap) onto (cap_sq, cap_sq, gap_floor) so Gauss-Newton never jumps too far!
    e2_start, e1_start, gap_start = m_cur["e2_sq"], m_cur["e1_sq"], m_cur["E_gap"]
    if abs(e1_start - cap_sq) > cap_sq * 0.01 or abs(e2_start - cap_sq) > cap_sq * 0.01 or abs(gap_start - gap_floor) > 1e-5:
        for frac_ramp in (0.15, 0.30, 0.50, 0.70, 0.85, 1.0):
            tgt_e2 = e2_start + frac_ramp * (cap_sq - e2_start)
            tgt_e1 = e1_start + frac_ramp * (cap_sq - e1_start)
            tgt_gp = gap_start + frac_ramp * (gap_floor - gap_start)
            ans0 = restore_manifold(
                theta,
                np.abs(theta) > 1e-12,
                tgt_e1,
                target_e2_sq=tgt_e2,
                target_gap=tgt_gp,
                relax_feasible=(frac_ramp < 1.0),
            )
            if ans0 is not None:
                theta, m_cur = ans0
                engine.recenter_gram(engine.unpack_vec(theta)[0])
                engine.update_schur_chart(theta)

    ans_init = restore_manifold(theta, np.abs(theta) > 1e-12, cap_sq)
    if ans_init is not None:
        theta, m_cur = ans_init
        engine.recenter_gram(engine.unpack_vec(theta)[0])
        engine.update_schur_chart(theta)
        print(f"  [Manifold Restored] leff={m_cur['lambda_eff']:.6f} e1={m_cur['error_1']*1e3:.6f} e2={m_cur['error_2']*1e3:.6f} nullity={engine.q_null.shape[1]}", flush=True)

    hist: list[tuple[np.ndarray, np.ndarray, float]] = []
    max_hist = 64
    trust = 1.2e-3
    prev_pair = None
    consec_fail = 0
    accepted = 0
    iters = 0
    cyc = 0

    while time.monotonic() < deadline - 2.0:
        cyc += 1
        for phase in ("A", "B"):
            sub_steps = 55 if phase == "A" else 10
            b_mask: np.ndarray | None = None
            if phase == "B":
                if cyc % 3 == 0:
                    engine.recenter_gram(engine.unpack_vec(theta)[0])
                    engine.update_schur_chart(theta)
                    prev_pair = None
                tiny = (np.abs(theta) > 0.0) & (np.abs(theta) < 1e-11)
                if np.any(tiny):
                    cand_z = theta.copy()
                    cand_z[tiny] = 0.0
                    rz = restore_manifold(cand_z, np.abs(cand_z) > 1e-15, cap_sq)
                    if rz is not None and rz[1]["lambda_eff"] <= m_cur["lambda_eff"]:
                        theta, m_cur = rz
                        prev_pair = None

            for _ in range(sub_steps):
                if time.monotonic() >= deadline - 2.0:
                    break
                iters += 1
                sw = 0.0 if consec_fail < 4 else 1e-8
                st = engine.eval_state(theta, smooth_w=sw, need_grad=True)
                red, free, b_all = reduced_stationarity(theta, st)
                r_scaled = red * col_scale

                if phase == "B":
                    if b_mask is None:
                        b_mask = free.copy()
                        z_idx = np.flatnonzero(~free)
                        if z_idx.size > 0:
                            top_z = z_idx[np.argsort(-np.abs(r_scaled[z_idx]))[:160]]
                            b_mask[top_z] = True
                    else:
                        b_mask |= free
                    active = b_mask.copy()
                else:
                    active = free.copy()

                if prev_pair is not None:
                    p_th, p_r, p_sw, p_act = prev_pair
                    if p_sw == sw and np.array_equal(p_act, active):
                        s_vec = (theta - p_th) / col_scale
                        y_vec = r_scaled - p_r
                        sy = float(s_vec @ y_vec)
                        if sy > 1e-10 * float(np.linalg.norm(s_vec)) * float(np.linalg.norm(y_vec)) and sy > 1e-20:
                            hist.append((s_vec.copy(), y_vec.copy(), 1.0 / sy))
                            if len(hist) > max_hist:
                                hist = hist[-max_hist:]
                prev_pair = None

                raw_dir = -lbfgs_two_loop(r_scaled, hist)
                t_dir = project_tangent(raw_dir, b_all, active)
                if phase == "B":
                    for _ in range(3):
                        wrong = (~free) & active & (t_dir * r_scaled > 0.0)
                        if not np.any(wrong):
                            break
                        active[wrong] = False
                        t_dir = project_tangent(t_dir, b_all, active)

                dn = float(np.linalg.norm(t_dir))
                if dn < 1e-14:
                    hist.clear()
                    trust = max(trust, 2e-4)
                    break
                t_dir /= dn
                step_phys = t_dir * col_scale

                win = None
                win_step = 0.0
                for mult in (1.0, 0.4, 0.15, 0.05, 0.015, 0.005, 0.001, 0.00025):
                    if time.monotonic() >= deadline - 1.5:
                        break
                    st_len = trust * mult
                    cand = theta.copy()
                    cand[active] = theta[active] + st_len * step_phys[active]
                    crossed = free & active & (cand * np.sign(theta) < 0.0)
                    cand[crossed] = 0.0
                    ans = restore_manifold(cand, active & (np.abs(cand) > 1e-15), cap_sq)
                    if ans is not None and ans[1]["lambda_eff"] < m_cur["lambda_eff"] - 1e-13:
                        win = ans
                        win_step = st_len
                        break

                if win is not None:
                    prev_pair = (theta.copy(), r_scaled.copy(), sw, active.copy())
                    theta, m_cur = win
                    accepted += 1
                    consec_fail = 0
                    trust = min(0.05, max(1e-7, win_step * 1.6))
                else:
                    consec_fail += 1
                    trust = max(1e-8, trust * 0.35)
                    if consec_fail >= 6:
                        engine.recenter_gram(engine.unpack_vec(theta)[0])
                        engine.update_schur_chart(theta)
                        hist.clear()
                        prev_pair = None
                        trust = 2.5e-4
                        consec_fail = 0
                        break

                if iters % 40 == 0:
                    print(
                        f"  [Schur Iter {iters:4d} {phase}] acc={accepted:4d} leff={m_cur['lambda_eff']:.6f} "
                        f"e1={m_cur['error_1']*1e3:.6f} e2={m_cur['error_2']*1e3:.6f} zeros={int(np.sum(theta == 0.0))} ({time.monotonic()-t0:.1f}s)",
                        flush=True,
                    )

    engine.recenter_gram(engine.unpack_vec(theta)[0])
    final_m = engine.eval_state(theta, smooth_w=0.0, need_grad=False)["metrics"]
    return theta, {
        "iterations": iters,
        "accepted_steps": accepted,
        "final_metrics": final_m,
        "exact_zero_W_count": int(np.sum(theta[: engine.n_w] == 0.0)),
        "elapsed_sec": round(time.monotonic() - t0, 2),
    }


