# Copyright 2026 Syed Asad Ali. Apache-2.0.
# Credits: Syed Asad Ali with a team of AI agents (GPT-6 Astra Pro, Gemini 4 Argon, Fable 5.2, Mythos 5.2, Opus 5.5).
"""codes_c2: impose extra affine bit-1 relations (relg.py) on loader deltas by a min-cost coset decode with exact
pinned prices (impose_rel.py's method, codes_b3).

For relation (k, mask) the mismatch D = g(batch k-1) xor g(batch k) must be moved into S. A row flip toggles g in
one batch b of BATCHSEL (k, k-1 or both) by a pair move ((j1, s1), (j2, s2)), s in {+-2, +-6}: both bit 1's toggle,
so bit 0, the bit-1 parity of batch b stay; the bit-2 parity and the helper must stay too (checked); exactly one of
j1, j2 lies in mask (g toggles); every relation already in the list keeps its g in batch b (relg.rel_ok). Two-body
rows are priced exactly (pinned J, linearised gap); one-body rows by their exact d(error_1^2) x E1_PRICE (J/mHa^2).
The cheapest move per row, then decode_coset (exact for additive costs: 2^11 shared parts x 32 affine per block).

usage: impose_g.py IN.npz OUT.npz RELS.json [nu] [BATCHSEL=both|k|k-1]   (RELS.json: [[k, mask, deg], ...], in order)
       impose_g.py IN.npz - scan K [nu] [BATCHSEL] [deg]   prices all 15 masks for loader K (no change written)
OUT.rels.json gets the relations that hold on OUT.
"""
import sys, time, json, numpy as np
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from fastchem import Ref, N
from flipcost import helper_ok
from parity_code import decode_coset, decode_coset_quad
from core2 import State, price_rows, D35, G2
from relg import gval, rel_ok, mismatch, in_S_full, check_all, load_rels
from relguard import ok_rows as _rg_ok, RELP as _RELP   # codes_b3 relative parity relations (env RELPAR)

import os as _os
E1_PRICE = float(_os.environ.get('E1_PRICE', '0.005'))
ONEBODY_ONLY = bool(int(_os.environ.get('ONEBODY_ONLY', '0')))   # re-impose on one-body rows only (two-body rows fixed)   # J per mHa^2 of error_1^2 (codes_b3: ~0.0002 lambda_eff / mHa^2)
STEPS = [(a, b) for a in (2, -2, 4, -4, 6, -6) for b in (2, -2, 4, -4, 6, -6)]
PAIRS = [(j1, j2) for j1 in range(5) for j2 in range(j1 + 1, 5)]


def pair_moves(W, b):
    """all pair moves on batch b keeping bit 0, both parities and the helper: rows, new rows, (j1, j2)."""
    T = W
    rows = np.arange(len(W))
    tb = T[:, 5 * b:5 * b + 5]
    p1 = np.bitwise_xor.reduce((tb >> 1) & 1, axis=1); p2 = np.bitwise_xor.reduce((tb >> 2) & 1, axis=1)
    R_, NW, JJ = [], [], []
    for j1, j2 in PAIRS:
        for s1, s2 in STEPS:
            nb_ = tb.copy(); nb_[:, j1] = (tb[:, j1] + s1) % 256; nb_[:, j2] = (tb[:, j2] + s2) % 256
            q1 = np.bitwise_xor.reduce((nb_ >> 1) & 1, axis=1); q2 = np.bitwise_xor.reduce((nb_ >> 2) & 1, axis=1)
            ok = helper_ok(tb[:, j1], nb_[:, j1]) & helper_ok(tb[:, j2], nb_[:, j2]) & (q1 == p1) & (q2 == p2)
            if _RELP:
                ok &= _rg_ok(tb, nb_, b)
            X = T[ok].copy(); X[:, 5 * b:5 * b + 5] = nb_[ok]
            R_.append(rows[ok]); NW.append(X); JJ.append(np.tile([j1, j2], (int(ok.sum()), 1)))
    return np.concatenate(R_), np.concatenate(NW), np.concatenate(JJ)


class E1:
    """exact d(error_1^2) of replacing one-body row a (ob3.py's formula, fixed eigenvalue assignment)."""
    def __init__(self, st):
        from scipy.optimize import linear_sum_assignment
        from fastchem import decode as dec
        m = st.m
        Woff = st.H2 - st.w.sum(1); coef = np.einsum('rbc,rc->rb', st.w, Woff).reshape(-1)
        h1p = m.ref.h1_base - (m.U.T * coef) @ m.U
        lam, phi = np.linalg.eigh(h1p)
        self.V1 = dec(st.W[:N], st.edges)
        ov = np.abs(self.V1 @ phi); qi, ii = linear_sum_assignment(-ov)
        perm = np.empty(N, dtype=int); perm[qi] = ii
        self.ml = lam[perm]
        self.R1 = (self.V1.T * self.ml) @ self.V1 - h1p
        self.edges = st.edges

    def cost_mHa2(self, rows, newrows):
        from fastchem import decode as dec
        Vn = dec(newrows, self.edges); V = self.V1[rows]; ml = self.ml[rows]
        qn = np.einsum('ip,pq,iq->i', Vn, self.R1, Vn); qo = np.einsum('ip,pq,iq->i', V, self.R1, V)
        return 1e6 * (2 * ml * (qn - qo) + ml ** 2 * (2 - 2 * np.einsum('ip,ip->i', Vn, V) ** 2))


def priced_moves(st, W, batches, rels_prev):
    co, pG = st.coster()
    e1 = E1(st)
    out = []
    for b in batches:
        R_, NW, JJ = pair_moves(W, b)
        ok = rel_ok(W[R_], NW, rels_prev)
        R_, NW, JJ = R_[ok], NW[ok], JJ[ok]
        dJ = np.zeros(len(R_))
        two = R_ >= N
        if ONEBODY_ONLY:
            dJ[two] = 1e6                     # two-body rows are already in the coset: never flip them
        elif two.any():
            dJ[two], _ = price_rows(co, R_[two], NW[two], st.edges, st.nu, pG)
        if (~two).any():
            dJ[~two] = np.maximum(E1_PRICE * e1.cost_mHa2(R_[~two], NW[~two]), 1e-9)
        out.append((b, R_, NW, JJ, dJ))
    return out


def best_per_row(moves, mask, W):
    cost = np.full(1220, np.inf); pick = [None] * 1220
    for b, R_, NW, JJ, dJ in moves:
        tog = (gval(W[R_], b, mask) ^ gval(NW, b, mask)).astype(bool)
        idx = np.flatnonzero(tog)
        if not len(idx):
            continue
        order = idx[np.lexsort((dJ[idx], R_[idx]))]
        _, first = np.unique(R_[order], return_index=True)
        for i in order[first]:
            r = int(R_[i])
            if dJ[i] < cost[r]:
                cost[r] = dJ[i]; pick[r] = NW[i]
    return cost, pick


def decode(W, k, mask, cost, deg=1):
    D = mismatch(W, k, mask)
    cc = np.where(np.isfinite(cost), np.maximum(cost, 1e-12), np.inf)
    val, F, s = (decode_coset if deg == 1 else decode_coset_quad)(D, cc)
    return val, F


def main():
    src, out = sys.argv[1], sys.argv[2]
    edges = np.load(D35)['tree_edges']
    s = np.load(src); W0 = s['words'].astype(np.int64)
    ref = Ref(); t0 = time.time()
    if out == '-':
        assert sys.argv[3] == 'scan'
        K = int(sys.argv[4]); nu = (float(sys.argv[5]) if len(sys.argv) > 5 else 350.0) / G2
        sel = sys.argv[6] if len(sys.argv) > 6 else 'both'
        deg = int(sys.argv[7]) if len(sys.argv) > 7 else 1
        st = State(ref, W0, s['w'].astype(float), s['H2'].astype(float), edges, nu)
        st.show('start (pinned)', t0)
        batches = {'both': [K - 1, K], 'k': [K], 'k-1': [K - 1]}[sel]
        import os
        prior = load_rels(src[:-4] + '.rels.json') if os.path.exists(src[:-4] + '.rels.json') else []
        assert check_all(st.W, prior)
        print('prior relations (guarded):', prior, flush=True)
        moves = priced_moves(st, st.W, batches, prior)
        print(f'priced {sum(len(m[1]) for m in moves)} pair moves on batches {batches} ({time.time()-t0:.0f}s)', flush=True)
        res = []
        EXT = int(_os.environ.get('EXT', '0'))
        masks = [m for m in range(1, 31) if bin(m).count('1') <= 2] if not EXT else \
            [m1 | (m2 << 5) for m2 in range(16) for m1 in range(16) if m1 | m2]
        for mask in masks:
            span = [31, 31 << 5] + [pm for pk, pm, _ in prior if pk == K]
            piv = {}
            for v in span + [mask]:
                x = v
                while x:
                    t = x.bit_length() - 1
                    if t in piv: x ^= piv[t]
                    else: piv[t] = x; break
            if len(piv) < len(span) + 1:
                continue                      # dependent on the codes / earlier relations of this loader
            cost, pick = best_per_row(moves, mask, st.W)
            val, F = decode(st.W, K, mask, cost, deg)
            n1 = int(F[:N].sum())
            res.append((val, mask, int(F.sum()), n1))
            print(f'  loader {K} deg {deg} mask {mask:010b}: additive dJ {val:.4f}  rows {int(F.sum())} (one-body {n1})', flush=True)
        res.sort()
        print('BEST', res[:3], flush=True)
        return
    rels = load_rels(sys.argv[3])
    nu = (float(sys.argv[4]) if len(sys.argv) > 4 else 350.0) / G2
    sel = sys.argv[5] if len(sys.argv) > 5 else 'both'
    st = State(ref, W0, s['w'].astype(float), s['H2'].astype(float), edges, nu)
    st.show('start (pinned)', t0)
    done = []
    for k, mask, deg in rels:
        batches = {'both': [k - 1, k], 'k': [k], 'k-1': [k - 1]}[sel]
        moves = priced_moves(st, st.W, batches, done)
        cost, pick = best_per_row(moves, mask, st.W)
        val, F = decode(st.W, k, mask, cost, deg)
        idx = np.flatnonzero(F)
        Wn = st.W.copy()
        for a in idx:
            Wn[a] = pick[a]
        m2, w2, H22, e2, J2 = st.trial(Wn)
        print(f'relation (k={k}, mask={mask:05b}, deg={deg}): rows {len(idx)} (one-body {int((idx < N).sum())}), additive dJ '
              f'{val:.4f}, exact dJ {J2 - st.J:.4f}', flush=True)
        st.accept(Wn, m2, w2, H22, e2, J2)
        print(f'  error_1 now {1e3 * st.m.metrics(st.w, st.H2)["error_1"]:.4f} mHa', flush=True)
        done.append((k, mask, deg))
        assert check_all(st.W, done), 'relation check failed'
        st.show(f'  after (k={k}, mask={mask:05b}, deg={deg})', t0)
    # every batch keeps its own codes
    from parity_code import in_S, in_S2, parity_bit
    for b in range(3, 15):
        assert in_S(parity_bit(st.W, b, 1) ^ parity_bit(W0, b, 1)) and in_S2(parity_bit(st.W, b, 2) ^ parity_bit(W0, b, 2)), b
    assert ((st.W & 1) == (W0 & 1)).all() and (st.W[:, :15] == W0[:, :15]).all()
    assert ((((st.W >> 7) ^ (st.W >> 6)) & 1) == (((W0 >> 7) ^ (W0 >> 6)) & 1)).all()
    print('cells changed', int((st.W != W0).sum()), flush=True)
    np.savez(out, words=st.W, w=st.w, H2=st.H2)
    json.dump([[k, m, d] for k, m, d in done], open(out[:-4] + '.rels.json', 'w'))
    st.show('END', t0)


if __name__ == '__main__':
    main()
