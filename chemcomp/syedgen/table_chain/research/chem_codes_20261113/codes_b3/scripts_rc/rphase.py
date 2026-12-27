# Copyright 2026 Syed Asad Ali. Apache-2.0.
# Credits: Syed Asad Ali with a team of AI agents (GPT-6 Astra Pro, Gemini 4 Argon, Fable 5.2, Mythos 5.2, Opus 5.5).
"""R phase (v2, greedy chains) of codes_b2: two or more code-preserving moves on the SAME row at once, found with a per-row quadratic model.

Per two-body row: exact pinned prices (nu dE2 + dLambda_1 - pG dE_gap) of
  (a) the code-preserving move set M (singles +-8/+-16 on columns 15-74, in-tuple pairs from {+-2,+-4,+-6}^2 keeping
      both parities: the D-phase set), and
  (b) finite differences for the row's Hessian in word steps of 2 (k units): k_t = +-1 (120) and k_t = k_u = +1 (1,770).
A pair of moves (m1, m2) with disjoint columns is scored price(m1) + price(m2) + k1^T H k2; the best few per row are
priced exactly, and rows are accepted greedily on the exact pinned J (chunks, as in the D phase).
   rphase.py IN.npz OUT.npz [sweeps] [nu_rel] [top_exact] [budget_s]
"""
import sys, time, numpy as np
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from fastchem import Ref, decode, N
from flipcost import helper_ok
from core2 import State, price_rows, D35, G2, parities
from relguard import ok_rows as _rg_ok, RELP as _RELP

import os as _os
FB = int(_os.environ.get('FB', '3'))      # first coded batch (3: D35 layout; 1: codes on batches 1-14)

from relg import load_rels as _load_rels, rel_ok as _rel_ok, check_all as _check_rels, batch_masks as _bm, g_delta_ok as _gok
RELS = _load_rels(_os.environ.get('RELS', ''))   # codes_c2: extra bit-1 relations kept by every move
RBM = _bm(RELS)

src, out = sys.argv[1], sys.argv[2]
SWEEPS = int(sys.argv[3]) if len(sys.argv) > 3 else 1
nu = (float(sys.argv[4]) if len(sys.argv) > 4 else 85.0) / G2
TOPX = int(sys.argv[5]) if len(sys.argv) > 5 else 3
import os
CHAIN = int(os.environ.get('CHAIN', '8')); RMAX = int(os.environ.get('RMAX', '100000'))
BUDGET = float(sys.argv[6]) if len(sys.argv) > 6 else 900.0
edges = np.load(D35)['tree_edges']
s = np.load(src); W0 = s['words'].astype(np.int64)
ref = Ref(); t0 = time.time()
st = State(ref, W0, s['w'].astype(float), s['H2'].astype(float), edges, nu)
st.show('start (pinned)', t0)
COLS = np.arange(5 * FB, 75); NC = len(COLS)
STEPS2 = [(a, b) for a in (2, -2, 4, -4, 6, -6) for b in (2, -2, 4, -4, 6, -6)]
IU = np.triu_indices(NC, 1)


def all_moves(W):
    """code-preserving moves of all two-body rows (vectorised): rows, (c1, d1, c2, d2) word deltas, c2 = -1 for singles."""
    T = W[N:]; rows = np.arange(N, len(W)); out = []
    for ci, t in enumerate(COLS):
        for d in (8, -8, 16, -16):
            ok = helper_ok(T[:, t], (T[:, t] + d) % 256)
            if _RELP:
                b_ = t // 5; nb5 = T[:, 5 * b_:5 * b_ + 5].copy(); nb5[:, t - 5 * b_] = (T[:, t] + d) % 256
                ok &= _rg_ok(T[:, 5 * b_:5 * b_ + 5], nb5, b_)
            n = int(ok.sum())
            out.append(np.stack([rows[ok], np.full(n, ci), np.full(n, d), np.full(n, -1), np.zeros(n, np.int64)], 1))
    for b in range(FB, 15):
        tb = T[:, 5 * b:5 * b + 5]
        p1, p2 = parities(T, b)
        for j1 in range(5):
            for j2 in range(j1 + 1, 5):
                for s1, s2 in STEPS2:
                    nb_ = tb.copy(); nb_[:, j1] = (tb[:, j1] + s1) % 256; nb_[:, j2] = (tb[:, j2] + s2) % 256
                    q1 = np.bitwise_xor.reduce((nb_ >> 1) & 1, axis=1); q2 = np.bitwise_xor.reduce((nb_ >> 2) & 1, axis=1)
                    ok = helper_ok(tb[:, j1], nb_[:, j1]) & helper_ok(tb[:, j2], nb_[:, j2]) & (q1 == p1) & (q2 == p2)
                    if _RELP: ok &= _rg_ok(tb, nb_, b)
                    if RELS:
                        X = T.copy(); X[:, 5 * b:5 * b + 5] = nb_
                        ok &= _rel_ok(T, X, RELS)
                    n = int(ok.sum())
                    out.append(np.stack([rows[ok], np.full(n, 5 * b + j1 - 5 * FB), np.full(n, s1), np.full(n, 5 * b + j2 - 5 * FB), np.full(n, s2)], 1))
    M = np.concatenate(out).astype(np.int64)
    M = M[np.argsort(M[:, 0], kind='stable')]
    starts = np.searchsorted(M[:, 0], np.arange(len(W) + 1))
    return M, starts


def apply_mv(row, mv):
    r = row.copy()
    r[COLS[mv[0]]] = (r[COLS[mv[0]]] + mv[1]) % 256
    if mv[2] >= 0:
        r[COLS[mv[2]]] = (r[COLS[mv[2]]] + mv[3]) % 256
    return r


def sweep():
    ta = time.time()
    co, pG = st.coster()
    W = st.W
    props = []                                   # (row, predicted dJ, new word row)
    MV, starts = all_moves(W)
    RB = 32
    rows_all = np.arange(N, len(W))[:RMAX]
    for r0 in range(0, len(rows_all), RB):
        rows = rows_all[r0:r0 + RB]
        # finite-difference candidates
        fdR, fdW, mvR, mvW, mvL = [], [], [], [], []
        for a in rows:
            base = W[a]
            X = np.repeat(base[None, :], 2 * NC + len(IU[0]), axis=0)
            X[np.arange(NC), COLS] += 2
            X[NC + np.arange(NC), COLS] -= 2
            X[2 * NC + np.arange(len(IU[0])), COLS[IU[0]]] += 2
            X[2 * NC + np.arange(len(IU[0])), COLS[IU[1]]] += 2
            fdR.append(np.full(len(X), a)); fdW.append(X % 256)
            mv = MV[starts[a]:starts[a + 1], 1:]
            Y = np.repeat(base[None, :], len(mv), axis=0)
            Y[np.arange(len(mv)), COLS[mv[:, 0]]] += mv[:, 1]
            two = mv[:, 2] >= 0
            Y[np.nonzero(two)[0], COLS[mv[two, 2]]] += mv[two, 3]
            mvR.append(np.full(len(Y), a)); mvW.append(Y % 256); mvL.append(mv)
        f, _ = price_rows(co, np.concatenate(fdR), np.concatenate(fdW), edges, nu, pG)
        p, _ = price_rows(co, np.concatenate(mvR), np.concatenate(mvW), edges, nu, pG)
        nfd = 2 * NC + len(IU[0]); off = 0
        for i, a in enumerate(rows):
            fa = f[i * nfd:(i + 1) * nfd]
            fp, fm, fpp = fa[:NC], fa[NC:2 * NC], fa[2 * NC:]
            H = np.diag(fp + fm)
            Hc = fpp - fp[IU[0]] - fp[IU[1]]
            H[IU] = Hc; H[IU[1], IU[0]] = Hc
            mv = mvL[i]; pr = p[off:off + len(mv)]; off += len(mv)
            I1, K1 = mv[:, 0], mv[:, 1] / 2.0
            I2 = np.where(mv[:, 2] >= 0, mv[:, 2], mv[:, 0]); K2 = np.where(mv[:, 2] >= 0, mv[:, 3] / 2.0, 0.0)
            cross = (K1[:, None] * K1[None, :] * H[I1[:, None], I1[None, :]] + K1[:, None] * K2[None, :] * H[I1[:, None], I2[None, :]]
                     + K2[:, None] * K1[None, :] * H[I2[:, None], I1[None, :]] + K2[:, None] * K2[None, :] * H[I2[:, None], I2[None, :]])
            S = pr[:, None] + pr[None, :] + cross
            clash = ((I1[:, None] == I1[None, :]) | (I1[:, None] == I2[None, :]) | (I2[:, None] == I1[None, :]) | (I2[:, None] == I2[None, :]))
            S[clash] = np.inf
            S[np.tril_indices(len(mv))] = np.inf
            flat = np.argpartition(S, TOPX, axis=None)[:TOPX]
            for q in flat:
                i1, i2 = divmod(int(q), len(mv))
                if S[i1, i2] < -1e-5:
                    props.append((int(a), float(S[i1, i2]), apply_mv(apply_mv(W[a], mv[i1]), mv[i2])))
            j = int(np.argmin(pr))
            if pr[j] < -1e-5:
                props.append((int(a), float(pr[j]), apply_mv(W[a], mv[j])))
            # greedy chains on the row model, started from the best few pairs (and from the best single)
            starts_ = [divmod(int(q), len(mv)) for q in flat] + [(j, -1)]
            for i1, i2 in starts_:
                chosen = [i1] + ([i2] if i2 >= 0 else [])
                kc = np.zeros(NC); used = np.zeros(NC, bool)
                for c_ in chosen:
                    kc[I1[c_]] += K1[c_]; kc[I2[c_]] += K2[c_]; used[I1[c_]] = True; used[I2[c_]] = True
                val = float(pr[i1] + (pr[i2] + S[i1, i2] - pr[i1] - pr[i2] if i2 >= 0 else 0.0))
                if i2 >= 0:
                    val = float(S[i1, i2])
                for _ in range(CHAIN):
                    Hk = H @ kc
                    dlt = pr + K1 * Hk[I1] + K2 * Hk[I2]
                    dlt[used[I1] | used[I2]] = np.inf
                    c_ = int(np.argmin(dlt))
                    if not dlt[c_] < -1e-6:
                        break
                    val += float(dlt[c_]); chosen.append(c_)
                    kc[I1[c_]] += K1[c_]; kc[I2[c_]] += K2[c_]; used[I1[c_]] = True; used[I2[c_]] = True
                if len(chosen) > 2 and val < -1e-5:
                    r_ = W[a]
                    for c_ in chosen:
                        r_ = apply_mv(r_, mv[c_])
                    props.append((int(a), val, r_))
        if r0 % 256 == 0:
            print(f'    rows {r0 + len(rows)}/{len(rows_all)} proposals {len(props)} ({time.time()-ta:.0f}s)', flush=True)
    # exact prices of proposals
    R = np.array([x[0] for x in props]); NW = np.array([x[2] for x in props])
    pred = np.array([x[1] for x in props])
    dJ, _ = price_rows(co, R, NW, edges, nu, pG)
    print(f'  R: {len(props)} proposals, exact negative {int((dJ < -1e-5).sum())}, corr(pred, exact) {np.corrcoef(pred, dJ)[0,1]:.3f} ({time.time()-ta:.0f}s)', flush=True)
    # greedy chunked acceptance, one proposal per row, repricing after each accepted chunk
    rows, NWs = R, NW
    chunk, applied, tr = 16, 0, time.time()
    while len(rows) and time.time() - tr < BUDGET:
        order = np.argsort(dJ); used = set(); pick = []
        for i in order:
            if dJ[i] > -1e-5 or len(pick) >= chunk: break
            if int(rows[i]) in used: continue
            used.add(int(rows[i])); pick.append(int(i))
        if not pick: break
        Wn = st.W.copy(); Wn[rows[pick]] = NWs[pick]
        m2, w2, H22, e2, J2 = st.trial(Wn)
        if J2 < st.J - 1e-9:
            st.accept(Wn, m2, w2, H22, e2, J2); applied += len(pick); chunk = min(chunk * 2, 256)
            ok = ~np.isin(rows, rows[pick]); rows, NWs = rows[ok], NWs[ok]
            co, pG = st.coster()
            dJ, _ = price_rows(co, rows, NWs, edges, nu, pG)
        else:
            if chunk == 1: dJ[pick[0]] = 0.0
            chunk = max(1, chunk // 4)
    return applied


def check_codes(W):
    from parity_code import in_S, in_S2, parity_bit
    for b in range(FB, 15):
        assert in_S(parity_bit(W, b, 1) ^ parity_bit(W0, b, 1)), ('bit1', b)
        assert in_S2(parity_bit(W, b, 2) ^ parity_bit(W0, b, 2)), ('bit2', b)
    assert ((W & 1) == (W0 & 1)).all() and (W[:, :5 * FB] == W0[:, :5 * FB]).all() and (W[:N] == W0[:N]).all()
    assert (((W >> 7) ^ (W >> 6)) & 1 == ((W0 >> 7) ^ (W0 >> 6)) & 1).all()
    assert _check_rels(W, RELS), 'codes_c2 relation broken'


for sw in range(SWEEPS):
    J0 = st.J
    n = sweep()
    st.show(f'sweep {sw}: applied {n} rows, dJ {st.J - J0:+.5f}', t0)
    check_codes(st.W)
    np.savez(out, words=st.W, w=st.w, H2=st.H2)
st.show('END', t0)
