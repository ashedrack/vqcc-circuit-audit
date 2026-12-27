# Copyright 2026 Syed Asad Ali. Apache-2.0.
# Credits: Syed Asad Ali with a team of AI agents (GPT-6 Astra Pro, Gemini 4 Argon, Fable 5.2, Mythos 5.2, Opus 5.5).
"""R phase (v3, greedy chains + per-row Babai re-rounding) of codes_b2: two or more code-preserving moves on the SAME row at once, found with a per-row quadratic model.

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

src, out = sys.argv[1], sys.argv[2]
SWEEPS = int(sys.argv[3]) if len(sys.argv) > 3 else 1
nu = (float(sys.argv[4]) if len(sys.argv) > 4 else 85.0) / G2
TOPX = int(sys.argv[5]) if len(sys.argv) > 5 else 3
import os
CHAIN = int(os.environ.get('CHAIN', '8')); BABAI = int(os.environ.get('BABAI', '1')); RMAX = int(os.environ.get('RMAX', '100000'))
BUDGET = float(sys.argv[6]) if len(sys.argv) > 6 else 900.0
edges = np.load(D35)['tree_edges']
s = np.load(src); W0 = s['words'].astype(np.int64)
ref = Ref(); t0 = time.time()
st = State(ref, W0, s['w'].astype(float), s['H2'].astype(float), edges, nu)
st.show('start (pinned)', t0)
COLS = np.arange(15, 75); NC = len(COLS)
STEPS2 = [(a, b) for a in (2, -2, 4, -4, 6, -6) for b in (2, -2, 4, -4, 6, -6)]
IU = np.triu_indices(NC, 1)


def all_moves(W):
    """code-preserving moves of all two-body rows (vectorised): rows, (c1, d1, c2, d2) word deltas, c2 = -1 for singles."""
    T = W[N:]; rows = np.arange(N, len(W)); out = []
    for ci, t in enumerate(COLS):
        for d in (8, -8, 16, -16):
            ok = helper_ok(T[:, t], (T[:, t] + d) % 256)
            n = int(ok.sum())
            out.append(np.stack([rows[ok], np.full(n, ci), np.full(n, d), np.full(n, -1), np.zeros(n, np.int64)], 1))
    for b in range(3, 15):
        tb = T[:, 5 * b:5 * b + 5]
        p1, p2 = parities(T, b)
        for j1 in range(5):
            for j2 in range(j1 + 1, 5):
                for s1, s2 in STEPS2:
                    nb_ = tb.copy(); nb_[:, j1] = (tb[:, j1] + s1) % 256; nb_[:, j2] = (tb[:, j2] + s2) % 256
                    q1 = np.bitwise_xor.reduce((nb_ >> 1) & 1, axis=1); q2 = np.bitwise_xor.reduce((nb_ >> 2) & 1, axis=1)
                    ok = helper_ok(tb[:, j1], nb_[:, j1]) & helper_ok(tb[:, j2], nb_[:, j2]) & (q1 == p1) & (q2 == p2)
                    n = int(ok.sum())
                    out.append(np.stack([rows[ok], np.full(n, 5 * b + j1 - 15), np.full(n, s1), np.full(n, 5 * b + j2 - 15), np.full(n, s2)], 1))
    M = np.concatenate(out).astype(np.int64)
    M = M[np.argsort(M[:, 0], kind='stable')]
    starts = np.searchsorted(M[:, 0], np.arange(len(W) + 1))
    return M, starts


def valid_tuple(row, b):
    return True


def babai(row, g, H, reg=None):
    """per-row continuous model optimum k* = -(H + reg I)^-1 g, rounded coordinate by coordinate with exact model
    feedback (largest conditional curvature first), then every tuple repaired to keep bit-1 / bit-2 parity, helper
    kept by clipping. Returns (model value, new word row) or None."""
    ev = np.linalg.eigvalsh(H)
    r_ = max(0.0, -ev.min()) + 1e-3 * max(1e-12, ev.max()) if reg is None else reg
    Hr = H + r_ * np.eye(NC)
    try:
        ks = -np.linalg.solve(Hr, g)
    except np.linalg.LinAlgError:
        return None
    if np.max(np.abs(ks)) < 0.6:
        return None
    k = ks.copy(); free = np.ones(NC, bool)
    words = row[COLS].astype(np.int64)
    hl = ((words >> 7) ^ (words >> 6)) & 1
    for _ in range(NC):
        # conditional curvature of free coords: diag of Hr restricted; pick largest
        idx = np.nonzero(free)[0]
        dsub = np.diag(Hr)[idx]
        c = idx[int(np.argmax(dsub))]
        kc = np.round(k[c])
        # helper clip
        for cand in (kc, kc - np.sign(k[c] - kc) if kc != k[c] else kc, 0.0):
            nw = (words[c] + 2 * int(cand)) % 256
            if (((nw >> 7) ^ (nw >> 6)) & 1) == hl[c]:
                kc = cand; break
        delta = kc - k[c]
        free[c] = False; k[c] = kc
        idx = np.nonzero(free)[0]
        if len(idx):
            # feedback: re-optimise free coords given the fixed one (exact for the quadratic model)
            k[idx] += -np.linalg.solve(Hr[np.ix_(idx, idx)], Hr[idx, c] * delta)
    k = np.round(k).astype(np.int64)
    def q(kk): return float(g @ kk + 0.5 * kk @ H @ kk)
    # repair tuples: bit-1 and bit-2 parity of every coded tuple must equal the current one
    for b in range(3, 15):
        cols = np.arange(5 * b - 15, 5 * b - 10)
        w0 = words[cols]
        p1 = np.bitwise_xor.reduce((w0 >> 1) & 1); p2 = np.bitwise_xor.reduce((w0 >> 2) & 1)
        def ok(kk):
            nw = (w0 + 2 * kk[cols]) % 256
            if np.any((((nw >> 7) ^ (nw >> 6)) & 1) != hl[cols]): return False
            return np.bitwise_xor.reduce((nw >> 1) & 1) == p1 and np.bitwise_xor.reduce((nw >> 2) & 1) == p2
        if ok(k):
            continue
        best = None
        opts = [(j, d) for j in range(5) for d in (1, -1, 2, -2, 3, -3)]
        for j, d in opts:
            kk = k.copy(); kk[cols[j]] += d
            if ok(kk):
                v = q(kk)
                if best is None or v < best[0]: best = (v, kk)
        for j1 in range(5):
            for j2 in range(j1 + 1, 5):
                for d1 in (1, -1, 2, -2):
                    for d2 in (1, -1, 2, -2):
                        kk = k.copy(); kk[cols[j1]] += d1; kk[cols[j2]] += d2
                        if ok(kk):
                            v = q(kk)
                            if best is None or v < best[0]: best = (v, kk)
        if best is None:
            k[cols] = 0
        else:
            k = best[1]
    if not np.any(k):
        return None
    new = row.copy(); new[COLS] = (words + 2 * k) % 256
    return q(k), new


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
            if BABAI:
                bp = babai(W[a], (fp - fm) / 2.0, H)
                if bp is not None:
                    props.append((int(a), bp[0], bp[1]))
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
    for b in range(3, 15):
        assert in_S(parity_bit(W, b, 1) ^ parity_bit(W0, 7, 1)), ('bit1', b)
        assert in_S2(parity_bit(W, b, 2) ^ parity_bit(W0, 7, 2)), ('bit2', b)
    assert ((W & 1) == (W0 & 1)).all() and (W[:, :15] == W0[:, :15]).all() and (W[:N] == W0[:N]).all()
    assert (((W >> 7) ^ (W >> 6)) & 1 == ((W0 >> 7) ^ (W0 >> 6)) & 1).all()


for sw in range(SWEEPS):
    J0 = st.J
    n = sweep()
    st.show(f'sweep {sw}: applied {n} rows, dJ {st.J - J0:+.5f}', t0)
    check_codes(st.W)
    np.savez(out, words=st.W, w=st.w, H2=st.H2)
st.show('END', t0)
