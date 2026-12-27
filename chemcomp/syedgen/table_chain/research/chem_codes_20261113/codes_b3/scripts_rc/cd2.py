# Copyright 2026 Syed Asad Ali. Apache-2.0.
# Credits: Syed Asad Ali with a team of AI agents (GPT-6 Astra Pro, Gemini 4 Argon, Fable 5.2, Mythos 5.2, Opus 5.5).
"""codes_b2 descent on the coded table, gap PINNED (exact step A after every accepted chunk).

Phases (alternating, ITERS times):
  C (coset): per (batch b in 3..14, address block h in 5..76) change the code representative inside the code:
     flip the bit-1 parity of batch b on an affine set of the block and/or the bit-2 parity on a quadratic set
     (S and S2 are per-block affine / quadratic plus a shared part, so this stays in the common coset).
     Per (row, batch, flip pattern) the cheapest exact-priced tuple move (singles +-2/4/6, in-tuple pairs from
     +-2/4) is used; the 32 x 2048 (affine, quadratic) choices of each block are scored additively; the best
     negative block moves are accepted greedily on the exact pinned J.
  D (descent): codes_b's code-preserving row moves (singles +-8/+-16 on columns 15-74, in-tuple pairs from
     {+-2,+-4,+-6}^2 keeping both parities), priced nu dE2 + dLambda_1 - pG dE_gap, exact chunked acceptance.
Bit 0, the bit7^bit6 helper, columns 0-14 (batches 0-2) and the one-body rows stay fixed.
   cd2.py IN.npz OUT.npz ITERS [nu_rel] [phases e.g. CD] [budget_s]
"""
import sys, time, numpy as np
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from fastchem import Ref, decode, N
from flipcost import helper_ok
from parity_code import AFF, QUAD
from core2 import State, price_rows, apply_chunks, D35, G2, parities
from relguard import ok_rows as _rg_ok, RELP as _RELP

import os as _os
FB = int(_os.environ.get('FB', '3'))      # first coded batch (3: D35 layout; 1: codes on batches 1-14)

from relg import load_rels as _load_rels, rel_ok as _rel_ok, check_all as _check_rels, batch_masks as _bm, g_delta_ok as _gok
RELS = _load_rels(_os.environ.get('RELS', ''))   # codes_c2: extra bit-1 relations kept by every move
RBM = _bm(RELS)

src, out = sys.argv[1], sys.argv[2]
ITERS = int(sys.argv[3]) if len(sys.argv) > 3 else 4
nu = (float(sys.argv[4]) if len(sys.argv) > 4 else 85.0) / G2
PHASES = sys.argv[5] if len(sys.argv) > 5 else 'CD'
BUDGET = float(sys.argv[6]) if len(sys.argv) > 6 else 900.0
edges = np.load(D35)['tree_edges']
s = np.load(src); W0 = s['words'].astype(np.int64)
ref = Ref(); t0 = time.time()
st = State(ref, W0, s['w'].astype(float), s['H2'].astype(float), edges, nu)
st.show('start (pinned)', t0)
BATCHES = range(FB, 15)
ROW0 = 80                                   # blocks 5..76 = two-body rows 80..1219
PAT = (AFF[:, None, :].astype(np.int64) + 2 * QUAD[None, :, :].astype(np.int64))   # (32,2048,16) pattern index
STEPS2 = [(a, b) for a in (2, -2, 4, -4, 6, -6) for b in (2, -2, 4, -4, 6, -6)]


def d_cands(W):
    R_, NW = [], []
    T = W[N:]; rows = np.arange(N, len(W))
    for t in range(5 * FB, 75):
        for stp in (8, -8, 16, -16):
            new = (T[:, t] + stp) % 256
            ok = helper_ok(T[:, t], new)
            if _RELP:
                b_ = t // 5; nb5 = T[:, 5 * b_:5 * b_ + 5].copy(); nb5[:, t - 5 * b_] = new
                ok &= _rg_ok(T[:, 5 * b_:5 * b_ + 5], nb5, b_)
            X = T[ok].copy(); X[:, t] = new[ok]
            R_.append(rows[ok]); NW.append(X)
    for b in BATCHES:
        tb = T[:, 5 * b:5 * b + 5]
        p1, p2 = parities(T, b)
        for j1 in range(5):
            for j2 in range(j1 + 1, 5):
                for s1, s2 in STEPS2:
                    nb_ = tb.copy(); nb_[:, j1] = (tb[:, j1] + s1) % 256; nb_[:, j2] = (tb[:, j2] + s2) % 256
                    q1 = np.bitwise_xor.reduce((nb_ >> 1) & 1, axis=1); q2 = np.bitwise_xor.reduce((nb_ >> 2) & 1, axis=1)
                    ok = helper_ok(tb[:, j1], nb_[:, j1]) & helper_ok(tb[:, j2], nb_[:, j2]) & (q1 == p1) & (q2 == p2)
                    if _RELP: ok &= _rg_ok(tb, nb_, b)
                    X = T[ok].copy(); X[:, 5 * b:5 * b + 5] = nb_[ok]
                    if RELS:
                        g = _rel_ok(T[ok], X, RELS); X = X[g]; R_.append(rows[ok][g]); NW.append(X); continue
                    R_.append(rows[ok]); NW.append(X)
    return np.concatenate(R_), np.concatenate(NW)


def c_cands(W):
    """tuple moves that change the parity pattern of their batch: rows, new rows, batch, pattern (1..3)."""
    R_, NW, B_, P_ = [], [], [], []
    T = W[ROW0:]; rows = np.arange(ROW0, len(W))
    for b in BATCHES:
        tb = T[:, 5 * b:5 * b + 5]
        p1, p2 = parities(T, b)
        moves = [((j, s_),) for j in range(5) for s_ in (2, -2, 4, -4, 6, -6)]
        moves += [((j1, s1), (j2, s2)) for j1 in range(5) for j2 in range(j1 + 1, 5) for s1 in (2, -2, 4, -4) for s2 in (2, -2, 4, -4)]
        for mv in moves:
            nb_ = tb.copy(); ok = np.ones(len(T), bool)
            for j, s_ in mv:
                nb_[:, j] = (tb[:, j] + s_) % 256
                ok &= helper_ok(tb[:, j], nb_[:, j])
            q1 = np.bitwise_xor.reduce((nb_ >> 1) & 1, axis=1); q2 = np.bitwise_xor.reduce((nb_ >> 2) & 1, axis=1)
            pat = (q1 ^ p1) + 2 * (q2 ^ p2)
            ok &= pat > 0
            X = T[ok].copy(); X[:, 5 * b:5 * b + 5] = nb_[ok]
            if RELS:
                g = _rel_ok(T[ok], X, RELS)
                R_.append(rows[ok][g]); NW.append(X[g]); B_.append(np.full(int(g.sum()), b)); P_.append(pat[ok][g]); continue
            R_.append(rows[ok]); NW.append(X); B_.append(np.full(int(ok.sum()), b)); P_.append(pat[ok])
    return np.concatenate(R_), np.concatenate(NW), np.concatenate(B_), np.concatenate(P_)


def phase_D():
    ta = time.time()
    co, pG = st.coster()
    rows, NWs = d_cands(st.W)
    dJ, _ = price_rows(co, rows, NWs, edges, nu, pG)
    n_neg = int((dJ < -1e-4).sum())
    keep = np.argsort(dJ)[:min(60000, n_neg)]
    rows, NWs, dJ = rows[keep], NWs[keep], dJ[keep]
    print(f'  D: {len(dJ)} cands negative (pG {pG:.3f}), best {dJ[:3] if len(dJ) else []} ({time.time()-ta:.0f}s)', flush=True)
    chunk, applied, tr = 16, 0, time.time()
    while len(rows) and time.time() - tr < BUDGET:
        order = np.argsort(dJ); used = set(); pick = []
        for i in order:
            if dJ[i] > -1e-4 or len(pick) >= chunk: break
            if int(rows[i]) in used: continue
            used.add(int(rows[i])); pick.append(int(i))
        if not pick: break
        Wn = st.W.copy(); Wn[rows[pick]] = NWs[pick]
        m2, w2, H22, e2, J2 = st.trial(Wn)
        if J2 < st.J - 1e-9:
            st.accept(Wn, m2, w2, H22, e2, J2); applied += len(pick); chunk = min(chunk * 2, 256)
            ok = ~np.isin(rows, rows[pick]); rows, NWs = rows[ok], NWs[ok]
            co, pG = st.coster(fast=len(rows) > 20000)      # small shortlists: exact Coster (cheap init)
            dJ, _ = price_rows(co, rows, NWs, edges, nu, pG)
        else:
            if chunk == 1: dJ[pick[0]] = 0.0
            chunk = max(1, chunk // 4)
    return applied


KICK = int(_os.environ.get('KICK', '0')); KICKMODE = False


def phase_C():
    ta = time.time()
    co, pG = st.coster()
    rows, NWs, bb, pp = c_cands(st.W)
    dJ, _ = price_rows(co, rows, NWs, edges, nu, pG)
    print(f'  C: priced {len(dJ)} pattern moves ({time.time()-ta:.0f}s)', flush=True)
    nb = len(range(3, 15))
    cost = np.full((15, 4, 1232), np.inf); arg = np.full((15, 4, 1232), -1, dtype=np.int64)
    cost[:, 0, :] = 0.0
    cost[:, 1:, 1220:] = 0.0                  # off-domain addresses: no row, free
    key = (bb * 4 + pp) * 1232 + rows
    order = np.lexsort((dJ, key))
    _, first = np.unique(key[order], return_index=True)
    sel_ = order[first]                        # cheapest candidate per (batch, pattern, row)
    cost[bb[sel_], pp[sel_], rows[sel_]] = dJ[sel_]
    arg[bb[sel_], pp[sel_], rows[sel_]] = sel_
    groups, gdJ = [], []
    lidx = np.arange(16)
    for b in BATCHES:
        for h in range(ROW0 // 16, 77):
            cc = cost[b, :, 16 * h:16 * h + 16]            # (4,16)
            tab = cc[PAT, lidx].sum(-1)                     # (32,2048)
            tab[0, 0] = np.inf
            if _RELP and 2 in (_RELP.get(b, set()) | _RELP.get(b + 1, set())):
                tab[:, 32:] = np.inf                        # codes_b3: relative bit-2 codes -> affine bit-2 patterns only
            i = int(np.argmin(tab)); al, be = divmod(i, 2048)
            if not np.isfinite(tab[al, be]) or (tab[al, be] > -1e-6 and not KICKMODE):
                continue
            pat = PAT[al, be]
            sel = [l for l in range(16) if pat[l] > 0 and 16 * h + l < 1220]
            idx = [int(arg[b, pat[l], 16 * h + l]) for l in sel]
            groups.append((rows[idx], NWs[idx])); gdJ.append(float(tab[al, be]))
    gdJ = np.array(gdJ)
    print(f'  C: {len(groups)} negative block moves, predicted sum {gdJ.sum() if len(gdJ) else 0:.4f}, best {np.sort(gdJ)[:3]} ({time.time()-ta:.0f}s)', flush=True)
    if KICKMODE:
        # kick: apply the KICK cheapest block moves on distinct blocks unconditionally (iterated local search)
        order = np.argsort(gdJ); used = set(); Wn = st.W.copy(); n = 0
        for i in order:
            rs = groups[i][0]
            if gdJ[i] < 1e-6 or any(int(r) in used for r in rs):
                continue
            used.update(int(r) for r in rs); Wn[rs] = groups[i][1]; n += 1
            if n >= KICK: break
        m2, w2, H22, e2, J2 = st.trial(Wn); st.accept(Wn, m2, w2, H22, e2, J2)
        return n
    return apply_chunks(st, groups, gdJ, t0, budget=BUDGET, chunk0=4)


def check_codes(W):
    from parity_code import in_S, in_S2, parity_bit
    for b in BATCHES:
        assert in_S(parity_bit(W, b, 1) ^ parity_bit(W0, b, 1)), ('bit1', b)
        assert in_S2(parity_bit(W, b, 2) ^ parity_bit(W0, b, 2)), ('bit2', b)
    assert ((W & 1) == (W0 & 1)).all() and (W[:, :5 * FB] == W0[:, :5 * FB]).all() and (W[:N] == W0[:N]).all()
    assert (((W >> 7) ^ (W >> 6)) & 1 == ((W0 >> 7) ^ (W0 >> 6)) & 1).all()
    assert _check_rels(W, RELS), 'codes_c2 relation broken'


for it in range(ITERS):
    for ph in PHASES:
        J0 = st.J
        if ph == 'K':
            KICKMODE = True; n = phase_C(); KICKMODE = False
        else:
            n = phase_C() if ph == 'C' else phase_D()
        st.show(f'iter {it} phase {ph}: applied {n}, dJ {st.J - J0:+.5f}', t0)
        check_codes(st.W)
        np.savez(out, words=st.W, w=st.w, H2=st.H2)
print(f'END cells changed {int((st.W != W0).sum())}', flush=True)
st.show('END', t0)
