# Copyright 2026 Syed Asad Ali. Apache-2.0.
# Credits: Syed Asad Ali with a team of AI agents (GPT-6 Astra Pro, Gemini 4 Argon, Fable 5.2, Mythos 5.2, Opus 5.5).
"""L phase of codes_b2: change the LSB code representative of single columns.

In batches 3-14 bit 0 of every word is affine in the four low address bits inside each 16-address block (no shared
nonlinear part; measured on D35). Flipping bit 0 of column t on an affine set of one block keeps that code (and every
loader's LSB relation). The flip is the carry-free odd step (+1 if bit 0 = 0, -1 if bit 0 = 1), so bits 1-7, both
parities and the helper stay. Per row and column the move is priced exactly (pinned J); per (t, h) the best of the
31 nonzero affine sets is taken; negative block moves are accepted greedily on the exact pinned J.
   lphase.py IN.npz OUT.npz [rounds] [nu_rel] [budget_s]
"""
import sys, time, numpy as np
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from fastchem import Ref, decode, N
from parity_code import AFF
from core2 import State, price_rows, D35, G2

import os as _os
FB = int(_os.environ.get('FB', '3'))      # first coded batch (3: D35 layout; 1: codes on batches 1-14)

src, out = sys.argv[1], sys.argv[2]
ROUNDS = int(sys.argv[3]) if len(sys.argv) > 3 else 1
nu = (float(sys.argv[4]) if len(sys.argv) > 4 else 85.0) / G2
BUDGET = float(sys.argv[5]) if len(sys.argv) > 5 else 600.0
edges = np.load(D35)['tree_edges']
s = np.load(src); W0 = s['words'].astype(np.int64)
ref = Ref(); t0 = time.time()
st = State(ref, W0, s['w'].astype(float), s['H2'].astype(float), edges, nu)
st.show('start (pinned)', t0)
ROW0 = 80
COLS = range(5 * FB, 75)


def lround():
    ta = time.time()
    co, pG = st.coster()
    W = st.W
    rows = np.arange(ROW0, len(W))
    R_, NW, T_ = [], [], []
    for t in COLS:
        X = W[rows].copy()
        X[:, t] = np.where(X[:, t] & 1, X[:, t] - 1, X[:, t] + 1)
        R_.append(rows); NW.append(X); T_.append(np.full(len(rows), t))
    R_ = np.concatenate(R_); NW = np.concatenate(NW); T_ = np.concatenate(T_)
    dJ, _ = price_rows(co, R_, NW, edges, nu, pG)
    c = np.zeros((75, 1232)); c[T_, R_] = dJ
    groups, gdJ = [], []
    for t in COLS:
        for h in range(ROW0 // 16, 77):
            cc = c[t, 16 * h:16 * h + 16]
            tab = AFF[1:].astype(float) @ cc
            i = int(np.argmin(tab))
            if tab[i] < -1e-6:
                sel = 16 * h + np.nonzero(AFF[i + 1])[0]
                sel = sel[sel < 1220]
                groups.append((sel, t)); gdJ.append(float(tab[i]))
    gdJ = np.array(gdJ)
    print(f'  L: priced {len(dJ)} flips (negative {int((dJ < 0).sum())}); {len(groups)} negative block moves, predicted sum {gdJ.sum() if len(gdJ) else 0:.4f}, best {np.sort(gdJ)[:3]} ({time.time()-ta:.0f}s)', flush=True)
    order = [i for i in np.argsort(gdJ)]
    chunk, applied, tr = 8, 0, time.time()
    pending = order
    while pending and time.time() - tr < BUDGET:
        pick = pending[:chunk]
        Wn = st.W.copy()
        for i in pick:
            r, t = groups[i]
            Wn[r, t] = np.where(Wn[r, t] & 1, Wn[r, t] - 1, Wn[r, t] + 1)
        m2, w2, H22, e2, J2 = st.trial(Wn)
        if J2 < st.J - 1e-9:
            st.accept(Wn, m2, w2, H22, e2, J2); applied += len(pick)
            pending = pending[len(pick):]; chunk = min(chunk * 2, 128)
        else:
            if chunk == 1:
                pending = pending[1:]
            chunk = max(1, chunk // 4)
    return applied


def check_codes(W):
    from parity_code import in_S, in_S2, parity_bit
    from relations import anf, FREE
    POP = np.array([bin(l).count('1') for l in range(16)])
    m = np.zeros((77, 16), bool); m[:, POP >= 2] = True; m &= ~FREE
    for b in range(FB, 15):
        assert in_S(parity_bit(W, b, 1) ^ parity_bit(W0, b, 1)), ('bit1', b)
        assert in_S2(parity_bit(W, b, 2) ^ parity_bit(W0, b, 2)), ('bit2', b)
    for t in COLS:
        cf = anf(((W[:, t] & 1).astype(np.uint8))[:, None])[:, :, 0]
        assert cf[m].sum() == 0, ('lsb', t)
    assert (W[:, :5 * FB] == W0[:, :5 * FB]).all() and (W[:N] == W0[:N]).all()
    assert (((W >> 7) ^ (W >> 6)) & 1 == ((W0 >> 7) ^ (W0 >> 6)) & 1).all()


for rd in range(ROUNDS):
    J0 = st.J
    n = lround()
    st.show(f'L round {rd}: applied {n} block moves, dJ {st.J - J0:+.5f}', t0)
    check_codes(st.W)
    np.savez(out, words=st.W, w=st.w, H2=st.H2)
st.show('END', t0)
