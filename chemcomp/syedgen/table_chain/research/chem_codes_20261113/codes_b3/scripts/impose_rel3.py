# Copyright 2026 Syed Asad Ali. Apache-2.0.
# Credits: Syed Asad Ali with a team of AI agents (GPT-6 Astra Pro, Gemini 4 Argon, Fable 5.2, Mythos 5.2, Opus 5.5).
"""codes_b3 impose_rel3.py: like impose_rel.py for a general parity bit BIT (env, default 3) and degree DEG (env,
default 2: quadratic target S2 / 1: affine target S). Moves of batch b flip the BIT parity only (bit 0, both code
parities and every other relative parity kept): singles +-8/+-24 (BIT 3) and in-tuple pairs from {+-2,+-4,+-6}^2.
Original docstring of impose_rel.py: impose RELATIVE bit-2 parity codes P2(b) xor P2(b-1) in S (affine per block + shared nonlinear pure-low
part) for the batches b in BATCHES, by the min-cost coset decode of impose1.py (exact pinned prices of the tuple moves
of batch b that flip its bit-2 parity only; one-body rows cost 1e-6). The loader-b tensor then gains one relation in
every quadratic and cubic low coordinate (ranks 28/28 instead of 29/28): 188 products instead of 189 (measured).
Batch b's change pattern lies in S2, so its coset relation with batch b+1 (loader b+1) is kept.
   impose_rel.py IN.npz OUT.npz BATCHES nu_rel
"""
import sys, time, numpy as np
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from fastchem import Ref, decode, N
from flipcost import helper_ok
from parity_code import decode_coset, decode_coset_quad, parity_bit, in_S, in_S2
import os
BIT = int(os.environ.get('BIT', '3')); DEG = int(os.environ.get('DEG', '2'))
from core2 import State, price_rows, D35, G2, parities

src, out = sys.argv[1], sys.argv[2]
BATCHES = [int(x) for x in sys.argv[3].split(',')]
nu = float(sys.argv[4]) / G2 if len(sys.argv) > 4 else 350.0 / G2
edges = np.load(D35)['tree_edges']
s = np.load(src); W0 = s['words'].astype(np.int64)
ref = Ref(); t0 = time.time()
st = State(ref, W0, s['w'].astype(float), s['H2'].astype(float), edges, nu)
st.show('start (pinned)', t0)
ONE_BODY_COST = 1e-6


def moves_pattern(W, b, want):
    """rows/new rows of batch-b moves that flip parity BIT only (keep bit 0, P1, P2 and every other parity)."""
    T = W; rows = np.arange(len(W)); R_, NW = [], []
    tb = T[:, 5 * b:5 * b + 5]
    par = lambda X, k: np.bitwise_xor.reduce((X >> k) & 1, axis=1)
    p = [par(tb, k) for k in range(8)]
    mv = [((j, s_),) for j in range(5) for s_ in (8, -8, 24, -24, 16, -16, 32, -32, 48, -48)]
    mv += [((j1, s1), (j2, s2)) for j1 in range(5) for j2 in range(j1 + 1, 5) for s1 in (2, -2, 4, -4, 6, -6) for s2 in (2, -2, 4, -4, 6, -6)]
    for m in mv:
        nb_ = tb.copy(); ok = np.ones(len(T), bool)
        for j, s_ in m:
            nb_[:, j] = (tb[:, j] + s_) % 256; ok &= helper_ok(tb[:, j], nb_[:, j])
        ok &= ((nb_ & 1) == (tb & 1)).all(1)
        for k in range(1, 7):          # every other parity (bits 1-6) kept: earlier relative codes survive
            if k != BIT:
                ok &= par(nb_, k) == p[k]
        ok &= par(nb_, BIT) != p[BIT]
        X = T[ok].copy(); X[:, 5 * b:5 * b + 5] = nb_[ok]
        R_.append(rows[ok]); NW.append(X)
    return np.concatenate(R_), np.concatenate(NW)


for b in BATCHES:
    Wn = st.W.copy()
    co, pG = st.coster()
    R_, NW = moves_pattern(st.W, b, 2)
    cost = np.full(1220, np.inf); arg = np.full(1220, -1)
    two = R_ >= N
    dJ = np.full(len(R_), ONE_BODY_COST)
    if two.any():
        dJ[two], _ = price_rows(co, R_[two], NW[two], edges, nu, pG)
    OBW = float(os.environ.get('OBW', '0.003'))   # codes_b3: J per mHa^2 of error_1^2 for one-body flips
    if OBW > 0 and (~two).any():
        from onebody_cost import e1_setup, e1_dcost
        ctx = e1_setup(ref, st.W, st.w, st.H2, edges)
        dJ[~two] = np.maximum(OBW * e1_dcost(R_[~two], NW[~two], ctx, edges), 1e-6)
    order = np.lexsort((dJ, R_))
    _, first = np.unique(R_[order], return_index=True)
    sel = order[first]
    cost[R_[sel]] = dJ[sel]; arg[R_[sel]] = sel
    D = parity_bit(st.W, b, BIT) ^ parity_bit(st.W, b - 1, BIT)
    cc = np.where(np.isfinite(cost), np.maximum(cost, 1e-12), np.inf)
    val, F, _ = (decode_coset if DEG == 1 else decode_coset_quad)(D, cc)
    idx = np.nonzero(F)[0]
    assert np.isfinite(cost[idx]).all()
    for a in idx:
        Wn[a] = NW[arg[a]]
    print(f'batch {b}: flips {len(idx)} (one-body {int((idx < N).sum())}), additive dJ {float(cost[idx].sum()):.4f}', flush=True)
    m2, w2, H22, e2, J2 = st.trial(Wn)
    st.accept(Wn.copy(), m2, w2, H22, e2, J2)
    st.show(f'  after batch {b}', t0)
    assert (in_S if DEG == 1 else in_S2)(parity_bit(st.W, b, BIT) ^ parity_bit(st.W, b - 1, BIT)), b
for b in range(3, 15):
    assert in_S(parity_bit(st.W, b, 1) ^ parity_bit(st.W, 7, 1)) and in_S2(parity_bit(st.W, b, 2) ^ parity_bit(st.W, 7, 2)), b
assert ((st.W & 1) == (W0 & 1)).all() and (st.W[:, :15] == W0[:, :15]).all()
print('cells changed', int((st.W != W0).sum()), flush=True)
np.savez(out, words=st.W, w=st.w, H2=st.H2)
st.show('END', t0)
