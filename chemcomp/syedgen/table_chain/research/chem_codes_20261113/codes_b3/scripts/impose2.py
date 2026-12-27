# Copyright 2026 Syed Asad Ali. Apache-2.0.
# Credits: Syed Asad Ali with a team of AI agents (GPT-6 Astra Pro, Gemini 4 Argon, Fable 5.2, Mythos 5.2, Opus 5.5).
"""Fresh code imposition with LSB codes for uncoded batches (codes_b2 lever 3: codes on batches 1-14).
Stage 0 (new): for every column of the batches in LSBB (e.g. 1,2) put bit 0 into the per-block affine LSB code
(no shared part, as in D35's coded columns): per (column, block) the affine pattern with the cheapest exact pinned
price of carry-free +-1 flips (one-body rows: tiny cost). Then, as impose1 (codes_b2 line F): batches BATCHES into batch 7's bit-1 (affine S) and bit-2
(quadratic S2) cosets, with exact pinned prices of the RICH tuple move set per row (singles +-2/4/6 and in-tuple pairs
from {+-2,+-4}^2; codes_b's impose0 used only carry-free +-2 / +-4 singles).
Stage 1: per row the cheapest move that flips the bit-1 parity of the batch and keeps its bit-2 parity; exact
minimum-cost coset decode (parity_code.decode_coset, signed costs). Stage 2 (repriced at the new table): cheapest
move flipping bit-2 only; decode_coset_quad. One-body rows cost a tiny constant (error_1 is repaired by ob2 later).
   impose1.py IN.npz OUT.npz BATCHES nu_rel
"""
import sys, time, numpy as np
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from fastchem import Ref, decode, N
from flipcost import helper_ok
from parity_code import decode_coset, decode_coset_quad, parity_bit, in_S, in_S2
from core2 import State, price_rows, D35, G2, parities

src, out = sys.argv[1], sys.argv[2]
BATCHES = [int(x) for x in sys.argv[3].split(',')]
nu = float(sys.argv[4]) / G2 if len(sys.argv) > 4 else 85.0 / G2
LSBB = [int(x) for x in sys.argv[5].split(',')] if len(sys.argv) > 5 else []
edges = np.load(D35)['tree_edges']
s = np.load(src); W0 = s['words'].astype(np.int64)
ref = Ref(); t0 = time.time()
st = State(ref, W0, s['w'].astype(float), s['H2'].astype(float), edges, nu)
st.show('start (pinned)', t0)
ONE_BODY_COST = 1e-6


def moves_pattern(W, b, want):
    """all rows: tuple moves of batch b whose parity change pattern == want (1: bit1 only, 2: bit2 only)."""
    T = W; rows = np.arange(len(W)); R_, NW = [], []
    tb = T[:, 5 * b:5 * b + 5]
    p1, p2 = parities(T, b)
    mv = [((j, s_),) for j in range(5) for s_ in (2, -2, 4, -4, 6, -6)]
    mv += [((j1, s1), (j2, s2)) for j1 in range(5) for j2 in range(j1 + 1, 5) for s1 in (2, -2, 4, -4) for s2 in (2, -2, 4, -4)]
    for m in mv:
        nb_ = tb.copy(); ok = np.ones(len(T), bool)
        for j, s_ in m:
            nb_[:, j] = (tb[:, j] + s_) % 256; ok &= helper_ok(tb[:, j], nb_[:, j])
        q1 = np.bitwise_xor.reduce((nb_ >> 1) & 1, axis=1); q2 = np.bitwise_xor.reduce((nb_ >> 2) & 1, axis=1)
        ok &= ((q1 ^ p1) + 2 * (q2 ^ p2)) == want
        X = T[ok].copy(); X[:, 5 * b:5 * b + 5] = nb_[ok]
        R_.append(rows[ok]); NW.append(X)
    return np.concatenate(R_), np.concatenate(NW)


from parity_code import AFF
for b in LSBB:
    for t in range(5 * b, 5 * b + 5):
        co, pG = st.coster()
        rows = np.arange(len(st.W))
        NW = st.W.copy()
        NW[:, t] = np.where(NW[:, t] & 1, NW[:, t] - 1, NW[:, t] + 1)
        dJ = np.full(len(rows), ONE_BODY_COST)
        two = rows >= N
        dJ[two], _ = price_rows(co, rows[two], NW[two], edges, nu, pG)
        c = np.zeros(1232); c[:1220] = np.maximum(dJ, 1e-12)
        lsb = np.zeros(1232, dtype=np.uint8); lsb[:1220] = (st.W[:, t] & 1)
        Wn = st.W.copy(); nflip = 0
        for h in range(77):
            real = np.arange(16) + 16 * h < 1220
            x = lsb[16 * h:16 * h + 16][None, :] ^ AFF                      # (32,16) flips for each affine target
            tot = (x * c[16 * h:16 * h + 16][None, :] * real[None, :]).sum(1)
            a = int(np.argmin(tot))
            fl = np.nonzero(x[a].astype(bool) & real)[0] + 16 * h
            Wn[fl, t] = NW[fl, t]; nflip += len(fl)
        m2, w2, H22, e2, J2 = st.trial(Wn)
        st.accept(Wn, m2, w2, H22, e2, J2)
        print(f'LSB column {t}: {nflip} flips ({time.time()-t0:.0f}s)', flush=True)
    st.show(f'  after LSB batch {b}', t0)

for bit in (1, 2):
    Wn = st.W.copy()
    for b in BATCHES:
        co, pG = st.coster()
        R_, NW = moves_pattern(st.W, b, bit)
        cost = np.full(1220, np.inf); arg = np.full(1220, -1)
        two = R_ >= N
        dJ = np.full(len(R_), ONE_BODY_COST)
        if two.any():
            dJ[two], _ = price_rows(co, R_[two], NW[two], edges, nu, pG)
        order = np.lexsort((dJ, R_))
        _, first = np.unique(R_[order], return_index=True)
        sel = order[first]
        cost[R_[sel]] = dJ[sel]; arg[R_[sel]] = sel
        D = parity_bit(st.W, b, bit) ^ parity_bit(st.W, 7, bit)
        cc = np.where(np.isfinite(cost), np.maximum(cost, 1e-12), np.inf)   # flips only where the code forces them
        val, F, _ = (decode_coset if bit == 1 else decode_coset_quad)(D, cc)
        val = float(cost[np.nonzero(F)[0]].sum())
        idx = np.nonzero(F)[0]
        assert np.isfinite(cost[idx]).all()
        for a in idx:
            Wn[a] = NW[arg[a]]
        print(f'bit {bit} batch {b}: flips {len(idx)} (one-body {int((idx < N).sum())}), additive dJ {val:.4f} ({time.time()-t0:.0f}s)', flush=True)
        # apply batch by batch so that the next batch is priced on the updated table
        m2, w2, H22, e2, J2 = st.trial(Wn)
        st.accept(Wn.copy(), m2, w2, H22, e2, J2)
        st.show(f'  after bit {bit} batch {b}', t0)
for b in BATCHES:
    assert in_S(parity_bit(st.W, b, 1) ^ parity_bit(st.W, 7, 1)) and in_S2(parity_bit(st.W, b, 2) ^ parity_bit(st.W, 7, 2)), b
FBX = min(BATCHES + LSBB)
assert (st.W[:, :5 * FBX] == W0[:, :5 * FBX]).all()
from relations import anf, FREE
POP = np.array([bin(l).count('1') for l in range(16)])
msk = np.zeros((77, 16), bool); msk[:, POP >= 2] = True; msk &= ~FREE
for t in range(5 * FBX, 75):
    assert anf(((st.W[:, t] & 1).astype(np.uint8))[:, None])[:, :, 0][msk].sum() == 0, ('lsb code', t)
keepcols = [t for t in range(75) if t // 5 not in LSBB]
assert ((st.W[:, keepcols] & 1) == (W0[:, keepcols] & 1)).all()
print('cells changed', int((st.W != W0).sum()), flush=True)
np.savez(out, words=st.W, w=st.w, H2=st.H2)
st.show('END', t0)
