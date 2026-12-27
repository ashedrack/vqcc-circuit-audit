# Copyright 2026 Syed Asad Ali. Apache-2.0.
# Credits: Syed Asad Ali with a team of AI agents (GPT-6 Astra Pro, Gemini 4 Argon, Fable 5.2, Mythos 5.2, Opus 5.5).
"""codes_c2: JOINT decode for one more deg-2 bit-1 relation on a loader that already carries deg-2 relations.

impose_g.py keeps every earlier relation of the loader per row, so a third relation can only use the few pair moves
whose bit-1 toggles avoid all earlier masks (2.4 J measured). Here a row move may toggle any subset tau of the
loader's relations (earlier ones and the new one); the earlier relations stay in S2 as long as, in every block, the
XOR of their toggle patterns lies in RM(2,4) (5 parity checks against the affine functions: constant, l0..l3), and the
new relation reaches S2 when its toggle pattern has the syndrome of (its mismatch xor a shared cubic part). Exact per
block: DP over the 16 rows (options: nothing, or the cheapest move of each signature tau) on the 5 (r+1)-bit syndrome
state; then the shared cubic part (32 choices) is chosen globally and the DP is backtracked. Block 76 carries no
deg-2 condition (its rows 1216-1219 hold no monomial of degree 3). Moves = impose_g's pair moves (+-2/+-4/+-6 on two
words of batch k-1 or k, bit 0, both parity codes and the helper kept), priced exactly (pinned J; one-body rows by
exact error_1 x E1_PRICE); relations of OTHER loaders are kept per row (relg guard) and codes_b3's RELPAR too.
usage: impose_gj.py IN.npz OUT.npz K MASK [nu=350] [BATCHSEL=both]   (IN.rels.json = relations already on IN)
"""
import sys, time, json, os
import numpy as np
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from fastchem import Ref, N
from core2 import State, D35, G2
from relg import gval, rel_ok, mismatch, check_all, load_rels, anf_low
import impose_g as IG

src, out = sys.argv[1], sys.argv[2]
K, MASK = int(sys.argv[3]), int(sys.argv[4])
nu = (float(sys.argv[5]) if len(sys.argv) > 5 else 350.0) / G2
sel = sys.argv[6] if len(sys.argv) > 6 else 'both'
edges = np.load(D35)['tree_edges']
s = np.load(src); W0 = s['words'].astype(np.int64)
rels = load_rels(src[:-4] + '.rels.json') if os.path.exists(src[:-4] + '.rels.json') else []
own = [m for k, m, d in rels if k == K]
others = [r for r in rels if r[0] != K]
allm = own + [MASK]
R = len(allm)
ref = Ref(); t0 = time.time()
st = State(ref, W0, s['w'].astype(float), s['H2'].astype(float), edges, nu)
st.show('start (pinned)', t0)
assert check_all(st.W, rels)
batches = {'both': [K - 1, K], 'k': [K], 'k-1': [K - 1]}[sel]
moves = IG.priced_moves(st, st.W, batches, others)
print(f'priced {sum(len(m[1]) for m in moves)} moves; loader {K} relations {own} + new {MASK} ({time.time()-t0:.0f}s)', flush=True)
# per row and signature: cheapest move
NS = 1 << R
best = np.full((1220, NS), np.inf); pick = {}
for b, R_, NW, JJ, dJ in moves:
    sig = np.zeros(len(R_), dtype=np.int64)
    for i, m in enumerate(allm):
        sig |= (gval(st.W[R_], b, m) ^ gval(NW, b, m)) << i
    for idx in np.flatnonzero(sig):
        r, t, c = int(R_[idx]), int(sig[idx]), float(dJ[idx])
        if c < best[r, t]:
            best[r, t] = c; pick[(r, t)] = NW[idx]
best = np.where(np.isfinite(best), np.maximum(best, 1e-9), np.inf)
LOW = np.arange(16)
SYN = np.array([1 | (((l >> 0) & 1) << 1) | (((l >> 1) & 1) << 2) | (((l >> 2) & 1) << 3) | (((l >> 3) & 1) << 4)
                for l in LOW])                      # row l's contribution to the 5 checks <., 1>, <., l0..l3>
NB = 5 * R; NST = 1 << NB


def contrib(t, l):
    v = 0
    for i in range(R):
        if t >> i & 1:
            v |= int(SYN[l]) << (5 * i)
    return v


def dp_block(h, keep_choices):
    """min cost to reach every syndrome state (and the choices for backtracking when asked)."""
    dp = np.full(NST, np.inf); dp[0] = 0.0
    choices = np.zeros((16, NST), dtype=np.int8) if keep_choices else None
    idx = np.arange(NST)
    for l in range(16):
        r = 16 * h + l
        nd = dp.copy()
        ch = np.zeros(NST, dtype=np.int8) if keep_choices else None
        if r < 1220:
            for t in range(1, NS):
                c = best[r, t]
                if not np.isfinite(c):
                    continue
                cand = dp[idx ^ contrib(t, l)] + c
                better = cand < nd
                nd[better] = cand[better]
                if keep_choices:
                    ch[better] = t
        dp = nd
        if keep_choices:
            choices[l] = ch
    return dp, choices


def syndrome(pattern16):
    v = 0
    for l in range(16):
        if pattern16[l]:
            v ^= int(SYN[l])
    return v


from parity_code import CUBTAB
Dm = mismatch(st.W, K, MASK)
Dp = np.zeros(1232, dtype=np.uint8); Dp[:1220] = Dm
Dh = Dp.reshape(77, 16)
cost_c = np.zeros((76, 32))
tg = np.zeros((76, 32), dtype=np.int64)
for h in range(76):
    dp, _ = dp_block(h, False)
    for c in range(32):
        tg[h, c] = syndrome(Dh[h] ^ CUBTAB[c]) << (5 * (R - 1))
        cost_c[h, c] = dp[tg[h, c]]
print(f'block DPs done ({time.time()-t0:.0f}s)', flush=True)
totc = cost_c.sum(0)
c = int(np.argmin(totc))
bestc = (float(totc[c]), c, [int(tg[h, c]) for h in range(76)])
tot, c, targets = bestc
assert np.isfinite(tot), 'no finite joint solution'
Wn = st.W.copy(); rows = 0
for h in range(76):
    state = targets[h]
    if state == 0:
        continue
    _, chs_h = dp_block(h, True)
    for l in range(15, -1, -1):
        t = int(chs_h[l][state])
        if t:
            r = 16 * h + l
            Wn[r] = pick[(r, t)]; rows += 1
            state ^= contrib(t, l)
    assert state == 0
newrels = rels + [(K, MASK, 2)]
assert check_all(Wn, newrels), 'joint relation check failed'
m2, w2, H22, e2, J2 = st.trial(Wn)
print(f'joint relation (k={K}, mask={MASK:05b}): rows {rows}, additive dJ {tot:.4f}, exact dJ {J2 - st.J:.4f}, '
      f'shared cubic part {c}', flush=True)
st.accept(Wn, m2, w2, H22, e2, J2)
from parity_code import in_S, in_S2, parity_bit
for b in range(3, 15):
    assert in_S(parity_bit(st.W, b, 1) ^ parity_bit(W0, b, 1)) and in_S2(parity_bit(st.W, b, 2) ^ parity_bit(W0, b, 2)), b
assert ((st.W & 1) == (W0 & 1)).all() and (st.W[:, :15] == W0[:, :15]).all()
assert ((((st.W >> 7) ^ (st.W >> 6)) & 1) == (((W0 >> 7) ^ (W0 >> 6)) & 1)).all()
np.savez(out, words=st.W, w=st.w, H2=st.H2)
json.dump([[k, m, d] for k, m, d in newrels], open(out[:-4] + '.rels.json', 'w'))
print(f'  error_1 now {1e3 * st.m.metrics(st.w, st.H2)["error_1"]:.4f} mHa', flush=True)
st.show('END', t0)
