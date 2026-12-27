# Copyright 2026 Syed Asad Ali. Apache-2.0.
# Credits: Syed Asad Ali with a team of AI agents (GPT-6 Astra Pro, Gemini 4 Argon, Fable 5.2, Mythos 5.2, Opus 5.5).
"""codes_b3 ob4L.py = ob4.py + env FREEPAR (batches whose bit-1 / bit-2 parities are free, e.g. the LSB-coded batches 1-2).
ob4 (codes_b3) = ob3 restricted to cells outside the 68-AND cache planes: a one-body cell (row 16h+l, l<=3, column of
batch c) is FROZEN when block h is in alpha_c or alpha_{c+1} (the cache loaders listed in ALPHAS.json); block patterns
on constrained blocks must be constant on rows 0..3 (syndrome-neutral). usage: ob4.py IN OUT SWEEPS ALPHAS.json
ob3 = ob2 + parity code-representative changes on the one-body blocks 0-3 (codes_b2): error_1 only (one-body rows 0..75 do not enter E2 or lambda).

error_1^2 = ||R1||^2, R1 = sum_j ml_j v_j v_j^T - h1' (h1' fixed by the weights and the two-body words). Replacing
row a's vector v by v' changes it exactly by 2 ml_a (v'^T R1 v' - v^T R1 v) + ml_a^2 (2 - 2 (v.v')^2).
Moves (all keep bit 0, the helper, both parities of batches 3-14, and leave columns 0-14 alone):
  1. per row: the D-phase set (singles +-8/+-16, in-tuple pairs from {+-2,+-4,+-6}^2) priced exactly, plus chains of
     several of them on a per-row quadratic model (finite differences in word steps of 2), best exact one applied;
  2. LSB code representative per (column, block 0..3): carry-free +-1 flips on an affine set of the block, exact.
   ob2.py IN.npz OUT.npz [sweeps]
"""
import sys, time, numpy as np
from pathlib import Path
from scipy.optimize import linear_sum_assignment
sys.path.insert(0, str(Path(__file__).resolve().parent))
from fastchem import Ref, Model, decode, N
from flipcost import helper_ok
from parity_code import AFF, QUAD
PAT = (AFF[:, None, :].astype(np.int64) + 2 * QUAD[None, :, :].astype(np.int64))
from core2 import D35

import os as _os
FB = int(_os.environ.get('FB', '3'))
FREEPAR = {int(x) for x in _os.environ.get('FREEPAR', '').split(',') if x}   # codes_b3 ob4L: batches without parity codes (only bit 0 kept): single even steps and parity-free pairs      # first coded batch (3: D35 layout; 1: codes on batches 1-14)

from relg import load_rels as _load_rels, rel_ok as _rel_ok, check_all as _check_rels, batch_masks as _bm, g_delta_ok as _gok
RELS = _load_rels(_os.environ.get('RELS', ''))   # codes_c2: extra bit-1 relations kept by every move
RBM = _bm(RELS)

src, out = sys.argv[1], sys.argv[2]
SWEEPS = int(sys.argv[3]) if len(sys.argv) > 3 else 6
import json as _json
ALPHAS = {int(r['k']): int(r['alpha']) for r in _json.load(open(sys.argv[4]))}
FROZEN = np.zeros((76, 75), bool)
for _k, _a in ALPHAS.items():
    for _c in (_k - 1, _k):
        for _h in range(5):
            if _a >> _h & 1:
                for _l in range(4):
                    if 16 * _h + _l < 76:
                        FROZEN[16 * _h + _l, 5 * _c:5 * _c + 5] = True
print('frozen one-body cells', int(FROZEN.sum()), 'loaders', sorted(ALPHAS), flush=True)
RELB = {int(x) for x in _os.environ.get('RELBATCHES', '').split(',') if x}
sys.path.insert(0, str(Path(__file__).resolve().parent))
from relguard import ok_rows as _rg_ok, RELP as _RELP, bit2_affine_only as _rg_b2
RELB |= {b for b in range(3, 15) if _RELP and _rg_b2(b)}
print('relative bit-2 batches (affine bit-2 changes only):', sorted(RELB), flush=True)
edges = np.load(D35)['tree_edges']
s = np.load(src); W = s['words'].astype(np.int64).copy(); w = s['w'].astype(float); H2 = s['H2'].astype(float)
W0 = W.copy()
ref = Ref(); t0 = time.time()
m = Model(ref); m.set_vectors(decode(W, edges)); e = m.metrics(w, H2)
Woff = H2 - w.sum(1); coef = np.einsum('rbc,rc->rb', w, Woff).reshape(-1)
h1p = ref.h1_base - (m.U.T * coef) @ m.U
lam, phi = np.linalg.eigh(h1p)
V1 = decode(W[:N], edges)
ov = np.abs(V1 @ phi); qi, ii = linear_sum_assignment(-ov)
perm = np.empty(N, dtype=int); perm[qi] = ii
ml = lam[perm]
R1 = (V1.T * ml) @ V1 - h1p
print(f'start error_1 {np.sqrt(np.sum(R1 * R1))*1e3:.4f} mHa (metrics {e["error_1"]*1e3:.4f})', flush=True)
COLS = np.arange(5 * FB, 75); NC = len(COLS)
STEPS2 = [(a, b) for a in (2, -2, 4, -4, 6, -6) for b in (2, -2, 4, -4, 6, -6)]
if _os.environ.get('RELPAR'):   # codes_b3: parity-neutral larger pairs (bits 3/4 move in two words of the tuple)
    STEPS2 += [(a, b) for a in (8, -8, 16, -16) for b in (8, -8, 16, -16)]
IU = np.triu_indices(NC, 1)


def dcost(a, Vn):
    v = V1[a]
    qn = np.einsum('ip,pq,iq->i', Vn, R1, Vn); qo = v @ R1 @ v
    return 2 * ml[a] * (qn - qo) + ml[a] ** 2 * (2 - 2 * (Vn @ v) ** 2)


def apply_row(a, newrow):
    global R1
    vn = decode(newrow[None, :], edges)[0]; v = V1[a]
    R1 = R1 + ml[a] * (np.outer(vn, vn) - np.outer(v, v))
    V1[a] = vn; W[a] = newrow


def moves(row, a):
    mv = []
    for ci, t in enumerate(COLS):
        if FROZEN[a, t]: continue
        for d in ((2, -2, 4, -4, 6, -6, 8, -8, 16, -16) if (t // 5) in FREEPAR else (8, -8, 16, -16)):
            if helper_ok(row[t], (row[t] + d) % 256):
                if _RELP:
                    b_ = t // 5; n5 = row[5 * b_:5 * b_ + 5].copy(); n5[t - 5 * b_] = (row[t] + d) % 256
                    if not _rg_ok(row[5 * b_:5 * b_ + 5], n5, b_): continue
                mv.append((ci, d, -1, 0))
    for b in range(FB, 15):
        tb = row[5 * b:5 * b + 5]
        p1 = np.bitwise_xor.reduce((tb >> 1) & 1); p2 = np.bitwise_xor.reduce((tb >> 2) & 1)
        for j1 in range(5):
            for j2 in range(j1 + 1, 5):
                if FROZEN[a, 5 * b + j1] or FROZEN[a, 5 * b + j2]: continue
                for s1, s2 in STEPS2:
                    n1 = (tb[j1] + s1) % 256; n2 = (tb[j2] + s2) % 256
                    if not (helper_ok(tb[j1], n1) and helper_ok(tb[j2], n2)): continue
                    nb_ = tb.copy(); nb_[j1] = n1; nb_[j2] = n2
                    if b not in FREEPAR and (np.bitwise_xor.reduce((nb_ >> 1) & 1) != p1 or np.bitwise_xor.reduce((nb_ >> 2) & 1) != p2): continue
                    if RELS and not _gok(RBM, b, [(j1, tb[j1], n1), (j2, tb[j2], n2)]): continue
                    if _RELP and not _rg_ok(tb, nb_, b): continue
                    mv.append((5 * b + j1 - 5 * FB, s1, 5 * b + j2 - 5 * FB, s2))
    return np.array(mv, dtype=np.int64)


def build(row, mv_list):
    r = row.copy()
    for c1, d1, c2, d2 in mv_list:
        r[COLS[c1]] = (r[COLS[c1]] + d1) % 256
        if c2 >= 0: r[COLS[c2]] = (r[COLS[c2]] + d2) % 256
    return r


def row_step(a):
    row = W[a]
    mv = moves(row, a)
    if len(mv) == 0:
        return np.inf, row
    Y = np.repeat(row[None, :], len(mv), axis=0)
    Y[np.arange(len(mv)), COLS[mv[:, 0]]] += mv[:, 1]
    two = mv[:, 2] >= 0
    Y[np.nonzero(two)[0], COLS[mv[two, 2]]] += mv[two, 3]
    pr = dcost(a, decode(Y % 256, edges))
    X = np.repeat(row[None, :], 2 * NC + len(IU[0]), axis=0)
    X[np.arange(NC), COLS] += 2; X[NC + np.arange(NC), COLS] -= 2
    X[2 * NC + np.arange(len(IU[0])), COLS[IU[0]]] += 2; X[2 * NC + np.arange(len(IU[0])), COLS[IU[1]]] += 2
    f = dcost(a, decode(X % 256, edges))
    fp, fm, fpp = f[:NC], f[NC:2 * NC], f[2 * NC:]
    H = np.diag(fp + fm); Hc = fpp - fp[IU[0]] - fp[IU[1]]; H[IU] = Hc; H[IU[1], IU[0]] = Hc
    I1, K1 = mv[:, 0], mv[:, 1] / 2.0
    I2 = np.where(two, mv[:, 2], mv[:, 0]); K2 = np.where(two, mv[:, 3] / 2.0, 0.0)
    props = []
    order = np.argsort(pr)[:12]
    for st in order:
        chosen = [int(st)]; kc = np.zeros(NC); used = np.zeros(NC, bool)
        kc[I1[st]] += K1[st]; kc[I2[st]] += K2[st]; used[I1[st]] = used[I2[st]] = True
        props.append(list(chosen))
        for _ in range(10):
            Hk = H @ kc
            dl = pr + K1 * Hk[I1] + K2 * Hk[I2]
            dl[used[I1] | used[I2]] = np.inf
            c_ = int(np.argmin(dl))
            if not dl[c_] < -1e-14: break
            chosen.append(c_); kc[I1[c_]] += K1[c_]; kc[I2[c_]] += K2[c_]; used[I1[c_]] = used[I2[c_]] = True
            props.append(list(chosen))
    rows = np.array([build(row, [tuple(mv[c]) for c in p]) for p in props])
    ex = dcost(a, decode(rows, edges))
    i = int(np.argmin(ex))
    return ex[i], rows[i]


def lsb_blocks():
    applied = 0
    for h in range(4):
        rs = np.arange(16 * h, 16 * h + 16)
        for t in COLS:
            best = None
            con = FROZEN[16 * h:16 * h + 4, t].any()
            for ai in range(1, 32):
                if con and AFF[ai][:4].min() != AFF[ai][:4].max(): continue
                sel = rs[AFF[ai].astype(bool)]
                nr = W[sel].copy(); nr[:, t] = np.where(nr[:, t] & 1, nr[:, t] - 1, nr[:, t] + 1)
                Vn = decode(nr, edges)
                D = np.zeros_like(R1)
                for k, a in enumerate(sel):
                    D += ml[a] * (np.outer(Vn[k], Vn[k]) - np.outer(V1[a], V1[a]))
                d = 2 * np.sum(R1 * D) + np.sum(D * D)
                if best is None or d < best[0]: best = (d, sel, nr)
            if best[0] < -1e-14:
                for k, a in enumerate(best[1]):
                    apply_row(a, best[2][k])
                applied += 1
    return applied


def coset_blocks():
    """per (batch 3..14, block 0..3): flip the bit-1 parity on an affine set and/or the bit-2 parity on a quadratic set
    of the block (stays in the common coset), cheapest exact d(e1^2) pattern move per row, additive table, exact check."""
    applied = 0
    mvs = [((j, s_),) for j in range(5) for s_ in (2, -2, 4, -4, 6, -6)]
    mvs += [((j1, s1), (j2, s2)) for j1 in range(5) for j2 in range(j1 + 1, 5) for s1 in (2, -2, 4, -4) for s2 in (2, -2, 4, -4)]
    for b in range(FB, 15):
        for h in range(4):
            rs = np.arange(16 * h, 16 * h + 16)
            cost = np.full((4, 16), np.inf); cost[0] = 0.0; best_row = {}
            for li, a in enumerate(rs):
                row = W[a]; tb = row[5 * b:5 * b + 5]
                p1 = np.bitwise_xor.reduce((tb >> 1) & 1); p2 = np.bitwise_xor.reduce((tb >> 2) & 1)
                cand, pats = [], []
                for m in mvs:
                    nb_ = tb.copy(); ok = True
                    for j, s_ in m:
                        nb_[j] = (tb[j] + s_) % 256; ok &= bool(helper_ok(tb[j], nb_[j]))
                    if not ok: continue
                    if _RELP:
                        g_ = [k for k in range(3, 7) if k in (_RELP.get(b, set()) | _RELP.get(b + 1, set()))]
                        if any(np.bitwise_xor.reduce((nb_ >> k) & 1) != np.bitwise_xor.reduce((tb >> k) & 1) for k in g_): continue
                    q1 = np.bitwise_xor.reduce((nb_ >> 1) & 1); q2 = np.bitwise_xor.reduce((nb_ >> 2) & 1)
                    pat = int((q1 ^ p1) + 2 * (q2 ^ p2))
                    if pat == 0: continue
                    if RELS and not _gok(RBM, b, [(j, tb[j], nb_[j]) for j in range(5)]): continue
                    r_ = row.copy(); r_[5 * b:5 * b + 5] = nb_; cand.append(r_); pats.append(pat)
                if not cand: continue
                cand = np.array(cand); pats = np.array(pats)
                d = dcost(a, decode(cand, edges))
                for pt in (1, 2, 3):
                    sel = np.nonzero(pats == pt)[0]
                    if len(sel):
                        i = sel[np.argmin(d[sel])]
                        cost[pt, li] = d[i]; best_row[(pt, li)] = cand[i]
            tab = cost[PAT, np.arange(16)].sum(-1); tab[0, 0] = np.inf
            if FROZEN[16 * h:16 * h + 4, 5 * b:5 * b + 5].any(): tab[PAT[:, :, :4].any(-1)] = np.inf
            if b in RELB: tab[:, 32:] = np.inf      # codes_b3: relative bit-2 codes need affine bit-2 changes
            k = int(np.argmin(tab)); al, be = divmod(k, 2048)
            if not tab[al, be] < -1e-12: continue
            pat = PAT[al, be]
            # exact: apply sequentially, keep only if the total exact change is negative
            saveR1, saveV, saveW = R1.copy(), V1.copy(), W.copy()
            e_old = float(np.sum(R1 * R1))
            for li in range(16):
                if pat[li]:
                    apply_row(int(rs[li]), best_row[(int(pat[li]), li)])
            if float(np.sum(R1 * R1)) < e_old - 1e-14:
                applied += 1
            else:
                R1[:] = saveR1; V1[:] = saveV; W[:] = saveW
    return applied


for sw in range(SWEEPS):
    e_before = np.sqrt(np.sum(R1 * R1))
    n_rows = 0
    for a in np.argsort(-np.abs(ml)):
        d, newrow = row_step(int(a))
        if d < -1e-14:
            apply_row(int(a), newrow); n_rows += 1
    n_l = 0 if _os.environ.get("OB4_NOLSB") else lsb_blocks()
    n_c = 0 if _os.environ.get("OB4_NOCOSET") else coset_blocks()
    e_after = np.sqrt(np.sum(R1 * R1))
    print(f'sweep {sw}: rows {n_rows}, lsb blocks {n_l}, coset blocks {n_c}: error_1 {e_before*1e3:.4f} -> {e_after*1e3:.4f} mHa ({time.time()-t0:.0f}s)', flush=True)
    if n_rows == 0 and n_l == 0 and n_c == 0: break

# checks
from parity_code import in_S, in_S2, parity_bit
from relations import anf, FREE
POP = np.array([bin(l).count('1') for l in range(16)])
msk = np.zeros((77, 16), bool); msk[:, POP >= 2] = True; msk &= ~FREE
for b in range(FB, 15):
    assert b in FREEPAR or (in_S(parity_bit(W, b, 1) ^ parity_bit(W0, b, 1)) and in_S2(parity_bit(W, b, 2) ^ parity_bit(W0, b, 2))), b
for t in COLS:
    assert anf(((W[:, t] & 1).astype(np.uint8))[:, None])[:, :, 0][msk].sum() == 0, t
assert (W[:, :5 * FB] == W0[:, :5 * FB]).all() and (W[N:] == W0[N:]).all()
assert (((W >> 7) ^ (W >> 6)) & 1 == ((W0 >> 7) ^ (W0 >> 6)) & 1).all()
assert _check_rels(W, RELS), 'codes_c2 relation broken'
m2 = Model(ref); m2.set_vectors(decode(W, edges)); e2 = m2.metrics(w, H2)
print(f'END error_1 {e2["error_1"]*1e3:.4f} mHa (start {e["error_1"]*1e3:.4f}); error_2 {e2["error_2"]*1e3:.5f} leff {e2["lambda_eff"]:.6f}; cells {int((W != W0).sum())}', flush=True)
sys.path.insert(0, str(Path(__file__).resolve().parent))
from cachelib import lowanf4, cross_vectors, syndrome
for _k, _a in ALPHAS.items():
    assert sum(syndrome(cross_vectors(lowanf4(W, _k)), _a)) == 0, ('cache syndrome broken', _k)
print("frozen cells changed (syndrome-neutral full-restriction patterns only)", int((W[:76][FROZEN] != W0[:76][FROZEN]).sum()), flush=True)
print('cache planes intact for loaders', sorted(ALPHAS), flush=True)
np.savez(out, words=W, w=w, H2=H2)
