# Copyright 2026 Syed Asad Ali. Apache-2.0.
# Credits: Syed Asad Ali with a team of AI agents (GPT-6 Astra Pro, Gemini 4 Argon, Fable 5.2, Mythos 5.2, Opus 5.5).
"""Make loaders K0..14 obstruction-free for the 68-AND high cache by editing ONE-BODY rows only.

One-body rows 0..75 enter error_1 only (not E2, h1', Lambda or the gap), so lambda_eff is unchanged.
For loader k (delta of batches k-1, k) a cache plane alpha_k is chosen per loader (any alpha with alpha_76 = 1,
constant + address bits + helpers in ker; every such alpha has a 68-AND cache, cacheplan.py) that contains block 4
(rows 64..67, eigenvalue ~0.01: cheapest one-body rows) and whose odd syndromes are cheapest to repair; the
syndromes are then cleared by code-safe edits of batch k on the one-body alpha rows 16e+l (e in alpha, e <= 4,
l <= 3), chosen by an exact min-cost search over: value changes of bits 3-7 (helper kept), two-word XOR of bits
1/2 in one row (both parities kept), per-word block patterns (bit 0 / bit 1 affine, bit 2 quadratic) on blocks
e <= 3 (block 4: patterns avoiding the two-body rows 76-79). Costs are exact d(error_1^2) per move (ob3 formula).
Sequential in k: batch k's edits change loader k+1's vectors before alpha_{k+1} is chosen.
usage: repair.py IN.npz OUT.npz [K0=4] [ncand=24]
"""
import sys, json, time, itertools
import numpy as np
from pathlib import Path
from scipy.optimize import linear_sum_assignment
sys.path.insert(0, str(Path(__file__).resolve().parent))
from fastchem import Ref, Model, decode, N
from core2 import D35
from flipcost import helper_ok
from parity_code import AFF, QUAD
from cachelib import (lowanf4, batch_lowanf4, cross_vectors, base_constraints, alpha_space, syndrome, par, NH)

src, out = sys.argv[1], sys.argv[2]
K0 = int(sys.argv[3]) if len(sys.argv) > 3 else 4
NCAND = int(sys.argv[4]) if len(sys.argv) > 4 else 24
edges = np.load(D35)['tree_edges']
s = np.load(src); W = s['words'].astype(np.int64).copy(); w = s['w'].astype(float); H2 = s['H2'].astype(float)
W0 = W.copy()
ref = Ref(); t0 = time.time()
m = Model(ref); m.set_vectors(decode(W, edges)); e0 = m.metrics(w, H2)
Woff = H2 - w.sum(1); coef = np.einsum('rbc,rc->rb', w, Woff).reshape(-1)
h1p = ref.h1_base - (m.U.T * coef) @ m.U
lam, phi = np.linalg.eigh(h1p)
V1 = decode(W[:N], edges)
ov = np.abs(V1 @ phi); qi, ii = linear_sum_assignment(-ov)
perm = np.empty(N, dtype=int); perm[qi] = ii
ml = lam[perm]
R1 = (V1.T * ml) @ V1 - h1p
print(f'start error_1 {np.sqrt(np.sum(R1*R1))*1e3:.4f} mHa (metrics {e0["error_1"]*1e3:.4f})', flush=True)

LAMS = {0: (1, 2, 3), 1: (1, 3), 2: (2, 3), 3: (3,)}
import os as _os
RELB = {int(x) for x in _os.environ.get('RELBATCHES', '').split(',') if x}   # codes_b3: relative bit-2 codes

from relg import load_rels as _load_rels, rel_ok as _rel_ok, check_all as _check_rels, batch_masks as _bm, g_delta_ok as _gok
RELS = _load_rels(_os.environ.get('RELS', ''))   # codes_c2: extra bit-1 relations kept by every move
RBM = _bm(RELS)
from relguard import ok_rows as _rg_ok, RELP as _RELP, bit2_affine_only as _rg_b2
RELB |= {b for b in range(3, 15) if _RELP and _rg_b2(b)}


def tog_bits(j, b, lams):
    x = 0
    for L in lams:
        x |= 1 << ((L - 1) * 35 + 7 * j + b)
    return x


def lam_of_restriction(tau):
    """tau: 4-bit restriction (rows l=0..3) of a flip set -> toggled lambdas."""
    t = [(tau >> i) & 1 for i in range(4)]
    out_ = []
    if t[0] ^ t[1]: out_.append(1)
    if t[0] ^ t[2]: out_.append(2)
    if t[0] ^ t[1] ^ t[2] ^ t[3]: out_.append(3)
    return tuple(out_)


def rowcost(a, newrows):
    v = V1[a]; Vn = decode(np.atleast_2d(newrows), edges)
    qn = np.einsum('ip,pq,iq->i', Vn, R1, Vn); qo = v @ R1 @ v
    return (2 * ml[a] * (qn - qo) + ml[a] ** 2 * (2 - 2 * (Vn @ v) ** 2)) * 1e6


def apply_row(a, newrow):
    global R1
    vn = decode(newrow[None, :], edges)[0]; v = V1[a]
    R1 = R1 + ml[a] * (np.outer(vn, vn) - np.outer(v, v))
    V1[a] = vn; W[a] = newrow


def gen_moves(k, blocks):
    """moves for batch k on one-body alpha blocks. Each: (cost, toggles, list of (row, col, xor_mask))."""
    mv = []
    cols = [5 * k + j for j in range(5)]
    for e_ in blocks:
        for l in range(4):
            a = 16 * e_ + l
            row = W[a]
            # A: value changes of bits 3..7 keeping bits 0..2 and the helper
            cand, meta = [], []
            lowb = 0 if k <= 2 else 3                    # batches 0-2 carry no codes: every payload bit is free
            for j, t in enumerate(cols):
                v = int(row[t])
                for hi in range(1, 1 << (7 - lowb)):
                    x = hi << lowb
                    nv = v ^ x
                    if not helper_ok(v, nv):
                        nv ^= 128; x ^= 128
                    if not helper_ok(v, nv):
                        continue
                    if _RELP:
                        n5 = row[5 * k:5 * k + 5].copy(); n5[j] = nv
                        if not _rg_ok(row[5 * k:5 * k + 5], n5, k): continue
                    r_ = row.copy(); r_[t] = nv; cand.append(r_)
                    tg = 0
                    for b in range(lowb, 7):
                        if x >> b & 1:
                            tg |= tog_bits(j, b, LAMS[l])
                    meta.append((tg, [(a, t, x)]))
            # B: two-word XOR of bits 1 / 2 / both (and, with RELPAR, of one bit 3..6) in one row (parities kept)
            xs = (2, 4, 6) + ((8, 16, 32, 64) if _RELP else ())
            for j1 in range(5):
                for j2 in range(j1 + 1, 5):
                    for x in xs:
                        x1 = x ^ (128 if (x == 64 and not helper_ok(row[cols[j1]], row[cols[j1]] ^ x)) else 0)
                        x2 = x ^ (128 if (x == 64 and not helper_ok(row[cols[j2]], row[cols[j2]] ^ x)) else 0)
                        if x == 64 and not (helper_ok(row[cols[j1]], row[cols[j1]] ^ x1) and helper_ok(row[cols[j2]], row[cols[j2]] ^ x2)):
                            continue
                        r_ = row.copy(); r_[cols[j1]] ^= x1; r_[cols[j2]] ^= x2
                        if RELS and not _gok(RBM, k, [(j1, row[cols[j1]], r_[cols[j1]]), (j2, row[cols[j2]], r_[cols[j2]])]):
                            continue
                        cand.append(r_)
                        tg = 0
                        for b in range(1, 7):
                            if x >> b & 1:
                                tg |= tog_bits(j1, b, LAMS[l]) | tog_bits(j2, b, LAMS[l])
                        meta.append((tg, [(a, cols[j1], x1), (a, cols[j2], x2)]))
            c = rowcost(a, np.array(cand))
            for ci, (tg, ch) in enumerate(meta):
                mv.append((float(c[ci]), tg, ch))
        # C: per-word block patterns (bit 0 / 1 affine, bit 2 quadratic) on the whole block
        rs = np.arange(16 * e_, 16 * e_ + 16)
        okrow = rs < N                                   # block 4: rows 76..79 are two-body
        for j, t in enumerate(cols):
            fc = np.zeros((3, 16))
            for b in range(3):
                for li, a in enumerate(rs):
                    if not okrow[li]:
                        fc[b, li] = np.inf; continue
                    r_ = W[a].copy(); r_[t] ^= (1 << b)
                    fc[b, li] = rowcost(a, r_)[0]
            for b, tabs in ((0, AFF), (1, AFF), (2, QUAD[:32] if k in RELB else QUAD)):
                costs = np.where(tabs.astype(bool), fc[b][None, :], 0.0).sum(1)
                best = {}
                for pi in range(1, len(tabs)):
                    if not np.isfinite(costs[pi]):
                        continue
                    tau = int(sum(int(tabs[pi, i]) << i for i in range(4)))
                    lams = lam_of_restriction(tau)
                    if not lams:
                        continue
                    if lams not in best or costs[pi] < best[lams][0]:
                        best[lams] = (costs[pi], pi)
                for lams, (cst, pi) in best.items():
                    ch = [(int(rs[i]), t, 1 << b) for i in range(16) if tabs[pi, i]]
                    mv.append((float(cst), tog_bits(j, b, lams), ch))
    return mv


def word_of(tg):
    js = set()
    x = tg
    while x:
        lb = x & -x; i = lb.bit_length() - 1; x ^= lb
        js.add((i % 35) // 7)
    return js


def solve(target, moves, maxk=3):
    """min-cost multiset of moves with XOR of toggles = target. Per-word split + optional pair moves."""
    single = {j: [] for j in range(5)}
    multi = []
    for mvv in moves:
        if mvv[1] == 0:
            continue
        js = word_of(mvv[1])
        if len(js) == 1:
            single[js.pop()].append(mvv)
        else:
            multi.append(mvv)
    mask_j = [sum(1 << ((L * 35) + 7 * j + b) for L in range(3) for b in range(7)) for j in range(5)]
    dicts = []
    for j in range(5):
        d1 = {}
        for mvv in single[j]:
            if mvv[1] not in d1 or mvv[0] < d1[mvv[1]][0]:
                d1[mvv[1]] = (mvv[0], [mvv])
        dicts.append(d1)

    def solve_word(j, t):
        if t == 0:
            return 0.0, []
        d1 = dicts[j]
        best = d1.get(t, (np.inf, None))
        items = list(d1.items())
        for tg, (c, ms) in items:
            r = t ^ tg
            if r in d1 and c + d1[r][0] < best[0]:
                best = (c + d1[r][0], ms + d1[r][1])
        if maxk >= 3 and best[0] == np.inf or best[0] > 0:
            # triples: only if cheaper possible
            lim = best[0]
            srt = sorted(items, key=lambda z: z[1][0])
            for i1, (tg1, (c1, m1)) in enumerate(srt):
                if c1 * 3 >= lim:
                    break
                for tg2, (c2, m2) in srt[i1:]:
                    if c1 + c2 * 2 >= lim:
                        break
                    r = t ^ tg1 ^ tg2
                    if r in d1 and c1 + c2 + d1[r][0] < lim:
                        lim = c1 + c2 + d1[r][0]; best = (lim, m1 + m2 + d1[r][1])
        return best

    useful = [mvv for mvv in multi if all((mvv[1] & mask_j[j]) & target for j in word_of(mvv[1]))]
    useful.sort(key=lambda z: z[0])
    useful = useful[:60]
    best = (np.inf, None)
    subsets = [()] + [(u,) for u in useful] + list(itertools.combinations(useful[:30], 2))
    for S in subsets:
        r = target
        c = 0.0
        for u in S:
            r ^= u[1]; c += u[0]
        if c >= best[0]:
            continue
        tot, chosen = c, list(S)
        for j in range(5):
            cj, mj = solve_word(j, r & mask_j[j])
            tot += cj
            if tot >= best[0] or mj is None:
                tot = np.inf; break
            chosen += mj
        if tot < best[0]:
            best = (tot, chosen)
    return best


def loader_vectors(k):
    if k == 0:                                   # codes_c2: loader 0 loads batch 0 itself
        return cross_vectors(batch_lowanf4(W, 0))
    return cross_vectors(lowanf4(W, k))


def alpha_candidates(k, base, weights, rng, iters=1500, keep=NCAND):
    """ISD over alpha = alpha0 + span(kernel) with alpha_4 = 1 forced; returns best distinct alphas by weight."""
    vec = loader_vectors(k)
    a0, ker = alpha_space(base + [])
    # force alpha bit 4 = 1: split kernel
    if not (a0 >> 4 & 1):
        g = next((x for x in ker if x >> 4 & 1), None)
        a0 ^= g
    ker4 = [x for x in ker if not (x >> 4 & 1)]
    g4 = [x for x in ker if x >> 4 & 1]
    ker4 += [g4[0] ^ x for x in g4[1:]]
    n = len(vec)
    G = np.array([[par(v & g) for v in vec] for g in ker4], dtype=np.uint8)
    s0 = np.array([par(v & a0) for v in vec], dtype=np.uint8)
    wts = np.asarray(weights, float)
    mm = len(ker4)
    found = {}
    for it in range(iters):
        order = rng.permutation(n)
        Ar = G.copy(); Cr = np.eye(mm, dtype=np.uint8); used = np.zeros(mm, bool); piv = []
        for col in order:
            cand = np.flatnonzero((Ar[:, col] == 1) & ~used)
            if len(cand) == 0:
                continue
            r = cand[0]; used[r] = True
            oth = np.flatnonzero(Ar[:, col] == 1); oth = oth[oth != r]
            Ar[oth] ^= Ar[r]; Cr[oth] ^= Cr[r]; piv.append((col, r))
            if used.all():
                break
        x = np.zeros(mm, dtype=np.uint8); cur = s0.copy()
        for col, r in piv:
            if cur[col]:
                cur ^= Ar[r]; x ^= Cr[r]
        val = float(wts @ cur); imp = True
        while imp:
            imp = False
            for r in range(mm):
                nv = float(wts @ (cur ^ Ar[r]))
                if nv < val - 1e-12:
                    cur ^= Ar[r]; x ^= Cr[r]; val = nv; imp = True
        a = a0
        for t in np.flatnonzero(x):
            a ^= ker4[t]
        found[a] = val
    best = sorted(found.items(), key=lambda z: z[1])[:keep]
    return best, vec


def coord_weights(k):
    """cheapest single move toggling exactly one coordinate, on block-4 rows (always in alpha)."""
    mv = gen_moves(k, [4])
    wt = np.full(105, 1e4)
    for c, tg, ch in mv:
        if tg and tg & (tg - 1) == 0:
            i = tg.bit_length() - 1
            wt[i] = min(wt[i], c)
    # coordinates needing pairs: estimate as min over two-toggle combos containing them
    for c, tg, ch in mv:
        if tg and bin(tg).count('1') == 2:
            for i in (tg.bit_length() - 1, (tg & -tg).bit_length() - 1):
                wt[i] = min(wt[i], c)
    return np.maximum(wt, 1e-3)


def cells_of(chosen):
    cells = {}
    for c, tg, ch in chosen:
        for (r_, t, x) in ch:
            cells[(r_, t)] = cells.get((r_, t), 0) ^ x
    byrow = {}
    for (r_, t), x in cells.items():
        if x:
            byrow.setdefault(r_, []).append((t, x))
    return cells, byrow


def exact_cost(chosen):
    """exact d(error_1^2) (mHa^2) of applying the whole move set at once (fixed assignment)."""
    _, byrow = cells_of(chosen)
    D = np.zeros_like(R1)
    for r_, lst in byrow.items():
        nr = W[r_].copy()
        for t, x in lst:
            nr[t] ^= x
        vn = decode(nr[None, :], edges)[0]; v = V1[r_]
        D += ml[r_] * (np.outer(vn, vn) - np.outer(v, v))
    return (2 * np.sum(R1 * D) + np.sum(D * D)) * 1e6


base = base_constraints(W)
rng = np.random.default_rng(int(__import__("os").environ.get("REPAIR_SEED", "7")))
report = []
KS = [int(x) for x in _os.environ.get('REPAIR_KS', '').split(',') if x] or list(range(K0, 15))   # codes_c2
PREV = {}
if _os.environ.get('PREV_ALPHAS'):                # codes_c2: keep a loader's previous alpha when still obstruction-free
    PREV = {int(r['k']): int(r['alpha']) for r in json.load(open(_os.environ['PREV_ALPHAS']))}
for k in KS:
    tk = time.time()
    if k in PREV and sum(syndrome(loader_vectors(k), PREV[k])) == 0:
        a = PREV[k]
        rec = dict(k=k, alpha=str(a), alpha_weight=bin(a).count('1'), onebody_blocks=[e_ for e_ in range(5) if a >> e_ & 1],
                   obstructions=0, predicted_cost_mHa2=0.0, exact_d_e1sq_mHa2=0.0, moves=0, cells=0,
                   error_1_mHa=round(float(np.sqrt(np.sum(R1 * R1))) * 1e3, 4), seconds=round(time.time() - tk, 1), kept_previous=True)
        report.append(rec); print(json.dumps(rec), flush=True)
        continue
    wt = coord_weights(k)
    cands, vec = alpha_candidates(k, base, wt, rng)
    best = None
    for a, val in cands:
        obs = 0
        for i, v in enumerate(vec):
            if par(v & a):
                obs |= 1 << i
        blocks = [e_ for e_ in range(5) if a >> e_ & 1]
        mv = gen_moves(k, blocks)
        cst, chosen = solve(obs, mv)
        if chosen is None:
            continue
        ex = exact_cost(chosen)
        if best is None or ex < best[0]:
            best = (ex, a, chosen, bin(obs).count('1'), blocks, val, cst)
    ex, a, chosen, nobs, blocks, val, cst = best
    e_before = float(np.sum(R1 * R1)) * 1e6
    # apply (XOR masks per cell), exact
    cells = {}
    for c, tg, ch in chosen:
        for (r_, t, x) in ch:
            cells[(r_, t)] = cells.get((r_, t), 0) ^ x
    byrow = {}
    for (r_, t), x in cells.items():
        if x:
            byrow.setdefault(r_, []).append((t, x))
    for r_, lst in byrow.items():
        nr = W[r_].copy()
        for t, x in lst:
            assert helper_ok(nr[t], nr[t] ^ x)
            nr[t] ^= x
        apply_row(r_, nr)
    e_after = float(np.sum(R1 * R1)) * 1e6
    vec2 = loader_vectors(k)
    left = sum(syndrome(vec2, a))
    assert left == 0, ('loader', k, 'still has', left)
    assert all(par(v & a) == 0 for v in base) and a >> 76 & 1
    rec = dict(k=k, alpha=str(a), alpha_weight=bin(a).count('1'), onebody_blocks=blocks, obstructions=nobs,
               predicted_cost_mHa2=round(cst, 4), exact_d_e1sq_mHa2=round(e_after - e_before, 4),
               moves=len(chosen), cells=sum(1 for v in cells.values() if v),
               error_1_mHa=round(np.sqrt(e_after / 1e6) * 1e3, 4), seconds=round(time.time() - tk, 1))
    report.append(rec)
    print(json.dumps(rec), flush=True)

# checks: codes, helper, untouched rows/columns
from parity_code import in_S, in_S2, parity_bit
from relations import anf, FREE
POP = np.array([bin(l).count('1') for l in range(16)])
msk = np.zeros((77, 16), bool); msk[:, POP >= 2] = True; msk &= ~FREE
for b in range(3, 15):
    assert in_S(parity_bit(W, b, 1) ^ parity_bit(W0, b, 1)) and in_S2(parity_bit(W, b, 2) ^ parity_bit(W0, b, 2)), b
for t in range(15, 75):
    assert anf(((W[:, t] & 1).astype(np.uint8))[:, None])[:, :, 0][msk].sum() == 0, t
assert (W[N:] == W0[N:]).all() and (W[:, :5 * K0] == W0[:, :5 * K0]).all()
assert (((W >> 7) ^ (W >> 6)) & 1 == ((W0 >> 7) ^ (W0 >> 6)) & 1).all()
assert _check_rels(W, RELS), 'codes_c2 relation broken'
m2 = Model(ref); m2.set_vectors(decode(W, edges)); e2 = m2.metrics(w, H2)
for r in report:
    vv = loader_vectors(r['k'])
    assert sum(syndrome(vv, int(r['alpha']))) == 0
print(f'END error_1 {e2["error_1"]*1e3:.4f} mHa (start {e0["error_1"]*1e3:.4f}); error_2 {e2["error_2"]*1e3:.5f} '
      f'(start {e0["error_2"]*1e3:.5f}) leff {e2["lambda_eff"]:.6f} (start {e0["lambda_eff"]:.6f}); cells '
      f'{int((W != W0).sum())}; {time.time()-t0:.0f}s', flush=True)
np.savez(out, words=W, w=w, H2=H2)
Path(out).with_suffix('.alphas.json').write_text(json.dumps(report, indent=1) + '\n')
