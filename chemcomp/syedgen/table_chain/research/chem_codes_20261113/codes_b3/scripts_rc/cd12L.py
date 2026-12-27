# Copyright 2026 Syed Asad Ali. Licensed under Apache-2.0. (codes_b3 copy of codes_c1's src/cd02.py, team code, adapted)
"""cd12L.py IN.npz OUT.npz ITERS nu [budget_s] : descent on the TWO-BODY rows of batches 1-2 (columns 5-14, rows
76-1219) under the bit-0 (LSB affine-per-block) code of batches 1-2: only EVEN steps (bit 0 of every word kept, so
the code stays), helper kept, batch 0 (columns 0-4) frozen, and no move on the 68-AND plane rows (rows 16h+0..3 with
block h in the plane) of the loaders that read the batch (batch 1: loaders 1, 2; batch 2: loaders 2, 3; planes from
env ALPHAS json). Exact pinned J (core2.State / price_rows), best negative candidates on distinct rows applied in
chunks, each chunk re-evaluated exactly. Columns 15-74 and all one-body rows stay bit-identical (asserted)."""
import sys, os, json, time, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fastchem import Ref, N
from flipcost import helper_ok
from core2 import State, price_rows, D35, G2

src, out = sys.argv[1], sys.argv[2]
ITERS = int(sys.argv[3]); nu = float(sys.argv[4]) / G2
BUDGET = float(sys.argv[5]) if len(sys.argv) > 5 else 1200.0
STEPS = [2, -2, 4, -4, 6, -6, 8, -8, 12, -12, 16, -16, 32, -32]
edges = np.load(D35)['tree_edges']
s = np.load(src); W0 = s['words'].astype(np.int64)
ref = Ref(); t0 = time.time()
st = State(ref, W0, s['w'].astype(float), s['H2'].astype(float), edges, nu)
st.show('start (pinned)', t0)
E1 = lambda: st.m.metrics(st.w, st.H2)['error_1']
print(f'  start error_1 {1e3 * E1():.5f} mHa', flush=True)
AL = {int(r['k']): int(r['alpha']) for r in json.load(open(os.environ['ALPHAS']))}
ROWS = np.arange(N, 1220)
def plane_rows(k):
    a = AL.get(k)
    if a is None:
        return np.zeros(len(ROWS), bool)
    return ((ROWS % 16) <= 3) & (np.array([(a >> (int(r) // 16)) & 1 for r in ROWS]) == 1)
BAD = {1: plane_rows(1) | plane_rows(2), 2: plane_rows(2) | plane_rows(3)}
print('  plane rows blocked: batch 1', int(BAD[1].sum()), 'batch 2', int(BAD[2].sum()), flush=True)


def singles(W):
    R_, NW = [], []
    T = W[N:]; rows = np.arange(N, len(W))
    for t in range(5, 15):
        b = t // 5
        for stp in STEPS:
            new = (T[:, t] + stp) % 256
            ok = helper_ok(T[:, t], new) & ~BAD[b]
            X = T[ok].copy(); X[:, t] = new[ok]
            R_.append(rows[ok]); NW.append(X)
    return np.concatenate(R_), np.concatenate(NW)


def pairs(W):
    R_, NW = [], []
    T = W[N:]; rows = np.arange(N, len(W))
    for b in (1, 2):
        for j1 in range(5):
            for j2 in range(j1 + 1, 5):
                t1, t2 = 5 * b + j1, 5 * b + j2
                for s1 in (2, -2, 4, -4):
                    for s2 in (2, -2, 4, -4):
                        n1 = (T[:, t1] + s1) % 256; n2 = (T[:, t2] + s2) % 256
                        ok = helper_ok(T[:, t1], n1) & helper_ok(T[:, t2], n2) & ~BAD[b]
                        X = T[ok].copy(); X[:, t1] = n1[ok]; X[:, t2] = n2[ok]
                        R_.append(rows[ok]); NW.append(X)
    return np.concatenate(R_), np.concatenate(NW)


def phase(gen, tag):
    ta = time.time()
    co, pG = st.coster()
    rows, NWs = gen(st.W)
    dJ, _ = price_rows(co, rows, NWs, edges, st.nu, pG)
    n_neg = int((dJ < -1e-5).sum())
    keep = np.argsort(dJ)[:min(80000, n_neg)]
    rows, NWs, dJ = rows[keep], NWs[keep], dJ[keep]
    print(f'  {tag}: {len(dJ)} negative candidates, best {dJ[:3] if len(dJ) else []} ({time.time()-ta:.0f}s)', flush=True)
    chunk, applied, tr = 16, 0, time.time()
    while len(rows) and time.time() - tr < BUDGET:
        order = np.argsort(dJ); used = set(); pick = []
        for i in order:
            if dJ[i] > -1e-5 or len(pick) >= chunk:
                break
            if int(rows[i]) in used:
                continue
            used.add(int(rows[i])); pick.append(int(i))
        if not pick:
            break
        Wn = st.W.copy(); Wn[rows[pick]] = NWs[pick]
        m2, w2, H22, e2, J2 = st.trial(Wn)
        if J2 < st.J - 1e-9:
            st.accept(Wn, m2, w2, H22, e2, J2); applied += len(pick); chunk = min(chunk * 2, 256)
            ok = ~np.isin(rows, rows[pick]); rows, NWs = rows[ok], NWs[ok]
            co, pG = st.coster(fast=len(rows) > 20000)
            dJ, _ = price_rows(co, rows, NWs, edges, st.nu, pG)
        else:
            if chunk == 1:
                dJ[pick[0]] = 0.0
            chunk = max(1, chunk // 4)
    return applied


def check(W):
    assert (W[:, 15:] == W0[:, 15:]).all(), 'columns 15-74 changed'
    assert (W[:, :5] == W0[:, :5]).all(), 'batch 0 changed'
    assert (W[:N] == W0[:N]).all(), 'one-body rows changed'
    assert ((W & 1) == (W0 & 1)).all(), 'bit 0 changed'
    assert (((W >> 7) ^ (W >> 6)) & 1 == ((W0 >> 7) ^ (W0 >> 6)) & 1).all(), 'helper changed'
    for b in (1, 2):
        assert (W[N:][BAD[b], 5 * b:5 * b + 5] == W0[N:][BAD[b], 5 * b:5 * b + 5]).all(), ('plane rows changed', b)


for it in range(ITERS):
    J0 = st.J
    n1 = phase(singles, 'singles')
    st.show(f'iter {it} singles: applied {n1}, dJ {st.J - J0:+.5f}', t0)
    J1 = st.J
    n2 = phase(pairs, 'pairs')
    st.show(f'iter {it} pairs: applied {n2}, dJ {st.J - J1:+.5f}', t0)
    print(f'  error_1 {1e3 * E1():.5f} mHa; batch 1-2 two-body cells changed {int((st.W[N:, 5:15] != W0[N:, 5:15]).sum())}', flush=True)
    check(st.W)
    np.savez(out, words=st.W, w=st.w, H2=st.H2)
    if n1 + n2 == 0:
        break
print(f'END cells changed {int((st.W != W0).sum())}', flush=True)
st.show('END', t0)
