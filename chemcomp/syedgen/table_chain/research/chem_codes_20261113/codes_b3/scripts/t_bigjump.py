# Probe: single-word jumps of +-24 .. +-128 (multiples of 8: bits 0-2 kept, so all codes kept) on two-body rows.
import sys, time, numpy as np
sys.path.insert(0, 'scripts')
from fastchem import Ref, N
from flipcost import helper_ok
from core2 import State, price_rows, D35, G2
edges = np.load(D35)['tree_edges']; s = np.load(sys.argv[1])
ref = Ref(); st = State(ref, s['words'].astype(np.int64), s['w'], s['H2'], edges, 350 / G2)
co, pG = st.coster(); T = st.W[N:]; rows = np.arange(N, 1220)
t0 = time.time(); allJ = []
for t in range(15, 75):
    R_, NW, D_ = [], [], []
    for d in list(range(24, 129, 8)) + list(range(-24, -128, -8)):
        new = (T[:, t] + d) % 256; ok = helper_ok(T[:, t], new)
        X = T[ok].copy(); X[:, t] = new[ok]; R_.append(rows[ok]); NW.append(X); D_.append(np.full(int(ok.sum()), d))
    R_ = np.concatenate(R_); NW = np.concatenate(NW); D_ = np.concatenate(D_)
    dJ, _ = price_rows(co, R_, NW, edges, 350 / G2, pG)
    allJ.append(dJ)
    if t % 15 == 14: print(t, 'neg so far', sum(int((a < -1e-5).sum()) for a in allJ), round(time.time() - t0), flush=True)
a = np.concatenate(allJ)
print('total', len(a), 'negative', int((a < -1e-5).sum()), 'best', np.sort(a)[:5])
