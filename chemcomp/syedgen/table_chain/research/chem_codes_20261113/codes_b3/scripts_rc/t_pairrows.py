# Probe: are two-row moves cooperative? exact joint pinned dJ vs the sum of the two single exact dJ.
import sys, time, numpy as np
sys.path.insert(0, 'scripts')
from fastchem import Ref, N
from core2 import State, price_rows, D35, G2
edges = np.load(D35)['tree_edges']; s = np.load(sys.argv[1]); nu = 350 / G2
ref = Ref(); st = State(ref, s['words'].astype(np.int64), s['w'], s['H2'], edges, nu)
co, pG = st.coster()
rng = np.random.default_rng(7)
# one candidate per row: +8 on a random column (helper permitting) -- typical small positive moves
rows = np.arange(N, 1220); cols = rng.integers(15, 75, len(rows))
NW = st.W[rows].copy(); NW[np.arange(len(rows)), cols] = (NW[np.arange(len(rows)), cols] + 8) % 256
dJ, _ = price_rows(co, rows, NW, edges, nu, pG)
res = []
for kind in ('same', 'cross'):
    for _ in range(60):
        i = rng.integers(len(rows))
        if kind == 'same':
            r = (rows[i] - N) // 143; j = rng.integers(r * 143, r * 143 + 143)
        else:
            j = rng.integers(len(rows))
        if j == i: continue
        Wn = st.W.copy(); Wn[rows[i]] = NW[i]; Wn[rows[j]] = NW[j]
        J2 = st.trial(Wn)[4]
        res.append((kind, dJ[i] + dJ[j], J2 - st.J))
for kind in ('same', 'cross'):
    a = np.array([(x[1], x[2]) for x in res if x[0] == kind])
    cr = a[:, 1] - a[:, 0]
    print(kind, 'n', len(a), 'median |single sum|', np.median(np.abs(a[:, 0])).round(5), 'median |cross|', np.median(np.abs(cr)).round(6), 'max |cross|', np.abs(cr).max().round(5), 'frac cross<0', (cr < 0).mean().round(2))
