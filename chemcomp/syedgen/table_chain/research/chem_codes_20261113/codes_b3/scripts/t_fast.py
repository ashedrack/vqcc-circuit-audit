import sys, time, numpy as np
sys.path.insert(0, 'scripts')
from fastchem import Ref, Model, decode, N
from flipcost import Coster
import core2
from core2 import FastCoster, D35
edges = np.load(D35)['tree_edges']
s = np.load(sys.argv[1]); W = s['words'].astype(np.int64); w = s['w']; H2 = s['H2']
ref = Ref(); m = Model(ref); m.set_vectors(decode(W, edges))
co = Coster(m, W, edges, w, H2)
rng = np.random.default_rng(0)
n = 4096
rows = rng.integers(N, 1220, n); Wn = W[rows].copy(); cols = rng.integers(15, 75, n)
Wn[np.arange(n), cols] = (Wn[np.arange(n), cols] + rng.choice([8, -8, 16, -16, 2, -2], n)) % 256
V = decode(Wn, edges)
t = time.time(); r0 = co.two_body(rows - N, V); print('exact', time.time() - t, flush=True)
for rk in (600, 1000, 1500, 2926):
    FastCoster.RK = rk
    t = time.time(); fc = FastCoster(m, W, edges, w, H2); t1 = time.time() - t
    t = time.time(); r1 = fc.two_body(rows - N, V); t2 = time.time() - t
    err = np.abs(r1[0] - r0[0]) * 1e6
    print(f'rk {rk}: init {t1:.2f}s price {t2:.3f}s  dE2 err mHa^2 max {err.max():.2e} med {np.median(err):.2e}; |dE2| med {np.median(np.abs(r0[0]))*1e6:.2e}; gap err {np.abs(r1[2]-r0[2]).max():.1e} lam err {np.abs(r1[3]-r0[3]).max():.1e}', flush=True)
