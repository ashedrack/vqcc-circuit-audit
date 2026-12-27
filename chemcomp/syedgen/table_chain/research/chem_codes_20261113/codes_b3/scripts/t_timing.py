import sys, time, numpy as np
sys.path.insert(0, 'scripts')
from fastchem import Ref, Model, decode, N
from flipcost import Coster
D35 = '/Users/asad.ali/Quantum-Kaggle/research/chem_D35_check_20261112/x/package_D35/submission.npz'
edges = np.load(D35)['tree_edges']
s = np.load('work/cd_3456_b.npz'); W = s['words'].astype(np.int64); w = s['w']; H2 = s['H2']
t = time.time(); ref = Ref(); print('Ref', time.time() - t, flush=True)
t = time.time(); m = Model(ref); m.set_vectors(decode(W, edges)); print('set_vectors', time.time() - t, flush=True)
t = time.time(); e = m.metrics(w, H2); print('metrics', time.time() - t, e, flush=True)
t = time.time(); co = Coster(m, W, edges, w, H2); print('Coster', time.time() - t, flush=True)
rng = np.random.default_rng(0)
rows = rng.integers(N, 1220, 4096); Wn = W[rows].copy(); cols = rng.integers(15, 75, 4096); Wn[np.arange(4096), cols] += 8
t = time.time(); r = co.two_body(rows - N, decode(Wn, edges)); print('price 4096', time.time() - t, flush=True)
t = time.time(); ev = np.linalg.eigvalsh(ref.Tp); print('eig Tp', time.time() - t, flush=True)
a = np.abs(ev); print('Tp eig: max', a.max(), 'n>1e-14max', (a > 1e-14 * a.max()).sum(), 'n>1e-10max', (a > 1e-10 * a.max()).sum(), 'n>1e-8', (a > 1e-8 * a.max()).sum(), 'neg', (ev < -1e-12 * a.max()).sum(), ev[:5])
