import sys, time, numpy as np, cProfile, pstats
sys.path.insert(0, 'scripts')
from fastchem import Ref, Model, decode, N
from core2 import State, price_rows, D35, G2, FastCoster
from flipcost import Coster
edges = np.load(D35)['tree_edges']
s = np.load('work/G3_fixgate.npz'); W = s['words'].astype(np.int64)
ref = Ref(); st = State(ref, W, s['w'], s['H2'], edges, 300 / G2)
co, pG = st.coster()
rng = np.random.default_rng(0); n = 40960
rows = rng.integers(N, 1220, n); NW = W[rows].copy(); cols = rng.integers(15, 75, n); NW[np.arange(n), cols] = (NW[np.arange(n), cols] + 8) % 256
t = time.time(); price_rows(co, rows, NW, edges, 300 / G2, pG); print('fast price', time.time() - t)
co2 = Coster(st.m, st.W, edges, st.w, st.H2)
t = time.time(); price_rows(co2, rows, NW, edges, 300 / G2, pG); print('exact price', time.time() - t)
cProfile.run('price_rows(co, rows, NW, edges, 300 / G2, pG)', '/tmp/claude-501/prof.out' if False else 'work/prof.out')
p = pstats.Stats('work/prof.out'); p.sort_stats('tottime').print_stats(12)
