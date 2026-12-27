# Probe: how much E2 do we gain if batches FREE (e.g. "3") lose their bit-1/bit-2 parity codes (bit 0 + helper kept)?
# Greedy exact acceptance of single +-2/4/6 moves on those batches' columns, a few rounds.  probe_free_batch.py IN OUT FREE nu
import sys, time, numpy as np
sys.path.insert(0, 'scripts')
from fastchem import Ref, N
from flipcost import helper_ok
from core2 import State, price_rows, D35, G2
src, out = sys.argv[1], sys.argv[2]; FREE = [int(x) for x in sys.argv[3].split(',')]; nu = float(sys.argv[4]) / G2
edges = np.load(D35)['tree_edges']; s = np.load(src)
ref = Ref(); t0 = time.time()
st = State(ref, s['words'].astype(np.int64), s['w'], s['H2'], edges, nu); st.show('start', t0)
for rd in range(int(sys.argv[5]) if len(sys.argv) > 5 else 4):
    co, pG = st.coster(); T = st.W[N:]; rows = np.arange(N, 1220); R_, NW = [], []
    for b in FREE:
        for t in range(5 * b, 5 * b + 5):
            for d in (2, -2, 4, -4, 6, -6):
                new = (T[:, t] + d) % 256; ok = helper_ok(T[:, t], new)
                X = T[ok].copy(); X[:, t] = new[ok]; R_.append(rows[ok]); NW.append(X)
    R_ = np.concatenate(R_); NW = np.concatenate(NW)
    dJ, _ = price_rows(co, R_, NW, edges, nu, pG)
    keep = np.argsort(dJ)[:int((dJ < -1e-5).sum())]; R_, NW, dJ = R_[keep], NW[keep], dJ[keep]
    print(f'round {rd}: {len(dJ)} negative', flush=True)
    chunk, applied = 16, 0
    while len(R_):
        order = np.argsort(dJ); used = set(); pick = []
        for i in order:
            if dJ[i] > -1e-5 or len(pick) >= chunk: break
            if int(R_[i]) in used: continue
            used.add(int(R_[i])); pick.append(int(i))
        if not pick: break
        Wn = st.W.copy(); Wn[R_[pick]] = NW[pick]
        tr = st.trial(Wn)
        if tr[4] < st.J - 1e-9:
            st.accept(Wn, *tr); applied += len(pick); chunk = min(chunk * 2, 256)
            ok = ~np.isin(R_, R_[pick]); R_, NW = R_[ok], NW[ok]
            co, pG = st.coster(); dJ, _ = price_rows(co, R_, NW, edges, nu, pG)
        else:
            if chunk == 1: dJ[pick[0]] = 0.0
            chunk = max(1, chunk // 4)
    st.show(f'round {rd}: applied {applied}', t0)
    if applied == 0: break
np.savez(out, words=st.W, w=st.w, H2=st.H2)
