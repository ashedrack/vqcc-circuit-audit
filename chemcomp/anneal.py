"""Annealing synthesizer: minimize span-distance of batch targets to a
product basis of size m. Each product = AND of two affine forms of the 11
selection variables; a form is a 12-bit mask (11 literals + constant).

State: (m, 2, 12) boolean array of form coefficients.
Move: flip one coefficient bit of one form of one product.
Objective: total span-distance over 35 targets (0 = exact span).
"""
import sys, os, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gf2fast import pack_rows, rref, rank

def affine_vector(mask, C=1219, nvars=11):
    """mask: 12 bits. Returns (C,) uint8 vector of the affine form's values
    on care cells (addresses 0..C-1)."""
    addr = np.arange(C, dtype=np.int64)
    v = np.zeros(C, dtype=np.uint8)
    for i in range(nvars):
        if (mask >> i) & 1:
            v ^= ((addr >> i) & 1).astype(np.uint8)
    if (mask >> nvars) & 1:
        v ^= 1
    return v

# precompute all 2048 affine forms without constant? full space: 2^12 = 4096 forms
_C = 1219
FORMS = np.array([affine_vector(m, _C) for m in range(4096)], dtype=np.uint8)  # (4096, C)
FORMS_PACKED = pack_rows(FORMS)  # (4096, nw)

def product_vector(f, g):
    return (FORMS[f] & FORMS[g])

def eval_state(prods, targets_packed, nw, C):
    """prods: (m, 2) int form indices. Returns (total_dist, basis_packed)."""
    vecs = np.array([FORMS[f] & FORMS[g] for f, g in prods], dtype=np.uint8)
    basis = pack_rows(vecs)
    # span distance via RREF elimination
    a, pivots = rref(basis)
    total = 0
    for t in targets_packed:
        v = t.copy()
        for j, col in enumerate(pivots):
            w, b = col // 64, col % 64
            if (v[w] >> np.uint64(b)) & 1:
                v ^= a[j]
        total += int(np.unpackbits(v.view(np.uint8)).sum())
    return total

def anneal(targets_bits, m, iters=20000, seed=0, T0=30.0, T1=2.0, log_every=2000, time_budget=None):
    """targets_bits: (35, C) uint8 residual targets (affine-reduced).
    Returns best (distance, prods)."""
    rng = np.random.RandomState(seed)
    C = targets_bits.shape[1]
    nw = (C + 63) // 64
    targets_packed = pack_rows(targets_bits)
    prods = rng.randint(0, 4096, size=(m, 2))
    for p in prods:
        if p[0] == p[1]: p[1] = (p[1] + 1) % 4096
    cur = eval_state(prods, targets_packed, nw, C)
    best = (cur, prods.copy())
    t_start = time.time()
    for it in range(iters):
        T = T0 * (T1 / T0) ** (it / iters)
        pi = rng.randint(m)
        fi = rng.randint(2)
        old = prods[pi, fi]
        new = rng.randint(0, 4096)
        if new == prods[pi, 1 - fi]:
            continue
        prods[pi, fi] = new
        d = eval_state(prods, targets_packed, nw, C)
        if d <= cur or rng.rand() < np.exp(-(d - cur) / max(T, 1e-9)):
            cur = d
            if d < best[0]:
                best = (d, prods.copy())
                if d == 0:
                    print(f"  EXACT SPAN at iter {it}")
                    return best
        else:
            prods[pi, fi] = old
        if log_every and (it + 1) % log_every == 0:
            el = time.time() - t_start
            print(f"  iter {it+1}: cur {cur} best {best[0]} T {T:.1f} ({el/(it+1)*1000:.1f} ms/it)")
        if time_budget and time.time() - t_start > time_budget:
            break
    return best

def load_batch_targets(k=0, J=5):
    """Delta targets for batch k with affine parts removed (residuals)."""
    from compiler import load_angle_table, batch_delta
    table = load_angle_table()
    delta = batch_delta(table, k, J)
    nvars, C = 11, 1219
    outs = []
    for j in range(J):
        for bit in range(7):
            t = ((delta[:, j] >> bit) & 1).astype(np.uint8)
            outs.append(t)
    T = np.array(outs, dtype=np.uint8)  # (35, 1219)
    # remove affine part: project out the 12-dim affine span
    A = FORMS[[1 << i for i in range(11)] + [1 << 11]].astype(np.uint8)  # vars + const
    # hmm — careful: 1<<i selects form with ONLY var i; plus constant form
    # solve least-squares-ish over GF2: for each target, reduce by affine RREF pivots
    ap = pack_rows(A)
    a, pivots = rref(ap)
    nw = (C + 63) // 64
    res = []
    for t in T:
        v = pack_rows(t[None, :])[0].copy()
        for jj, col in enumerate(pivots):
            w, b = col // 64, col % 64
            if (v[w] >> np.uint64(b)) & 1:
                v ^= a[jj]
        res.append(v)
    return np.array(res), T, nw


if __name__ == "__main__":
    res_packed, T, nw = load_batch_targets(0, 5)
    print("batch 0 residuals loaded; mean weight:",
          np.mean([int(np.unpackbits(r.view(np.uint8)).sum()) for r in res_packed]).round(1))
    # quick annealing feasibility probe: m=50, short run
    from gf2fast import unpack_rows
    res_bits = unpack_rows(res_packed, 1219)
    print("annealing probe: m=50, 500 iters …")
    d, prods = anneal(res_bits, 50, iters=500, seed=0, log_every=250)
    print("final best distance:", d)
