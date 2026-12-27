"""Fast bit-parallel GF(2) linear algebra: RREF-based span distance.

Vectors are rows of a (nrows, nw) uint64 array, little-endian bit order:
bit i of the vector = word i//64, bit i%64. Care-space dimension C <= nw*64.
"""
import numpy as np

def pack_rows(bitrows):
    """bitrows: (r, C) bool/uint8 -> (r, nw) uint64 little-endian."""
    r, C = bitrows.shape
    nw = (C + 63) // 64
    out = np.zeros((r, nw), dtype=np.uint64)
    idx = np.nonzero(bitrows)
    if len(idx[0]):
        cols = idx[1].astype(np.int64)
        np.bitwise_or.at(out, (idx[0], cols // 64), np.uint64(1) << (cols % 64).astype(np.uint64))
    return out

def unpack_rows(words, C):
    """(r, nw) uint64 -> (r, C) uint8"""
    r, nw = words.shape
    bits = np.zeros((r, C), dtype=np.uint8)
    for w in range(nw):
        for b in range(64):
            c = w * 64 + b
            if c >= C: break
            bits[:, c] = (words[:, w] >> b) & 1
    return bits

def rref(basis):
    """Reduce (r, nw) uint64 rows to RREF in-place-ish; returns (rref_rows, pivots).
    Rows are processed as bitsets; elimination across rows vectorized per pivot column."""
    a = basis.copy()
    r, nw = a.shape
    pivots = []
    prow = 0
    C = nw * 64
    for col in range(C):
        if prow >= r: break
        w, b = col // 64, col % 64
        mask = np.uint64(1) << np.uint64(b)
        colbits = (a[prow:, w] & mask) != 0
        if not colbits.any(): continue
        first = int(np.argmax(colbits)) + prow
        a[[prow, first]] = a[[first, prow]]
        # eliminate this bit from all other rows
        sel = (a[:, w] & mask) != 0
        sel[prow] = False
        a[sel] ^= a[prow]
        pivots.append(col)
        prow += 1
    return a, pivots

def rank(basis):
    a, p = rref(basis)
    return len(p)

def span_distance(basis, targets):
    """Sum over targets of min popcount of (target + best combination of basis),
    measured after eliminating basis pivots. basis: (r, nw), targets: (t, nw).
    Returns (total_distance, per_target)."""
    a, pivots = rref(basis)
    r, nw = a.shape
    dists = []
    for t in targets:
        v = t.copy()
        for j, col in enumerate(pivots):
            w, b = col // 64, col % 64
            if (v[w] >> np.uint64(b)) & 1:
                v ^= a[j]
        # residual weight
        d = int(np.unpackbits(v.view(np.uint8)).sum())
        dists.append(d)
    return sum(dists), dists

if __name__ == "__main__":
    rng = np.random.RandomState(0)
    C = 1219
    base = pack_rows((rng.rand(100, C) < 0.5).astype(np.uint8))
    print("rank of 100 random rows:", rank(base), "(expect ~100)")
    t_in = base[3] ^ base[17] ^ base[55]
    t_out = pack_rows((rng.rand(2, C) < 0.5).astype(np.uint8))
    d_in, _ = span_distance(base, t_in[None, :])
    d_out, do = span_distance(base, t_out)
    print("distance of in-span vector:", d_in, "(expect 0)")
    print("distance of random vectors:", d_out, "(expect ~600 each)")
    import time
    big = pack_rows((rng.rand(245, C) < 0.5).astype(np.uint8))
    tt = pack_rows((rng.rand(35, C) < 0.5).astype(np.uint8))
    t0 = time.time()
    for _ in range(5):
        span_distance(big, tt)
    print(f"span_distance(245 rows, 35 targets): {(time.time()-t0)/5*1000:.0f} ms per eval")
