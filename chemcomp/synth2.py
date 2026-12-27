"""Arithmetic-circuit synthesizer v2 — exact-span product-basis search.

Problem per batch: 35 residual target vectors in GF(2)^C (C=1219 care cells),
free affine basis A (dim 12). Find minimum product set P where each product is
the pointwise AND of two affine forms of the 11 input variables, and every
residual lies in span(A + P).

Search method: multi-start local search over affine-form coefficients.
State: m products, each = AND(f, g) where f,g are affine forms (12-bit coeffs:
11 vars + constant). Feasibility + quality measured by residual rank after
spanning. Objective: minimize m s.t. residual rank 0.

GF(2) linear algebra over the care space, vectorized with numpy bitsets.
"""
import numpy as np

# ---------- bitset helpers over care space ----------
def pack_bits(boolarr):
    n = len(boolarr)
    nw = (n + 63) // 64
    out = np.zeros(nw, dtype=np.uint64)
    idx = np.nonzero(boolarr)[0]
    if len(idx):
        np.bitwise_or.at(out, idx // 64, np.uint64(1) << (idx % 64).astype(np.uint64))
    return out

class GF2Space:
    """Linear algebra over GF(2)^C with vectors as (nw,) uint64 bitsets."""
    def __init__(self, dim):
        self.dim = dim
        self.nw = (dim + 63) // 64

    def rows_to_bits(self, arr):
        """arr: (nvec, nw) uint64 — already packed rows."""
        return arr

    def rank(self, mat):
        """mat: (r, nw) uint64 rows. GF(2) rank via elimination on words (slow but exact)."""
        # unpack to bits for elimination — dimensions are small enough (rows < 400, dim 1219)
        bits = np.unpackbits(mat.view(np.uint8), axis=1).reshape(mat.shape[0], self.nw * 64)[:, :self.dim].astype(np.uint8)
        # bit order note: unpackbits is big-endian within bytes — consistent as long as
        # packing uses the same convention everywhere. We use it only for rank/span checks.
        return int(gf2_rank(bits))

    @staticmethod
    def unpack(mat, nw, dim):
        return np.unpackbits(mat.view(np.uint8), axis=1).reshape(mat.shape[0], nw * 64)[:, :dim].astype(np.uint8)


def gf2_rank(bits):
    """bits: (r, c) uint8 — rank over GF(2), destructive copy."""
    a = bits.copy()
    r, c = a.shape
    rank = 0
    for col in range(c):
        piv = -1
        for row in range(rank, r):
            if a[row, col]:
                piv = row
                break
        if piv < 0:
            continue
        if piv != rank:
            a[[rank, piv]] = a[[piv, rank]]
        for row in range(r):
            if row != rank and a[row, col]:
                a[row] ^= a[rank]
        rank += 1
        if rank == r:
            break
    return rank


def gf2_solve_span(basis_bits, target_bits):
    """Check whether each target row is in span(basis_rows). Returns count in-span."""
    inb = 0
    for t in target_bits:
        m = np.vstack([basis_bits, t[None, :]])
        if gf2_rank(m) == gf2_rank(basis_bits):
            inb += 1
    return inb


if __name__ == "__main__":
    # sanity test of the linear algebra core
    rng = np.random.RandomState(0)
    b = (rng.rand(5, 100) < 0.5).astype(np.uint8)
    t = (rng.rand(2, 100) < 0.5).astype(np.uint8)
    print("rank test:", gf2_rank(b), "(expect 5)")
    combo = (b[0] ^ b[2] ^ b[4])[None, :]
    print("in-span test:", gf2_solve_span(b, combo), "(expect 1)")
    print("out-span test:", gf2_solve_span(b, t), "(expect 0 w.h.p.)")
