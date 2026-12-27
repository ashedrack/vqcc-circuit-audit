# Copyright 2026 Syed Asad Ali. Apache-2.0.
# Credits: Syed Asad Ali with a team of AI agents (GPT-6 Astra Pro, Gemini 4 Argon, Fable 5.2, Mythos 5.2, Opus 5.5).
"""68-AND high-cache plane: exact linear conditions on the words, per loader and per alpha.

Conventions follow D35's k8_cache_constraints.py (own code): words 1220 x 75, loader k loads
D = batch(k-1) XOR batch(k); the fixed high functions are the low-ANF slices l0, l1, l0l1 (rows 16h+0..3)
of each of the 35 payload bits (5 words x bits 0-6), the five helper high parts, the constant and the 7
address bits. A cache plane alpha (77-bit truth functional) is usable iff alpha_76 = 1, the constant and
the address bits are in ker(alpha) and every fixed function is in ker(alpha).
"""
import numpy as np

NH = 77
FULL = (1 << NH) - 1
HIGH_BITS = [sum(((h >> j) & 1) << h for h in range(NH)) for j in range(7)]
HIGH_MON = [sum(int(h & m == m) << h for h in range(NH)) for m in range(NH)]


def par(x):
    return int(x).bit_count() & 1


def truth(col):
    return sum(int(v) << h for h, v in enumerate(col))


def lowanf4(W, k):
    """(77, 4) uint64: per block the 35-bit payload ANF over (l0, l1) at rows 16h+0..3 of loader k's delta."""
    W = np.asarray(W, dtype=np.uint8)
    D = W[:, 5 * k - 5:5 * k] ^ W[:, 5 * k:5 * k + 5]
    packed = np.zeros(1220, dtype=np.uint64)
    for j in range(5):
        packed |= (D[:, j].astype(np.uint64) & np.uint64(127)) << np.uint64(7 * j)
    f = packed[np.arange(NH)[:, None] * 16 + np.arange(4)[None, :]].copy()
    f[:, 1] ^= f[:, 0]
    f[:, 3] ^= f[:, 2]
    f[:, 2] ^= f[:, 0]
    f[:, 3] ^= f[:, 1]
    return f


def batch_lowanf4(W, c):
    """same as lowanf4 for ONE batch c alone (syndromes are linear: loader k = batch k-1 xor batch k)."""
    W = np.asarray(W, dtype=np.uint8)
    D = W[:, 5 * c:5 * c + 5]
    packed = np.zeros(1220, dtype=np.uint64)
    for j in range(5):
        packed |= (D[:, j].astype(np.uint64) & np.uint64(127)) << np.uint64(7 * j)
    f = packed[np.arange(NH)[:, None] * 16 + np.arange(4)[None, :]].copy()
    f[:, 1] ^= f[:, 0]
    f[:, 3] ^= f[:, 2]
    f[:, 2] ^= f[:, 0]
    f[:, 3] ^= f[:, 1]
    return f


def cross_vectors(f):
    """105 truth vectors: index (low-1)*35 + bit, low in 1..3 (l0, l1, l0l1), bit = 7*word + bitpos."""
    out = []
    for low in range(1, 4):
        col = f[:, low]
        for bit in range(35):
            out.append(truth((col >> np.uint64(bit)) & np.uint64(1)))
    return out


def helper_vectors(W):
    W = np.asarray(W, dtype=np.uint8)
    helper = ((W[::16, :5] >> 7) ^ (W[::16, :5] >> 6)) & 1
    return [truth(helper[:, j]) for j in range(5)]


def syndrome(vectors, alpha):
    return [par(v & alpha) for v in vectors]


def rref_rows(rows, nbits):
    """reduced basis (list of ints) with pivots."""
    piv = {}
    for r in rows:
        x = int(r)
        for p in sorted(piv, reverse=True):
            if x >> p & 1:
                x ^= piv[p]
        if x:
            p = x.bit_length() - 1
            for q in list(piv):
                if piv[q] >> p & 1:
                    piv[q] ^= x
            piv[p] = x
    return piv


def alpha_space(constraint_vectors):
    """alpha with alpha_76 = 1 and <alpha, v> = 0 for v in constraint_vectors (each a 77-bit int).
    Returns (alpha0, kernel_basis) or (None, []) if infeasible."""
    # solve linear system over GF(2): unknown alpha (77 bits); equations <alpha,v>=0, alpha_76 = 1
    eqs = [(int(v), 0) for v in constraint_vectors] + [(1 << 76, 1)]
    piv = {}  # pivot bit -> (row, rhs)
    for v, b in eqs:
        x, r = v, b
        for p in sorted(piv, reverse=True):
            if x >> p & 1:
                x ^= piv[p][0]
                r ^= piv[p][1]
        if x:
            p = x.bit_length() - 1
            for q in list(piv):
                if piv[q][0] >> p & 1:
                    piv[q] = (piv[q][0] ^ x, piv[q][1] ^ r)
            piv[p] = (x, r)
        elif r:
            return None, []
    free = [i for i in range(NH) if i not in piv]
    alpha0 = 0
    for p, (row, r) in piv.items():
        if r:
            alpha0 |= 1 << p
    kernel = []
    for fbit in free:
        a = 1 << fbit
        for p, (row, r) in piv.items():
            if row >> fbit & 1:
                a |= 1 << p
        kernel.append(a)
    return alpha0, kernel


def base_constraints(W):
    return [FULL] + HIGH_BITS + helper_vectors(W)


def min_weight_alpha(vectors, alpha0, kernel, rng, iters=2000, weights=None):
    """Minimise sum of weights of odd syndromes over alpha = alpha0 + span(kernel). Random-restart
    information-set style search: Gaussian elimination on a random column order, then greedy flips."""
    n = len(vectors)
    wts = np.ones(n) if weights is None else np.asarray(weights, float)
    # syndrome matrix of kernel generators: G[t] = bits over vectors
    G = np.array([[par(v & g) for v in vectors] for g in kernel], dtype=np.uint8)
    s0 = np.array([par(v & alpha0) for v in vectors], dtype=np.uint8)
    m = len(kernel)
    best = (float(wts @ s0), alpha0, s0.copy())
    for it in range(iters):
        # random information set: eliminate to make syndrome zero on a random set of up to m positions
        order = rng.permutation(n)
        A = G.copy(); comb = np.eye(m, dtype=np.uint8); s = s0.copy(); a = alpha0
        rows_used = np.zeros(m, bool)
        coef = np.zeros(m, dtype=np.uint8)
        Ar = A.copy(); Cr = comb.copy()
        pivrow = []
        for col in order:
            cand = np.flatnonzero((Ar[:, col] == 1) & ~rows_used)
            if len(cand) == 0:
                continue
            r = cand[0]
            rows_used[r] = True
            others = np.flatnonzero(Ar[:, col] == 1)
            others = others[others != r]
            Ar[others] ^= Ar[r]
            Cr[others] ^= Cr[r]
            pivrow.append((col, r))
            if rows_used.all():
                break
        # choose combination zeroing s on pivot columns
        x = np.zeros(m, dtype=np.uint8)
        cur = s.copy()
        for col, r in pivrow:
            if cur[col]:
                cur ^= Ar[r]
                x ^= Cr[r]
        # local greedy improvement over generator rows
        val = float(wts @ cur)
        improved = True
        while improved:
            improved = False
            for r in range(m):
                nv = float(wts @ (cur ^ Ar[r]))
                if nv < val - 1e-12:
                    cur ^= Ar[r]; x ^= Cr[r]; val = nv; improved = True
        if val < best[0]:
            a = alpha0
            for t in np.flatnonzero(x):
                a ^= kernel[t]
            assert np.array_equal(np.array([par(v & a) for v in vectors], dtype=np.uint8), cur)
            best = (val, a, cur.copy())
    return best
