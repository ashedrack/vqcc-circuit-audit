# Copyright 2026 Syed Asad Ali. Apache-2.0.
# Credits: Syed Asad Ali with a team of AI agents (GPT-6 Astra Pro, Gemini 4 Argon, Fable 5.2, Mythos 5.2, Opus 5.5).
"""codes_b3: exact d(error_1^2) (mHa^2) of one-body row replacements (ob3's formula, assignment held), for pricing
one-body flips inside the imposition decodes (instead of a constant 1e-6)."""
import numpy as np
from scipy.optimize import linear_sum_assignment
from fastchem import Model, decode, N


def e1_setup(ref, W, w, H2, edges):
    m = Model(ref); m.set_vectors(decode(W, edges))
    Woff = H2 - w.sum(1); coef = np.einsum('rbc,rc->rb', w, Woff).reshape(-1)
    h1p = ref.h1_base - (m.U.T * coef) @ m.U
    lam, phi = np.linalg.eigh(h1p)
    V1 = decode(W[:N], edges)
    ov = np.abs(V1 @ phi); qi, ii = linear_sum_assignment(-ov)
    perm = np.empty(N, dtype=int); perm[qi] = ii
    ml = lam[perm]
    R1 = (V1.T * ml) @ V1 - h1p
    return V1, ml, R1


def e1_dcost(rows, newrows, ctx, edges):
    """rows: (n,) one-body row ids; newrows: (n, 75) replacement words -> d(e1^2) in mHa^2 (each alone)."""
    V1, ml, R1 = ctx
    Vn = decode(newrows, edges)
    v = V1[rows]
    qn = np.einsum('ip,pq,iq->i', Vn, R1, Vn); qo = np.einsum('ip,pq,iq->i', v, R1, v)
    return (2 * ml[rows] * (qn - qo) + ml[rows] ** 2 * (2 - 2 * np.einsum('ip,ip->i', Vn, v) ** 2)) * 1e6
