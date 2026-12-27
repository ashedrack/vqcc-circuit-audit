# Copyright 2026 Syed Asad Ali. Apache-2.0.
# Credits: Syed Asad Ali with a team of AI agents (GPT-6 Astra Pro, Gemini 4 Argon, Fable 5.2, Mythos 5.2, Opus 5.5).
"""codes_c2: extra affine bit-1 relations on loader deltas.

A relation (k, mask, deg) says: g = XOR of bit 1 over the words j with mask bit j set and of bit 2 over the words j
with mask bit 5+j set (10-bit mask; masks below 32 are bit-1 only) of the loader-k delta D_k = batch(k-1) xor batch(k) has low degree <= deg per block apart from one shared pure-low part of
higher degree (deg 1: S, affine; deg 2: S2, quadratic). The loader-k tensor gains one forced zero per low coordinate
of degree > deg: one deg-1 relation = 11 forced zeros = 2 fewer products (measured 189 -> 187; two: 185); two deg-2
relations = 10 forced zeros = 2 fewer products (measured 187; one alone: 189). JSON list [[k, mask, deg], ...]
(deg defaults to 1 for [k, mask]).

rel_ok(old, new, rels) is the guard every word-changing step uses: a candidate row move is allowed only if it keeps
g (per row) of both batches of every relation unchanged, so S-membership is preserved exactly.
"""
import json
import numpy as np

LOWS = np.arange(16)


def load_rels(path):
    if not path:
        return []
    return [(int(r[0]), int(r[1]), int(r[2]) if len(r) > 2 else 1) for r in json.load(open(path))]


def gval(W, b, mask):
    W = np.asarray(W, dtype=np.int64)
    v = np.zeros(W.shape[0], dtype=np.int64)
    for j in range(5):
        if mask >> j & 1:
            v ^= (W[:, 5 * b + j] >> 1) & 1
        if mask >> (5 + j) & 1:
            v ^= (W[:, 5 * b + j] >> 2) & 1
    return v


def rel_ok(old, new, rels):
    """old, new: (n, 75) word rows. True where every relation batch keeps its g value."""
    ok = np.ones(len(old), bool)
    for k, mask, *_ in rels:
        for b in (k - 1, k):
            ok &= gval(old, b, mask) == gval(new, b, mask)
    return ok


def mismatch(W, k, mask):
    return (gval(W, k - 1, mask) ^ gval(W, k, mask)).astype(np.uint8)


def anf_low(f):
    """per-block low ANF of a (1220,) bit vector (blocks of 16; block 76 padded with zeros)."""
    fp = np.zeros(1232, np.int64); fp[:1220] = f
    F = fp.reshape(77, 16).copy()
    for b in range(4):
        for l in range(16):
            if l & (1 << b):
                F[:, l] ^= F[:, l ^ (1 << b)]
    return F


def in_S_full(f, deg=1):
    """exact test on the real addresses: low ANF coefficients of degree > deg equal in all blocks 0..75; for deg 1 the
    partial block 76 (rows 1216-1219, l0/l1 only) must match the shared part on monomial l0l1 (deg 2: no condition,
    rows 1216-1219 carry no monomial of degree > 2)."""
    F = anf_low(f)
    NL = [l for l in range(16) if bin(l).count('1') > deg]
    for l in NL:
        if len(set(F[:76, l].tolist())) > 1:
            return False
    if deg >= 2:
        return True
    g = np.asarray(f[1216:1220], dtype=np.int64)
    c3 = g[0] ^ g[1] ^ g[2] ^ g[3]
    return int(c3) == int(F[0, 3])


def check_all(W, rels):
    return all(in_S_full(mismatch(W, k, m), d) for k, m, d in rels)


def batch_masks(rels):
    """batch -> list of relation masks touching it (for the fast scalar guard)."""
    out = {}
    for k, m, *_ in rels:
        out.setdefault(k - 1, []).append(m); out.setdefault(k, []).append(m)
    return out


def g_delta_ok(bm, b, changes):
    """fast scalar guard: changes = [(word j, old value, new value), ...] in batch b; True if every relation mask on
    batch b keeps its g value."""
    ms = bm.get(b)
    if not ms:
        return True
    for m in ms:
        t = 0
        for j, o, n in changes:
            d = int(o) ^ int(n)
            if m >> j & 1:
                t ^= (d >> 1) & 1
            if m >> (5 + j) & 1:
                t ^= (d >> 2) & 1
        if t:
            return False
    return True
