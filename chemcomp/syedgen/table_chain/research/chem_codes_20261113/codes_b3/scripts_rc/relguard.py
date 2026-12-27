# Copyright 2026 Syed Asad Ali. Apache-2.0.
# Credits: Syed Asad Ali with a team of AI agents (GPT-6 Astra Pro, Gemini 4 Argon, Fable 5.2, Mythos 5.2, Opus 5.5).
"""codes_b3 parity guard for RELATIVE codes. env RELPAR = "b:bits;b:bits;..." (e.g. "11:3;12:2,3;13:2,3;14:2,3"):
batch b carries relative relations P_k(b) xor P_k(b-1) in S/S2 for those bits k. A row move of batch c must then keep
the parity of every bit in guarded(c) = RELPAR[c] | RELPAR[c+1] (c is the anchor of c+1). Without RELPAR: no-op."""
import os
import numpy as np


def _parse():
    d = {}
    for item in os.environ.get('RELPAR', '').split(';'):
        if item.strip():
            b, bits = item.split(':')
            d[int(b)] = {int(x) for x in bits.split(',') if x}
    return d


RELP = _parse()


def guarded(b):
    return RELP.get(b, set()) | RELP.get(b + 1, set())


def ok_rows(old5, new5, b):
    """old5, new5: (n, 5) or (5,) int arrays (batch-b words). True where every guarded parity is unchanged."""
    g = guarded(b)
    o = np.atleast_2d(np.asarray(old5)); n = np.atleast_2d(np.asarray(new5))
    ok = np.ones(len(o), bool)
    for k in g:
        ok &= np.bitwise_xor.reduce((o >> k) & 1, axis=1) == np.bitwise_xor.reduce((n >> k) & 1, axis=1)
    return ok if np.asarray(old5).ndim == 2 else bool(ok[0])


def bit2_affine_only(b):
    return 2 in guarded(b)
