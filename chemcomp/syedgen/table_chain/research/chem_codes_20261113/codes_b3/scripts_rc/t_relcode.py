# Copyright 2026 Syed Asad Ali. Apache-2.0.
# codes_b3 test: force a RELATIVE bit-B parity code between batches A and B2 (P_B(B2) xor P_B(A) of degree <= DEG in the
# low bits per block, apart from a common part), by crude XOR flips of bit B of one word of batch B2. Physics ignored.
# usage: t_relcode.py IN.npz OUT.npz A B2 BIT DEG [WORD]
import sys, numpy as np
from itertools import combinations
src, out, A, B2, BIT, DEG = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5]), int(sys.argv[6])
WORD = int(sys.argv[7]) if len(sys.argv) > 7 else 0
s = np.load(src); W = s['words'].astype(np.int64).copy()
def par(Wt, b):
    return np.bitwise_xor.reduce((Wt[:, 5 * b:5 * b + 5] >> BIT) & 1, axis=1)
f = par(W, A) ^ par(W, B2)
fp = np.zeros(1232, np.int64); fp[:1220] = f
F = fp.reshape(77, 16).copy()
# low ANF per block
for b in range(4):
    for l in range(16):
        if l & (1 << b): F[:, l] ^= F[:, l ^ (1 << b)]
mons = [m for m in range(16) if bin(m).count('1') > DEG]
q0 = {m: int(np.round(F[:76, m].mean())) for m in mons}
LOWS = np.arange(16)
flips = 0
for h in range(77):
    g = np.zeros(16, np.int64)
    for m in mons:
        if F[h, m] ^ q0[m]:
            g ^= ((LOWS & m) == m).astype(np.int64)
    rows = 16 * h + np.flatnonzero(g)
    rows = rows[rows < 1220]
    W[rows, 5 * B2 + WORD] ^= (1 << BIT)
    flips += len(rows)
np.savez(out, words=W, w=s['w'], H2=s['H2'])
print('flips', flips, 'monomials', mons)
