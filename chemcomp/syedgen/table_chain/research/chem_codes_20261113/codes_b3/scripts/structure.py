# Copyright 2026 Syed Asad Ali. Apache-2.0.
"""Per-batch code structure of a word table (bit0 affine-low, bit1 parity affine, bit2 parity quadratic, helper)."""
import sys, numpy as np
NH, NL = 77, 16
def anf(bits):
    n = bits.shape[1]
    f = np.zeros((1232, n), dtype=np.uint8); f[:len(bits)] = bits
    f = f.reshape(NH, NL, n).copy()
    for b in range(4):
        for l in range(NL):
            if l & (1 << b): f[:, l] ^= f[:, l ^ (1 << b)]
    for b in range(7):
        for h in range(NH):
            if h & (1 << b): f[h] ^= f[h ^ (1 << b)]
    return f
POP = np.array([bin(l).count('1') for l in range(16)])
def viol(f, mindeg, pure_ok=True):
    """number of nonzero determined ANF coeffs with low-degree >= mindeg (h'!=0 if pure_ok)."""
    c = anf(f[:, None])[:, :, 0]
    m = np.zeros((NH, NL), bool); m[(0 if not pure_ok else 1):, POP >= mindeg] = True
    m[76, 4:] = False
    return int(c[m].sum())
if __name__ == '__main__':
    z = np.load(sys.argv[1]); W = z['angle_words'].astype(np.int64)
    print(W.shape, W.min(), W.max())
    for b in range(15):
        w = W[:, 5*b:5*b+5]
        lsb = [viol(((w[:, j]) & 1).astype(np.uint8), 2) for j in range(5)]
        lsbp = [viol(((w[:, j]) & 1).astype(np.uint8), 2, False) for j in range(5)]
        b1 = [viol(((w[:, j] >> 1) & 1).astype(np.uint8), 2) for j in range(5)]
        par = [viol(np.bitwise_xor.reduce((w >> k) & 1, axis=1).astype(np.uint8), 2) for k in range(8)]
        par3 = [viol(np.bitwise_xor.reduce((w >> k) & 1, axis=1).astype(np.uint8), 3) for k in range(8)]
        hlp = [viol((((w[:, j] >> 7) ^ (w[:, j] >> 6)) & 1).astype(np.uint8), 1, False) for j in range(5)]
        b7 = [viol(((w[:, j] >> 7) & 1).astype(np.uint8), 2) for j in range(5)]
        print(b, 'lsb', lsb, lsbp, 'bit1', b1, 'par>=2', par, 'par>=3', par3, 'b7^b6 nonconst', hlp, 'b7', b7)
