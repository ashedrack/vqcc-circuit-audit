import sys, numpy as np
sys.path.insert(0, 'scripts')
from relations import anf, FREE
z = np.load('/Users/asad.ali/Quantum-Kaggle/research/chem_D35_check_20261112/x/package_D35/submission.npz'); W = z['angle_words'].astype(np.int64)
POP = np.array([bin(l).count('1') for l in range(16)])
bad = []
for t in range(75):
    c = anf(((W[:, t] & 1).astype(np.uint8))[:, None])[:, :, 0]
    m = np.zeros((77, 16), bool); m[1:, POP >= 2] = True; m &= ~FREE
    m0 = np.zeros((77, 16), bool); m0[0, POP >= 2] = True
    bad.append((t, int(c[m].sum()), int(c[m0].sum())))
print([b for b in bad if b[0] >= 15 and (b[1] or b[2])])
print('batches 0-2:', [b for b in bad if b[0] < 15][:15])
