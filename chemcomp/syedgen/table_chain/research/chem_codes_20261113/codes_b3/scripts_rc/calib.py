import sys, time, numpy as np
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from fastchem import Ref, Model, decode, official
z = np.load('/Users/asad.ali/Quantum-Kaggle/research/chem_D35_check_20261112/x/package_D35/submission.npz')
print({k: z[k].shape for k in z.files})
W = z['angle_words'].astype(np.int64); edges = z['tree_edges']; w = z['W'].astype(float); H2 = z['H2_I'].astype(float)
t=time.time(); ref = Ref(); m = Model(ref); m.set_vectors(decode(W, edges)); e = m.metrics(w, H2); print('own', e, time.time()-t)
t=time.time(); o = official(W, w, H2, edges); print('official', o, time.time()-t)
print('nonzero w', int((np.abs(w)>1e-12).sum()), w.size)
