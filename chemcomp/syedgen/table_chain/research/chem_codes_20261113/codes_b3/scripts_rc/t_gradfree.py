# Copyright 2026 Syed Asad Ali. Apache-2.0.
# codes_b3: component check of refit_free.py's analytic gradient (directional derivatives per variable block / term).
import sys, numpy as np
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from fastchem import Ref, Model, decode, N
from exact_refit import e2_and_grad
from core2 import D35, G2, FLOOR, MARGIN
edges = np.load(D35)['tree_edges']
s = np.load(sys.argv[1]); W = s['words'].astype(np.int64); w0 = s['w'].astype(float); H20 = s['H2'].astype(float)
ref = Ref(); m = Model(ref); m.set_vectors(decode(W, edges)); Ug = m.U
R, B, C = w0.shape
def terms(w, H2):
    Woff = H2 - w.sum(1); coef = np.einsum('rbc,rc->rb', w, Woff)
    h1p = ref.h1_base - (Ug.T * coef.reshape(-1)) @ Ug
    lam, phi = np.linalg.eigh(h1p)
    lam1 = float(np.abs(lam).sum())
    E2, gE2 = e2_and_grad(m, w)
    E_SOS = ref.ecore - ref.eta * ref.beta_1 - (lam1 - float(lam.sum())) - 0.5 * float(np.sum(Woff ** 2))
    gap = ref.E_upper - E_SOS
    Pib = (phi.T @ Ug.T) ** 2; sg = np.sign(lam)
    dl = -(sg @ Pib); dg = (1 - sg) @ Pib
    def back(Gc, Gwoff):
        Gc = Gc.reshape(R, B)
        gw = Gc[:, :, None] * Woff[:, None, :] - np.einsum('rb,rbc->rc', Gc, w)[:, None, :] - Gwoff[:, None, :]
        gH = np.einsum('rb,rbc->rc', Gc, w) + Gwoff
        return gw, gH
    return dict(lam1=(lam1, *back(dl, np.zeros_like(Woff))), E2=(E2, gE2, np.zeros_like(H2)),
                gap=(gap, *back(dg, Woff)))
rng = np.random.default_rng(3)
base = terms(w0, H20)
for scale in (1e-7, 1e-8):
    dw = rng.standard_normal(w0.shape) * scale * (w0 != 0); dH = rng.standard_normal(H20.shape) * scale
    tp = terms(w0 + dw, H20 + dH); tm = terms(w0 - dw, H20 - dH)
    for k in base:
        fd = (tp[k][0] - tm[k][0]) / 2; an = float(np.sum(base[k][1] * dw) + np.sum(base[k][2] * dH))
        print(f'scale {scale:g} {k}: fd {fd:.6e} analytic {an:.6e}', flush=True)
lam = np.linalg.eigvalsh(ref.h1_base - (Ug.T * np.einsum('rbc,rc->rb', w0, H20 - w0.sum(1)).reshape(-1)) @ Ug)
print('smallest |eigenvalues| of h1p', np.sort(np.abs(lam))[:5])
