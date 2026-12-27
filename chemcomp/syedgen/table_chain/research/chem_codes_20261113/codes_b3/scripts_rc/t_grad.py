import sys, numpy as np
sys.argv = ['x', 'work/L1_c1_r.npz', '/dev/null', '100', '1']
src = open('scripts/refit_free.py').read().split("x = np.concatenate")[0]
exec(src)
x = np.concatenate([np.maximum(w0, 0).ravel(), np.maximum(-w0, 0).ravel(), H20.ravel()])
rng = np.random.default_rng(2)
for name, sl in (('P', slice(0, n)), ('N', slice(n, 2 * n)), ('H2', slice(2 * n, None))):
    for nu_, mu_ in ((0.0, 0.0), (100.0, 0.0), (0.0, 1e6)):
        globals()['mu'] = mu_
        d = np.zeros(len(x)); d[sl] = rng.standard_normal(d[sl].shape) * 1e-7
        if name in ('P', 'N'): d[sl] = np.abs(d[sl])
        f0, g0 = fun(x, nu_, 0.0); fp, _ = fun(x + d, nu_, 0.0); fm, _ = fun(x - d, nu_, 0.0)
        print(name, 'nu', nu_, 'mu', mu_, 'fd', (fp - fm) / 2, 'an', g0 @ d)
