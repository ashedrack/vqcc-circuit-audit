import sys, os, numpy as np
os.environ['E1CAP'] = '19.0'
sys.argv = ['x', 'work/G2_nu368.npz', '/dev/null', '368', '1']
src = open('scripts/refit_free.py').read().split("x = np.concatenate")[0]
exec(src)
x = np.concatenate([np.maximum(w0, 0).ravel(), np.maximum(-w0, 0).ravel(), H20.ravel()])
rng = np.random.default_rng(3)
for name, sl in (('P', slice(0, n)), ('N', slice(n, 2 * n)), ('H2', slice(2 * n, None))):
    for nu_ in (0.0,):
        globals()['mu'] = 0.0
        d = np.zeros(len(x)); d[sl] = np.abs(rng.standard_normal(d[sl].shape)) * 1e-8
        f0, g0 = fun(x, nu_, 0.0); fp, _ = fun(x + d, nu_, 0.0); fm, _ = fun(x - d, nu_, 0.0)
        print(name, 'fd', (fp - fm) / 2, 'an', g0 @ d, 'e1', fun.last[4] * 1e3)
