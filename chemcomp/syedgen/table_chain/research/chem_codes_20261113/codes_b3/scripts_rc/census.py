# Copyright 2026 Syed Asad Ali. Apache-2.0.
# Credits: Syed Asad Ali with a team of AI agents (GPT-6 Astra Pro, Gemini 4 Argon, Fable 5.2, Mythos 5.2, Opus 5.5).
"""Census of 68-AND cache obstructions per loader: D35's fixed ALPHA vs the best alpha per loader.
usage: census.py WORDS.npz [iters]"""
import sys, json, time
import numpy as np
sys.path.insert(0, __file__.rsplit('/', 1)[0])
from cachelib import (lowanf4, cross_vectors, helper_vectors, base_constraints, alpha_space, min_weight_alpha,
                      syndrome, rref_rows, par)

ALPHA_D35 = 150452120774185413501153


def load(p):
    z = np.load(p)
    return z['words' if 'words' in z.files else 'angle_words'].astype(np.uint8)


def main():
    W = load(sys.argv[1])
    iters = int(sys.argv[2]) if len(sys.argv) > 2 else 400
    rng = np.random.default_rng(1)
    base = base_constraints(W)
    print('D35 ALPHA weight', bin(ALPHA_D35).count('1'), 'base syndromes', syndrome(base, ALPHA_D35))
    a0, ker = alpha_space(base)
    print('alpha space dim', len(ker), 'feasible', a0 is not None)
    out = []
    for k in range(1, 15):
        t = time.time()
        vec = cross_vectors(lowanf4(W, k))
        nz = [v for v in vec if v]
        rank = len(rref_rows(nz + base, 77))
        obs_d35 = sum(syndrome(vec, ALPHA_D35))
        best = min_weight_alpha(vec, a0, ker, rng, iters=iters)
        out.append(dict(k=k, nonzero=len(nz), rank_with_base=rank, obs_D35_alpha=obs_d35, best_obs=int(best[0]),
                        best_alpha=str(best[1]), best_obs_idx=[int(i) for i in np.flatnonzero(best[2])]))
        print(json.dumps({x: out[-1][x] for x in ['k', 'nonzero', 'rank_with_base', 'obs_D35_alpha', 'best_obs',
                                                   'best_obs_idx']}), round(time.time() - t, 1), 's', flush=True)


if __name__ == '__main__':
    main()
