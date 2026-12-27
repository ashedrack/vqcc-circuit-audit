# Copyright 2026 Syed Asad Ali. Apache-2.0.
# Credits: Syed Asad Ali with a team of AI agents (GPT-6 Astra Pro, Gemini 4 Argon, Fable 5.2, Mythos 5.2, Opus 5.5).
"""Own 68-AND high-cache planner for an arbitrary cache plane alpha.

Output format = the high_cache_plan of our D35 plans (read by loader/tc/high_subspace_emitter.py): operations
with left_form / right_form = XOR masks over the function list [x0..x6, op0, op1, ...] and the truth table of
their AND. The span of {1, x0..x6, all op truths} must be ker(alpha) (rank 76); every op must add rank.
Randomised greedy: lowest-degree new direction first, mixed (XOR) factors allowed.
"""
import random, sys, json, time
sys.path.insert(0, __file__.rsplit('/', 1)[0])
from cachelib import NH, FULL, HIGH_BITS, par

SUBMASK = [sum(1 << a for a in range(NH) if a & m == a) for m in range(NH)]


def anf(t):
    return sum(par(t & SUBMASK[m]) << m for m in range(NH))


def degree(t):
    a = anf(t)
    return max((bin(m).count('1') for m in range(NH) if a >> m & 1), default=-1)


class Span:
    def __init__(self):
        self.piv = {}

    def reduce(self, x):
        for p in sorted(self.piv, reverse=True):
            if x >> p & 1:
                x ^= self.piv[p]
        return x

    def add(self, x):
        x = self.reduce(x)
        if x:
            self.piv[x.bit_length() - 1] = x
            return True
        return False

    def rank(self):
        return len(self.piv)


def plan_cache(alpha, seed=0, tries=200, pool_pairs=60):
    assert alpha >> 76 & 1
    assert par(alpha & FULL) == 0 and all(par(alpha & v) == 0 for v in HIGH_BITS)
    for t in range(tries):
        rng = random.Random(seed * 100003 + t)
        funcs = list(HIGH_BITS)
        span = Span(); span.add(FULL)
        for v in funcs:
            span.add(v)
        ops = []
        ok = True
        while len(ops) < 68:
            nf = len(funcs)
            # factor pool: single functions, plus random XOR pairs
            singles = [(1 << i, funcs[i]) for i in range(nf)]
            lin = [(1 << i, funcs[i]) for i in range(7)] + [((1 << i) | (1 << j), funcs[i] ^ funcs[j])
                                                           for i in range(7) for j in range(i + 1, 7)]
            mixed = []
            for _ in range(pool_pairs):
                i, j = rng.sample(range(nf), 2)
                mixed.append(((1 << i) | (1 << j), funcs[i] ^ funcs[j]))
            best = None
            for A in singles + mixed:
                for B in lin:
                    if A[0] == B[0]:
                        continue
                    P = A[1] & B[1]
                    if par(P & alpha):
                        continue
                    r = span.reduce(P)
                    if not r:
                        continue
                    d = degree(P)
                    key = (d, bin(A[0]).count('1') + bin(B[0]).count('1'), rng.random())
                    if best is None or key < best[0]:
                        best = (key, A, B, P)
            if best is None:
                ok = False
                break
            _, A, B, P = best
            span.add(P)
            ops.append(dict(left_form=A[0], right_form=B[0], truth=P))
            funcs.append(P)
        if ok and span.rank() == 76:
            mixed_n = sum(1 for o in ops if bin(o['left_form']).count('1') > 1 or bin(o['right_form']).count('1') > 1)
            return dict(alpha=alpha, rank=76, AND_count=68, mixed_factor_ANDs=mixed_n, operations=ops,
                        cache_realizability_only=True, planner='codes_b3/cacheplan.py', planner_try=t)
    return None


def check_plan(plan):
    """independent check of the format the emitter reads."""
    funcs = list(HIGH_BITS)
    span = Span(); span.add(FULL)
    for v in funcs:
        span.add(v)
    alpha = plan['alpha']
    for op in plan['operations']:
        L = 0; R = 0
        for i in range(len(funcs)):
            if op['left_form'] >> i & 1: L ^= funcs[i]
            if op['right_form'] >> i & 1: R ^= funcs[i]
        assert op['left_form'] < (1 << len(funcs)) and op['right_form'] < (1 << len(funcs))
        t = L & R
        assert t == op['truth']
        assert par(t & alpha) == 0
        assert span.add(t)
        funcs.append(t)
    assert span.rank() == 76 == plan['rank'] and len(plan['operations']) == 68 == plan['AND_count']
    return True


if __name__ == '__main__':
    import numpy as np
    sys.path.insert(0, __file__.rsplit('/', 1)[0])
    from cachelib import alpha_space
    alpha = int(sys.argv[1]) if len(sys.argv) > 1 else 150452120774185413501153
    t0 = time.time()
    p = plan_cache(alpha)
    print('D35 alpha plan', p is not None, round(time.time() - t0, 2), 's', p and p['mixed_factor_ANDs'], p and p['planner_try'])
    if p: check_plan(p)
    a0, ker = alpha_space([FULL] + HIGH_BITS)
    rng = np.random.default_rng(5)
    okn = 0
    for i in range(int(sys.argv[2]) if len(sys.argv) > 2 else 20):
        a = a0
        for g, c in zip(ker, rng.integers(0, 2, len(ker))):
            if c: a ^= g
        t0 = time.time()
        p = plan_cache(a, seed=i, tries=50)
        okn += p is not None
        if p: check_plan(p)
        print(i, 'weight', bin(a).count('1'), 'ok', p is not None, round(time.time() - t0, 2), 's',
              p and p['planner_try'], flush=True)
    print('realised', okn)
