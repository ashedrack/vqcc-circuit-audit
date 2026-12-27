"""Factored-covering synthesizer — greedy kernel extraction over GF(2).

Monomial space: positive-polarity monomials over 11 vars (2048 positions, bit i of
monomial index = variable i present). Each target output = set of required monomials
from exact ANF on care-completed truth table. Each candidate product = AND of two
affine forms; its expansion = monomial set of the polynomial product.

Exact-cover greedy: repeatedly pick the product maximizing shared coverage gain
across all 35 outputs; flip it into outputs where net-positive. Extraneous monomials
must be cancelled by later picks — tracked in the same residual sets (XOR algebra
makes coverage and cancellation the same operation: residual = symmetric difference
that must become empty).
"""
import sys, os, time
import numpy as np

NVAR = 11
NMONO = 1 << NVAR  # 2048 monomial positions (positive polarity)

def mobius_anf(tt):
    """tt: (2048,) uint8 truth table over input cells (cell index = input bits).
    Returns (2048,) uint8 ANF coefficients indexed by monomial."""
    a = tt.copy().astype(np.uint8)
    n = NVAR
    for i in range(n):
        step = 1 << i
        for base in range(0, NMONO, step * 2):
            a[base + step: base + 2 * step] ^= a[base: base + step]
    return a

def affine_anf(mask):
    """12-bit affine form mask -> (2048,) uint8 ANF over monomials.
    bit i set = variable i present; bit 11 = constant."""
    a = np.zeros(NMONO, dtype=np.uint8)
    if (mask >> NVAR) & 1:
        a[0] = 1  # constant monomial
    for i in range(NVAR):
        if (mask >> i) & 1:
            a[1 << i] ^= 1
    return a

def polymul(p, q):
    """GF(2) polynomial product in monomial space. XOR-convolution."""
    res = np.zeros(NMONO, dtype=np.uint8)
    pi = np.nonzero(p)[0]
    qi = np.nonzero(q)[0]
    for a in pi:
        for b in qi:
            res[a | b] ^= 1  # monomial union; x^2 = x in Boolean ring
    return res

# precompute affine form ANFs
FORMS_ANF = np.array([affine_anf(m) for m in range(4096)], dtype=np.uint8)  # (4096, 2048)
FORM_COST_LITS = np.array([bin(m & 2047).count("1") for m in range(4096)])

def expansion(f, g):
    return polymul(FORMS_ANF[f], FORMS_ANF[g])

def care_completion(targets_bits, nvars=NVAR, ncare=1219):
    """targets_bits: (m, ncare) uint8 on care cells. Embed into 2048-cell space
    with don't-care cells (addresses >= ncare) set to zero. Returns (m, 2048)."""
    full = np.zeros((targets_bits.shape[0], NMONO), dtype=np.uint8)
    full[:, :ncare] = targets_bits
    return full

def targets_to_anf(targets_full):
    return np.array([mobius_anf(t) for t in targets_full])

class KernelSynth:
    def __init__(self, anf_targets):
        """anf_targets: (m, 2048) uint8 required monomials per output."""
        self.m = anf_targets.shape[0]
        self.residual = anf_targets.copy()          # monomials still unmatched
        self.products = []                           # list of (f, g) form pairs
        self.assignments = [[] for _ in range(self.m)]

    def coverage_gain(self, exp):
        """Total coverage improvement if product with expansion exp added optimally.
        For each output: flipping exp into residual changes unmatched count by
        (extraneous) - (covered) = popcount(exp & ~res) - popcount(exp & res)."""
        gains = []
        tot_cover = 0
        tot_extra = 0
        for o in range(self.m):
            res = self.residual[o]
            inter = int((exp & res).sum())
            extra = int(exp.sum()) - inter
            gains.append((inter, extra))
            tot_cover += inter
            tot_extra += extra
        return gains, tot_cover, tot_extra

    def greedy(self, candidate_pairs, max_products=600, penalty=0.0, log_every=25):
        """candidate_pairs: list/array of (f, g) form index pairs to consider."""
        # precompute expansions lazily with cache
        cache = {}
        def exp_of(pair):
            if pair not in cache:
                cache[pair] = expansion(*pair)
            return cache[pair]
        step = 0
        while step < max_products:
            # stop when all residuals empty
            weights = [int(r.sum()) for r in self.residual]
            if sum(weights) == 0:
                break
            best = None  # (score, pair, per-output include decisions)
            for pair in candidate_pairs:
                e = exp_of(pair)
                score = 0
                includes = []
                for o in range(self.m):
                    res = self.residual[o]
                    inter = int((e & res).sum())
                    extra = int(e.sum()) - inter
                    net = inter - penalty * extra - (inter - extra) * 0  # net = covered - penalty*extraneous
                    # include if it reduces residual weight: flipping e reduces weight by inter - extra
                    imp = inter - extra
                    if imp > 0:
                        includes.append(o)
                        score += imp
                    elif inter > 0 and extra == 0:
                        includes.append(o)
                        score += imp
                if score > 0 and (best is None or score > best[0]):
                    best = (score, pair, includes)
            if best is None:
                print(f"  greedy stuck at step {step}: residual total {sum(weights)}")
                break
            score, pair, includes = best
            e = exp_of(pair)
            idx = len(self.products)
            self.products.append(pair)
            for o in includes:
                self.residual[o] ^= e
                self.assignments[o].append(idx)
            step += 1
            if step % log_every == 0:
                print(f"  step {step}: residual {sum(int(r.sum()) for r in self.residual)}, last score {score}")
        return self

    def total_residual(self):
        return int(sum(r.sum() for r in self.residual))


def batch0_anf(ncare=1219):
    """Exact-ANF targets for batch 0 delta with zero completion on don't cares."""
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from compiler import load_angle_table, batch_delta
    table = load_angle_table()
    delta = batch_delta(table, 0, 5)
    outs = []
    for j in range(5):
        for bit in range(7):
            t = np.zeros(NMONO, dtype=np.uint8)
            t[:ncare] = ((delta[:, j] >> bit) & 1).astype(np.uint8)
            outs.append(t)
    full = np.array(outs)  # (35, 2048) with dc zeros
    return np.array([mobius_anf(t) for t in full])


def candidate_pairs(max_lits=4, include_const=True):
    """Generate candidate (f, g) form pairs restricted to forms with <= max_lits literals."""
    forms = [m for m in range(4096) if FORM_COST_LITS[m] <= max_lits]
    print(f"forms with <= {max_lits} literals: {len(forms)}")
    pairs = []
    for i, f in enumerate(forms):
        for g in forms[i + 1:]:
            pairs.append((f, g))
    print(f"candidate pairs: {len(pairs)}")
    return pairs


if __name__ == "__main__":
    t0 = time.time()
    print("computing batch-0 exact ANF targets …")
    anf = batch0_anf()
    weights = [int(r.sum()) for r in anf]
    print(f"monomial counts per output: mean {np.mean(weights):.0f} min {min(weights)} max {max(weights)}")
    print(f"total monomial slots: {sum(weights)}  (elapsed {time.time()-t0:.0f}s)")
