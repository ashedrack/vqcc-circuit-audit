"""Shared-monomial AND-XOR DAG synthesizer with don't-care exploitation.

Problem: given n input variables, a care mask over the 2^n input patterns,
and m target Boolean functions, find a network of degree-2 AND nodes
(each = 1 Toffoli) plus free XOR/X such that every target is an XOR of a
subset of available terms, correct on all care patterns.

Cost model matches the deployed competition circuits:
  - each AND node: 1 Toffoli-like (compute). Erasure is free (HMR + CZ correction).
  - literals xi and ~xi free (X gates pair up). XOR/fanout free (CX).
  - workspace: number of simultaneously-live monomials <= W (cap-dependent).

Greedy core: repeatedly add the product term with the best gain-per-cost,
where gain = total reduction in care-masked output errors after flipping the
term into each output where it helps.
"""
import numpy as np

W64 = 64
def pack(bits_bool):
    """(n,) bool -> (ceil(n/64),) uint64 little-endian bitset."""
    n = len(bits_bool)
    padded = np.zeros((n + 63) // 64 * 64, dtype=np.uint8)
    padded[:n] = bits_bool.astype(np.uint8)
    return np.packbits(padded.reshape(-1, 8)[:, ::-1].reshape(-1)).view(np.uint64) if False else _pack_le(bits_bool)

def _pack_le(bits_bool):
    n = len(bits_bool)
    nwords = (n + 63) // 64
    out = np.zeros(nwords, dtype=np.uint64)
    idx = np.nonzero(bits_bool)[0]
    if len(idx):
        w = idx // 64
        off = idx % 64
        np.bitwise_or.at(out, w, (np.uint64(1) << off.astype(np.uint64)))
    return out

def popcount(arr):
    """arr: (..., nw) uint64 -> (...) popcounts summed over words."""
    if arr.ndim == 1:
        return int(np.unpackbits(arr.view(np.uint8)).sum())
    return np.unpackbits(arr.reshape(arr.shape[0], -1).view(np.uint8), axis=-1).reshape(arr.shape[0], -1).sum(-1).sum(-1).astype(np.int64)


class Synth:
    def __init__(self, nvars, care_mask, targets):
        """nvars: int; care_mask: (2^nvars,) bool; targets: (m, 2^nvars) bool."""
        self.n = nvars
        self.N = 1 << nvars
        self.nw = (self.N + 63) // 64
        self.care = _pack_le(care_mask)                      # (nw,)
        self.ncare = int(popcount(self.care))
        # literals: 2*nvars bitsets, x_i then ~x_i
        lits = []
        idx = np.arange(self.N)
        for i in range(nvars):
            bits = ((idx >> i) & 1).astype(bool)
            lits.append(_pack_le(bits))
            lits.append(_pack_le(~bits))
        self.pool = list(lits)                               # list of (nw,) uint64
        self.deg = [1] * (2 * nvars)                         # multiplicative degree
        # targets packed; polarity-normalized: flip sparse outputs to start at 1
        self.m = len(targets)
        self.tgt = []
        self.const1 = []
        for t in targets:
            tp = _pack_le(t)
            ones = int(popcount(tp & self.care))
            if ones > self.ncare - ones:
                self.const1.append(True)
                tp = tp ^ self.care  # complement on cares; don't-care bits irrelevant
            else:
                self.const1.append(False)
            self.tgt.append(tp)
        # residuals: bits (masked to care) where output still wrong
        # initial output = const (0 or 1): residual = target XOR const, on cares
        self.res = []
        for j in range(self.m):
            r = self.tgt[j] if not self.const1[j] else (self.tgt[j] ^ self.care)
            self.res.append(r & self.care)
        self.err = [int(popcount(r)) for r in self.res]
        self.assignments = [[] for _ in range(self.m)]       # term indices per output
        self.nodes = []                                      # (a, b) factor index pairs
        self.live_count = 0

    def term_err_delta(self, mbits, j):
        """error change if term mbits flipped into output j (negative = improvement)."""
        r = self.res[j]
        before = self.err[j]
        after = int(popcount((r ^ mbits) & self.care))
        return after - before

    def greedy(self, max_nodes=2000, verbose=True):
        """Greedy shared-monomial synthesis. Returns when no positive gain remains."""
        pool_arr = np.stack(self.pool)                       # (P, nw)
        step = 0
        while step < max_nodes:
            P = len(self.pool)
            best = None  # (gain, i, j)
            # evaluate all pairs i<j in chunks — vectorized
            idxs = np.triu_indices(P, k=1)
            # chunk over pairs to bound memory: process per-i rows
            gains = {}
            best_gain = 0
            best_pair = None
            best_flips = None
            for i in range(P):
                a = pool_arr[i]
                js = np.arange(i + 1, P)
                if len(js) == 0:
                    continue
                prods = pool_arr[js] & a                    # (len, nw)
                if prods.ndim == 1:
                    prods = prods[None, :]
                pc = prods & self.care
                cand_gain = np.zeros(len(js), dtype=np.int64)
                flips_per_out = []
                for o in range(self.m):
                    r = self.res[o]
                    inter = popcount(pc & r).astype(np.int64)   # bits where prod hits residual-error
                    pcp = popcount(pc).astype(np.int64)         # total care bits of prod
                    delta = np.atleast_1d(pcp - 2 * inter)      # error change when flipped in
                    pos = np.atleast_1d(delta < 0)
                    cand_gain += np.where(pos, -delta, np.zeros_like(delta)).astype(np.int64)
                    flips_per_out.append(pos)
                gi = int(cand_gain.argmax())
                if cand_gain[gi] > best_gain:
                    best_gain = int(cand_gain[gi])
                    best_pair = (i, i + 1 + gi)
                    best_flips = [o for o in range(self.m) if flips_per_out[o][gi]]
            if best_pair is None or best_gain <= 0:
                if verbose:
                    print(f"  stop at step {step}: no positive gain")
                break
            i, j = best_pair
            mbits = pool_arr[i] & pool_arr[j]
            new_idx = len(self.pool)
            self.pool.append(mbits)
            pool_arr = np.stack(self.pool)
            self.nodes.append((i, j))
            self.deg.append(self.deg[i] + self.deg[j])
            for o in best_flips:
                self.res[o] = (self.res[o] ^ mbits) & self.care
                self.err[o] = int(popcount(self.res[o]))
                self.assignments[o].append(new_idx)
            step += 1
            if verbose and step % 25 == 0:
                print(f"  step {step}: nodes={len(self.nodes)} total_err={sum(self.err)} last_gain={best_gain}")
        return self

    def node_count(self):
        return len(self.nodes)

    def report(self):
        print(f"nodes: {len(self.nodes)}, final total err: {sum(self.err)}, per-output err: {self.err}")


def batch_targets(table, k, J, brot=7, num_vectors=1219):
    """Build (care_mask, targets) for batch k delta functions.
    targets[o] over the full 2048-pattern space: bit = delta bit of output o at address a."""
    import sys, os
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from compiler import batch_delta
    delta = batch_delta(table, k, J)                          # (nvec, J) ints
    nvars = 11
    N = 1 << nvars
    care = np.zeros(N, dtype=bool)
    care[:num_vectors] = True
    outs = []
    for j in range(J):
        for bit in range(brot):
            t = np.zeros(N, dtype=bool)
            colbits = ((delta[:, j] >> bit) & 1).astype(bool)
            t[:num_vectors] = colbits
            outs.append(t)
    return care, np.array(outs)


if __name__ == "__main__":
    import time, sys, os
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from compiler import load_angle_table
    table = load_angle_table()
    care, targets = batch_targets(table, 0, 5)
    print(f"batch 0: {targets.shape[0]} output bits, care popcount {care.sum()}")
    t0 = time.time()
    s = Synth(11, care, targets)
    s.greedy(verbose=True)
    el = time.time() - t0
    s.report()
    print(f"elapsed {el:.0f}s — deployed circuit 0 uses 245 CCX")
