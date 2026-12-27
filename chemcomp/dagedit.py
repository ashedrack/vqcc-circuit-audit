"""Measure algebraic slack in the deployed product networks.

For each circuit: reconstruct every product node's Boolean vector over the
care cells (addresses 0..1218), the output mixing, and test:
  1. GF(2) rank of the product basis — linear dependencies = slack
  2. minimal subset of their products still spanning all 35 outputs
  3. whether outputs can be re-expressed with fewer products
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "chemcomp"))
import numpy as np
import json
from chemcomp.decompile import decompile
from chemcomp.gf2fast import pack_rows, rref, rank as gf2rank

C = 1219
NW = (C + 63) // 64

def affine_eval(atoms, const, C=C):
    """Evaluate an affine literal combination over care addresses.
    atoms: set like {'x3','x7'} (+ possibly word atoms which we treat as symbolic-free inputs)."""
    addr = np.arange(C, dtype=np.int64)
    v = np.zeros(C, dtype=np.uint8)
    for a in atoms:
        if a.startswith("x"):
            i = int(a[1:])
            v ^= ((addr >> i) & 1).astype(np.uint8)
        # word atoms: previous-batch bits — for deployed circuits these are data;
        # treat them via the actual table values (batch k-1) — handled by caller passing extra
    if const:
        v ^= 1
    return v

def node_vectors(k, verbose=True):
    """Reconstruct Boolean truth vectors of every product node over care cells,
    tracking word-atom dependencies through the actual previous-batch table values."""
    stats, nodes, outputs = decompile(k)
    from compiler import load_angle_table
    table = load_angle_table()
    J = 5
    # previous-batch word values per address: batch k-1 columns; circuit 0 -> zeros
    ncol = table.shape[1]
    def batch(kk):
        c0, c1 = J * kk, min(J * kk + J, ncol)
        bt = table[:, c0:c1]
        if bt.shape[1] < J:
            bt = np.concatenate([bt, np.zeros((bt.shape[0], J - bt.shape[1]), dtype=np.int64)], axis=1)
        return bt
    prev = batch(k - 1) if k > 0 else np.zeros((table.shape[0], J), dtype=np.int64)

    addr = np.arange(C, dtype=np.int64)
    lit_cache = {}
    def lit(name):
        if name in lit_cache: return lit_cache[name]
        if name.startswith("x"):
            i = int(name[1:])
            v = ((addr >> i) & 1).astype(np.uint8)
        elif name.startswith("w"):
            widx, bit = int(name[1]), int(name[3])
            v = ((prev[:, widx] >> bit) & 1).astype(np.uint8)
        else:
            raise ValueError(name)
        lit_cache[name] = v
        return v

    def eval_expr(ek, vectors):
        const, atoms, ns = ek
        v = np.full(C, const, dtype=np.uint8) if const else np.zeros(C, dtype=np.uint8)
        for a in atoms:
            v ^= lit(a)
        for n in ns:
            v ^= vectors[n]
        return v

    vectors = []
    for ka, kb in nodes:
        va = eval_expr(ka, vectors)
        vb = eval_expr(kb, vectors)
        vectors.append((va & vb).astype(np.uint8))
    # output vectors: XOR of node vectors + literals (+ previous word value)
    out_vecs = []
    for q in range(11, 46):
        e = outputs[q]
        const, atoms, ns = e.key()
        v = np.full(C, const, dtype=np.uint8) if const else np.zeros(C, dtype=np.uint8)
        for a in atoms:
            v ^= lit(a)
        for n in ns:
            v ^= vectors[n]
        out_vecs.append(v)
    return nodes, vectors, out_vecs, stats

def analyze(k):
    nodes, vectors, out_vecs, stats = node_vectors(k)
    P = pack_rows(np.array(vectors, dtype=np.uint8))
    O = pack_rows(np.array(out_vecs, dtype=np.uint8))
    rP = gf2rank(P)
    rPO = gf2rank(np.vstack([P, O]))
    # minimal subset: greedy removal — try dropping products whose removal keeps outputs spanned
    keep = list(range(len(vectors)))
    def spans(idx):
        if not idx:
            base = np.zeros((0, P.shape[1]), dtype=np.uint64)
            r0 = 0
        else:
            base = P[idx]
            r0 = gf2rank(base)
        return gf2rank(np.vstack([base, O])) == r0 if len(idx) else gf2rank(O) == 0
    # check full set spans first
    full_ok = spans(keep)
    # greedy elimination pass (cheap version: single pass, remove when possible)
    improved = keep[:]
    for n in keep:
        if len(improved) <= 1: break
        trial = [x for x in improved if x != n]
        # quick rank precheck: rank of trial products + outputs == rank of trial products
        base = P[trial]
        if gf2rank(np.vstack([base, O])) == gf2rank(base):
            improved = trial
    return {
        "circuit": k,
        "nodes": len(nodes),
        "product_rank": rP,
        "rank_with_outputs": rPO,
        "full_spans_outputs": bool(full_ok),
        "min_subset_greedy": len(improved),
        "removable": len(nodes) - len(improved),
    }

if __name__ == "__main__":
    res = analyze(0)
    print(json.dumps(res, indent=1))
