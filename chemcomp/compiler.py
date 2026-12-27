"""ANGLE_k loader compiler — v0 baseline: manual unary iteration over exactly
the used addresses, XOR-copy outputs, in-circuit uncompute.

Contract (scoreinfra/circuits.py):
  - registers: 'selection' (11 qubits for 1219 vectors), 'word_0'..'word_{J-1}'
    (brot qubits each)
  - circuit k must leave batch k of row a's 75 angles in the word registers
  - reapplication must clear them (self-inverse construction)
  - workspace back to |0>, selection unchanged, no phase flips, no Z_POW
"""
import os
import numpy as np
import kickmix as km

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def load_angle_table(path=None):
    path = path or os.path.join(ROOT, "work33", "recovered_words.npy")
    return np.load(path).astype(np.int64)


def batch_delta(table, k, J):
    """XOR-delta circuit k must apply: batch_k XOR batch_{k-1} (batch_-1 = 0),
    zero-padded to full width J."""
    ncol = table.shape[1]
    def batch(kk):
        c0, c1 = J * kk, min(J * kk + J, ncol)
        bt = table[:, c0:c1]
        if bt.shape[1] < J:
            bt = np.concatenate([bt, np.zeros((bt.shape[0], J - bt.shape[1]), dtype=np.int64)], axis=1)
        return bt
    cur = batch(k)
    prev = batch(k - 1) if k > 0 else np.zeros_like(cur)
    return cur ^ prev


def compile_loader_v0(table, k, J=5, brot=7, nsel=11, num_vectors=1219):
    """Compile batch k of the table as a unary-iteration QROM over XOR-deltas.

    table: (num_vectors, 75) int — batch k covers columns J*k .. J*k+J-1.
    Returns a km.Circuit.
    """
    builder = km.CircuitBuilder()
    sel = builder.create_quantum_register(nsel, "selection")
    words = [builder.create_quantum_register(brot, f"word_{j}") for j in range(J)]

    batch = batch_delta(table, k, J)

    with builder.unary_iteration(sel) as cursor:
        for a in range(num_vectors):
            cursor.move_to(a)
            match = cursor.match_qubit
            row = batch[a]
            for j in range(J):
                v = int(row[j])
                if v == 0:
                    continue
                for bit in range(brot):
                    if (v >> bit) & 1:
                        builder.cx([match], words[j][bit])
    return builder.finish_circuit()


def compile_family_v0(table, J=5, brot=7, nsel=11, num_vectors=1219, out_dir=None):
    """Compile all ceil(75/J) batch circuits. Returns list of circuits (+writes kmb)."""
    ncirc = int(np.ceil(table.shape[1] / J))
    circuits = []
    for k in range(ncirc):
        c = compile_loader_v0(table, k, J=J, brot=brot, nsel=nsel, num_vectors=num_vectors)
        circuits.append(c)
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)
            c.to_file(os.path.join(out_dir, f"angle_k_{k}.kmb"), format="kmb")
    return circuits


if __name__ == "__main__":
    import sys, time
    sys.path.insert(0, os.path.join(ROOT, "chemcomp"))
    from harness import score_loaders, projected_gm

    table = load_angle_table()
    print(f"table {table.shape}, compiling v0 family J=5 …")
    t0 = time.time()
    circuits = compile_family_v0(table, J=5)
    print(f"compiled 15 circuits in {time.time()-t0:.0f}s")
    static = [c.operation_statistics().num_toffoli_like for c in circuits]
    print("static toffoli per circuit:", static, "total", sum(static))

    r, b, cnum = 9, 127, 45
    shapes = (76, r, b, cnum)
    lam = 46.861527858019585
    res = score_loaders(circuits, shapes, lam, shots_per_address=4)
    gm, parts = projected_gm(res["score"])
    print(f"projected GM: {gm:.2f}")
