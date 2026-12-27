"""Don't-care completion optimizer: coordinate descent minimizing total ANF weight.

Each DC cell x affects ANF coefficients of monomials m ⊇ bits(x) (in monomial
lattice). Flipping x toggles those coefficients; choose flips reducing total
weight across all 35 outputs. Iterate sweeps to convergence.
"""
import numpy as np

NVAR = 11
NMONO = 1 << NVAR

def mobius_anf(tt):
    a = tt.copy().astype(np.uint8)
    for i in range(NVAR):
        step = 1 << i
        for base in range(0, NMONO, step * 2):
            a[base + step: base + 2 * step] ^= a[base: base + step]
    return a

def mobius_inv(anf):
    return mobius_anf(anf)  # transform is self-inverse over GF(2)

# precompute for each cell x the list of monomials m ⊇ bits(x)
CELL2MONO = []
for x in range(NMONO):
    affected = [m for m in range(NMONO) if (m & x) == x]
    CELL2MONO.append(np.array(affected, dtype=np.int32))

def completion_descent(targets_bits, ncare=1219, max_sweeps=60, verbose=True, seed=0):
    """targets_bits: (m, ncare) uint8 on care cells.
    Returns (m, 2048) completed truth tables minimizing sum ANF weight."""
    m_count = targets_bits.shape[0]
    # random initial completion instead of zeros (breaks symmetry; restarts help)
    rng = np.random.RandomState(seed)
    full = np.zeros((m_count, NMONO), dtype=np.uint8)
    full[:, :ncare] = targets_bits
    dc_cells = np.arange(ncare, NMONO)
    full[:, ncare:] = rng.randint(0, 2, size=(m_count, NMONO - ncare), dtype=np.uint8)
    anf = np.array([mobius_anf(t) for t in full])
    def total_weight():
        return int(anf.sum())
    w = total_weight()
    if verbose: print(f"  initial total ANF weight: {w}")
    # precompute affected-monomial bitmasks as arrays for vectorized scoring
    aff_lists = [CELL2MONO[x] for x in dc_cells]
    for sweep in range(max_sweeps):
        improved = 0
        # order cells by descending free-degree (cells with few set bits affect few monomials)
        for ci, x in enumerate(dc_cells):
            monos = aff_lists[ci]
            cols = anf[:, monos]                       # (35, len) current coeffs
            delta = (1 - 2 * cols).sum()               # +1 per 0->1, -1 per 1->0 if flipped
            # flipping helps if delta < 0 (more 1->0 than 0->1)
            if delta < 0:
                full[:, x] ^= 1
                anf[:, monos] ^= 1
                improved += -delta
        w2 = total_weight()
        if verbose and (sweep % 10 == 0 or sweep == max_sweeps - 1):
            print(f"  sweep {sweep}: weight {w2} (improved {improved})")
        if improved == 0:
            if verbose: print(f"  converged at sweep {sweep}, final weight {w2}")
            break
    return full, anf

if __name__ == "__main__":
    import sys, os, time
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from compiler import load_angle_table, batch_delta
    table = load_angle_table()
    delta = batch_delta(table, 0, 5)
    outs = []
    for j in range(5):
        for bit in range(7):
            outs.append(((delta[:, j] >> bit) & 1).astype(np.uint8))
    T = np.array(outs)  # (35, 1219)
    t0 = time.time()
    full, anf = completion_descent(T, max_sweeps=100)
    weights = anf.sum(axis=1)
    print(f"elapsed {time.time()-t0:.0f}s | final per-output monomials: mean {weights.mean():.0f} "
          f"min {weights.min()} max {weights.max()} | total {weights.sum()} (exact-spec was 35,830)")
    np.save("chemcomp/batch0_completion.npy", full)
    np.save("chemcomp/batch0_anf_opt.npy", anf)
