"""Map which wires can be nonzero at each ~1k-op boundary, for sampled x inputs.
Writes dirty[q, chunk] -> work33/inv_dirty.npy
"""
import io, sys, math
import numpy as np
import kickmix as km
sys.path.insert(0, 'tools')
sys.path.insert(0, 'data/verifiers')
from invsqrt.verify_submission_invsqrt import ProblemSpecInvSqrt, N_P, to_bits
from quick_invsqrt import sample_xs

PATH = sys.argv[1] if len(sys.argv) > 1 else 'work33/deployed/invsqrt.kmb'
N_X = int(sys.argv[2]) if len(sys.argv) > 2 else 6144
NC = 36

circ = km.Circuit.from_file(PATH)
buf = io.StringIO(); circ.to_file(buf, format='kmx')
lines = buf.getvalue().splitlines()
hdr = lines[:23]
ops = lines[23:]
n = len(ops)
bounds = [round(i*n/NC) for i in range(NC+1)]
chunks = []
for i in range(NC):
    txt = '\n'.join(hdr + ops[bounds[i]:bounds[i+1]])
    chunks.append(km.Circuit.from_file(io.StringIO(txt), format='kmx'))
print(f'{n} ops in {NC} chunks', flush=True)

spec = ProblemSpecInvSqrt.for_n_p(N_P)
xs = sample_xs(spec.max_x, N_X, seed=1)
nq = circ.num_qubits
B = 256
xs = np.concatenate([xs, np.ones((-len(xs)) % B, dtype=np.uint64)])
dirty = np.zeros((nq, NC+1), dtype=bool)
sim = km.Simulator(batch_size=B, counting_operations=False, seed=0)
qs = [km.q(i) for i in range(nq)]
xq = [km.q(i) for i in range(22)]
for s in range(0, len(xs), B):
    bx = xs[s:s+B]
    sim.clear_for_shot()
    bits = to_bits(bx, spec.width)
    sim.write_across_shots(xq, bits)
    for i,ch in enumerate(chunks):
        sim.do(ch)
        vals = sim.read_across_shots(qs)
        dirty[:, i+1] |= np.asarray(vals).any(axis=1)
    if s % (B*8) == 0: print(f'batch {s//B}: done', flush=True)
np.save('work33/inv_dirty.npy', dirty)
np.save('work33/inv_bounds.npy', np.array(bounds))
for q in range(nq):
    print(f"q{q}: {''.join('1' if v else '0' for v in dirty[q])}")
