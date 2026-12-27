"""Finer-resolution dirty map over selected op ranges."""
import io, sys
import numpy as np
import kickmix as km
sys.path.insert(0, 'tools'); sys.path.insert(0, 'data/verifiers')
from invsqrt.verify_submission_invsqrt import ProblemSpecInvSqrt, N_P, to_bits
from quick_invsqrt import sample_xs

circ = km.Circuit.from_file('work33/deployed/invsqrt.kmb')
buf = io.StringIO(); circ.to_file(buf, format='kmx')
lines = buf.getvalue().splitlines()
hdr, ops = lines[:23], lines[23:]
n = len(ops)
# 284 chunks of ~125 ops
NC = 284
bounds = [round(i*n/NC) for i in range(NC+1)]
chunks = [km.Circuit.from_file(io.StringIO('\n'.join(hdr+ops[bounds[i]:bounds[i+1]])), format='kmx') for i in range(NC)]
spec = ProblemSpecInvSqrt.for_n_p(N_P)
xs = sample_xs(spec.max_x, 4096, seed=1)
B = 256
xs = np.concatenate([xs, np.ones((-len(xs)) % B, dtype=np.uint64)])
nq = 36
dirty = np.zeros((nq, NC+1), dtype=bool)
touched = np.zeros((nq, NC), dtype=bool)
# static touched map from ops
for i,o in enumerate(ops):
    import re
    for m in re.finditer(r'q(\d+)', o):
        touched[int(m.group(1)), i*NC//n] = True
sim = km.Simulator(batch_size=B, counting_operations=False, seed=0)
qs = [km.q(i) for i in range(nq)]
xq = [km.q(i) for i in range(22)]
for s in range(0, len(xs), B):
    bx = xs[s:s+B]
    sim.clear_for_shot()
    sim.write_across_shots(xq, to_bits(bx, spec.width))
    for i,ch in enumerate(chunks):
        sim.do(ch)
        vals = sim.read_across_shots(qs)
        dirty[:, i+1] |= np.asarray(vals).any(axis=1)
    if s % (B*4) == 0: print(f'batch {s//B}', flush=True)
np.save('work33/inv_dirty_fine.npy', dirty)
np.save('work33/inv_touched_fine.npy', touched)
np.save('work33/inv_bounds_fine.npy', np.array(bounds))
cnt = dirty.sum(axis=0)
print('live counts per boundary:', cnt.tolist())
# a wire is "hostable" in block i if untouched in block AND clean at boundary i
for i in range(NC):
    if dirty[:,i].sum()>=35 or dirty[:,i+1].sum()>=35:
        hostable = [q for q in range(nq) if (not touched[q,i]) and (not dirty[q,i])]
        if hostable:
            print(f'block {i} ({bounds[i]}-{bounds[i+1]}): peak-adjacent, hostable={hostable}')
