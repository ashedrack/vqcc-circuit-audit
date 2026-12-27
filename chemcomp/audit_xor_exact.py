"""Exact ANGLE oracle certificate for address-only CCX/CX/X/HMR/Z/CZ circuits.

For each valid address, represent a wire as a truth-table constant plus a fixed
linear combination of arbitrary incoming word bits. CCX controls must be
independent of those incoming bits. Track each HMR outcome's phase correction
as a GF(2) polynomial in the arbitrary incoming bits, with coefficients packed
across every valid address. Verify output = input XOR prescribed delta,
selection unchanged, workspace zero, and every phase polynomial identically
zero. Unsupported operations or nonlinear target dependence fail closed.

This is a sufficient structural certificate for the supported gate set; it is
not a replacement for the competition's official verifier.
"""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import re
import numpy as np
import kickmix as km


def bit_indices(x):
    while x:
        z = x & -x
        yield z.bit_length() - 1
        x ^= z


def pack(v):
    return int.from_bytes(np.packbits(np.asarray(v, dtype=np.uint8), bitorder='little').tobytes(), 'little')


def toggle(poly, mask, val):
    if val:
        poly[mask] = poly.get(mask, 0) ^ val
        if not poly[mask]:
            del poly[mask]


def linear(poly, av, am, one):
    toggle(poly, 0, av)
    for i in bit_indices(am):
        toggle(poly, 1 << i, one)


def quad(poly, av, am, bv, bm, one):
    toggle(poly, 0, av & bv)
    for i in bit_indices(am):
        toggle(poly, 1 << i, bv)
    for j in bit_indices(bm):
        toggle(poly, 1 << j, av)
    for i in bit_indices(am):
        for j in bit_indices(bm):
            toggle(poly, (1 << i) | (1 << j), one)


def audit(circuit, delta_words):
    delta_words = np.asarray(delta_words, dtype=np.int64)
    n, J = delta_words.shape
    regs = circuit.register_data
    names = ['selection', *[f'word_{i}' for i in range(J)]]
    if set(regs) != set(names):
        raise ValueError('unexpected register schema')
    selection = [q.id for q in regs['selection']]
    words = [[q.id for q in regs[f'word_{i}']] for i in range(J)]
    brot = len(words[0]); flat = [q for r in words for q in r]
    if len(selection) != (n-1).bit_length() or any(len(r) != brot for r in words):
        raise ValueError('register width mismatch')
    public = selection + flat
    if len(set(public)) != len(public) or circuit.num_qubits > 128:
        raise ValueError('overlap or width exceeds 128')
    ones = (1 << n) - 1
    addresses = np.arange(n, dtype=np.int64)
    val = [0] * circuit.num_qubits
    atom = [0] * circuit.num_qubits
    for j, q in enumerate(selection):
        val[q] = pack((addresses >> j) & 1)
    for j, q in enumerate(flat):
        atom[q] = 1 << j
    phase = {None: {}}
    active_bits = {}
    hmr = 0; ccx = 0
    for ln, text in enumerate(str(circuit).splitlines(), 1):
        a = text.split()
        if not a or a[0] in ('REGISTER', 'APPEND_TO_REGISTER', 'INFO_TAG'):
            continue
        op = a[0]
        qs = [int(t[1:]) for t in a[1:] if re.fullmatch(r'q\d+', t)]
        bs = [int(t[1:]) for t in a[1:] if re.fullmatch(r'b\d+', t)]
        conditional = 'if' in a
        if op in ('X','CX','CCX','HMR','SWAP') and conditional:
            raise ValueError(f'conditional value operation unsupported at line {ln}')
        if op == 'X' and len(qs) == 1:
            val[qs[0]] ^= ones
        elif op == 'CX' and len(qs) == 2:
            s,t = qs; val[t] ^= val[s]; atom[t] ^= atom[s]
        elif op == 'SWAP' and len(qs) == 2:
            s,t = qs; val[s],val[t] = val[t],val[s]; atom[s],atom[t] = atom[t],atom[s]
        elif op == 'CCX' and len(qs) == 3:
            s,t,d = qs
            if atom[s] or atom[t]:
                raise ValueError(f'CCX has arbitrary-word dependence at line {ln}')
            val[d] ^= val[s] & val[t]; ccx += 1
        elif op == 'HMR' and len(qs) == 1 and len(bs) == 1:
            q = qs[0]; outcome = hmr; hmr += 1
            active_bits[bs[0]] = outcome
            phase[outcome] = {}
            linear(phase[outcome], val[q], atom[q], ones)
            val[q] = 0; atom[q] = 0
        elif op == 'R' and len(qs) == 1:
            q = qs[0]
            if val[q] or atom[q]:
                raise ValueError(f'R discards nonzero data at line {ln}')
        elif op in ('Z','CZ') and len(qs) == (1 if op == 'Z' else 2):
            if conditional:
                if len(bs) != 1 or bs[0] not in active_bits:
                    raise ValueError(f'unknown measurement condition at line {ln}')
                outcome = active_bits[bs[0]]
            else:
                outcome = None
            if op == 'Z':
                q = qs[0]; linear(phase[outcome], val[q], atom[q], ones)
            else:
                q,z = qs; quad(phase[outcome], val[q], atom[q], val[z], atom[z], ones)
        else:
            raise ValueError(f'unsupported instruction at line {ln}: {op}')
    for j,q in enumerate(selection):
        if val[q] != pack((addresses>>j)&1) or atom[q]:
            raise ValueError(f'selection bit {j} not restored')
    for j,q in enumerate(flat):
        if atom[q] != 1<<j or val[q] != pack((delta_words[:,j//brot]>>(j%brot))&1):
            raise ValueError(f'word bit {j} does not implement exact XOR')
    for q in set(range(circuit.num_qubits))-set(public):
        if val[q] or atom[q]:
            raise ValueError(f'workspace q{q} not zero')
    bad_phase = [(m, len(poly)) for m,poly in phase.items() if poly]
    if bad_phase:
        raise ValueError(f'nonzero phase polynomial: {bad_phase[:5]}')
    if ccx != circuit.operation_statistics().num_toffoli_like:
        raise ValueError('static Toffoli count differs from the certified CCX count')
    return {'status':'PASS','valid_addresses':n,'arbitrary_word_bits':len(flat),
            'word_states_per_address':str(1<<len(flat)), 'measurement_variables':hmr,
            'ccx':ccx,'qubits':circuit.num_qubits,'num_ops':len(circuit)}


def get_delta(table,k,J):
    n,cols = table.shape
    cur=np.zeros((n,J),dtype=np.int64); prev=np.zeros_like(cur)
    s=table[:,k*J:(k+1)*J];cur[:,:s.shape[1]]=s
    if k:
        s=table[:,(k-1)*J:k*J];prev[:,:s.shape[1]]=s
    return cur^prev


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('directory');ap.add_argument('table');ap.add_argument('--batch',type=int)
    ap.add_argument('--out',required=True);args=ap.parse_args()
    d=Path(args.directory);table=np.load(args.table,allow_pickle=False)
    files=sorted(d.glob('angle_k_*.kmb'),key=lambda p:int(p.stem.split('_')[-1]))
    if not files: raise SystemExit('no circuits')
    rows=[]
    for f in files:
        k=int(f.stem.split('_')[-1]);
        if args.batch is not None and k!=args.batch:continue
        c=km.Circuit.from_file(str(f),format='kmb');J=sum(x.startswith('word_') for x in c.register_data)
        try:r=audit(c,get_delta(table,k,J))
        except ValueError as ex:r={'status':'FAIL','reason':str(ex)}
        r.update(batch=k,sha256=hashlib.sha256(f.read_bytes()).hexdigest());rows.append(r);print(json.dumps(r),flush=True)
    if not rows: raise SystemExit('no matched batch')
    status='PASS' if all(r['status']=='PASS' for r in rows) else 'FAIL'
    Path(args.out).write_text(json.dumps({'status':status,'batches':rows},indent=2)+'\n')
    raise SystemExit(0 if status=='PASS' else 1)

if __name__=='__main__': main()
