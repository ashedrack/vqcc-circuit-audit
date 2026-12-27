# Copyright 2026 Syed Asad Ali. Apache-2.0. Credits: Opus and Astra.
"""Own from-saturation cut search that permits dropping coordinate relations.

Unlike the inherited planner, this does not assume all per-coordinate output
relations must be respected by every product. Scores use sparse enumeration,
so the full 31-dimensional annihilator does not allocate 2**31 counters.
"""
import sys, json, time, random, argparse
from pathlib import Path
from collections import Counter
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'scripts'))
from planner import (BlockPlan, basis, reduce, proj, candidates, alternating_field,
                     gf_rank, complete_words, cross_tensor, physical_cuts,
                     solve_padding, padded_words, NDIM, NOUT)
from lowbasis import inverse15, transform_target, to_physical

PARTS = [[3*i+j for j in range(3)] for i in range(5)]

def span(vs):
    a = np.zeros(1, dtype=np.uint32)
    for v in vs:
        a = np.concatenate([a, a ^ np.uint32(v)])
    return a

def sparse_scores(bp, R, b):
    cuts = [bp.F[i] + R[i] for i in range(5)]
    chunks = []
    for l in range(1, 8):
        p = [proj(r,l) for r in R[b]]
        forced = [proj(f,l) for f in bp.F[b]]
        for b2 in range(5):
            if b2 == b: continue
            for l2 in range(1,8):
                base = basis(forced + [proj(c,l2) for c in cuts[b2]])
                pb = [reduce(v,base) for v in p]
                rows = [sum(1 << i for i,v in enumerate(pb) if v >> j & 1)
                        for j in range(NOUT)]
                rb = list(basis(rows).values())
                # With these data rank is <=17. Guard accidental future input expansion.
                if len(rb) > 20:
                    raise MemoryError(('sparse score rowspace unexpectedly large', len(rb)))
                chunks.append(span(rb)[1:])
    vals, counts = np.unique(np.concatenate(chunks), return_counts=True)
    return vals, counts

def drop(Ri, y):
    p = (y & -y).bit_length()-1
    return [Ri[i] ^ (Ri[p] if y >> i & 1 else 0)
            for i in range(len(Ri)) if i != p]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--k', type=int, default=9)
    ap.add_argument('--seed', type=int, default=773)
    ap.add_argument('--per-block', type=int, default=8)
    ap.add_argument('--max-drops', type=int, default=10)
    ap.add_argument('--forced', action='store_true')
    ap.add_argument('--basis-file', type=Path)
    ap.add_argument('--tag', default='unforced')
    args=ap.parse_args()
    out=Path(__file__).resolve().parent / args.tag
    out.mkdir(exist_ok=True)
    C=ROOT/'baseline_C'
    W=np.load(C/'submission.npz')['angle_words']
    target=cross_tensor(complete_words(W),args.k)
    old=json.loads((C/f'plans/angle_k_{args.k}.json').read_text())
    dual=old['explicit_certificate']['low_basis_dual_rows']
    if args.basis_file:
        dual=json.loads(args.basis_file.read_text())['rows']
    B=inverse15(dual)
    tt=transform_target(target,B)
    bp=BlockPlan(tt,PARTS,[],per_coord=args.forced,hmax=76)
    R=[list(q) for q in bp.Q]
    rng=random.Random(args.seed)
    def evaluate(R):
        cs=[bp.F[i]+R[i] for i in range(5)]
        ps,_=candidates({'parts':PARTS,'cuts':cs},cs)
        d=NDIM-sum(map(len,cs))
        sp=len(basis([v for p in ps for v in p[:2]]))
        # Sampling rank is a lower-bound witness, never an impossibility claim.
        rk=gf_rank(alternating_field(ps,rng))
        return d,sp,rk
    start=time.time()
    records=[]
    for step in range(args.max_drops+1):
        d,sp,rk=evaluate(R)
        cs=[bp.F[i]+R[i] for i in range(5)]
        row={'step':step,'sum_cuts':NDIM-d,'d':d,'span':sp,'rank':rk,
             'seconds':time.time()-start,'block_dimensions':list(map(len,cs))}
        records.append(row);print(json.dumps(row),flush=True)
        state={'k':args.k,'parts':PARTS,'cuts':cs,'rows':dual,'B':B,
               'metrics':row,'forced':args.forced}
        (out/f'state_{NDIM-d}.json').write_text(json.dumps(state,indent=1)+'\n')
        (out/'progress.json').write_text(json.dumps(records,indent=1)+'\n')
        if d%2==0 and rk==d:
            phys=physical_cuts(PARTS,cs,Binv=dual)
            F=solve_padding(phys,target[76])
            print('PERFECT',d//2,'padding',F is not None,flush=True)
            if F is not None:
                state['padding_F']=F
                (out/'perfect.json').write_text(json.dumps(state,indent=1)+'\n')
                break
        if step==args.max_drops: break
        pool=[]
        for b in range(5):
            vals,scores=sparse_scores(bp,R,b)
            top=np.argsort(-scores,kind='stable')[:args.per_block]
            pool.extend((int(scores[j]),b,int(vals[j])) for j in top)
            print('scored',step,b,'max',int(scores.max()),'candidates',len(vals),flush=True)
        best=None
        for sc,b,y in pool:
            Rn=[list(x) for x in R]; Rn[b]=drop(R[b],y)
            dn,sn,rn=evaluate(Rn)
            score=(rn,sn,sc)
            if best is None or score>best[0]:best=(score,Rn,b,y)
        print('selected',best[0],best[2],best[3],flush=True)
        R=best[1]

if __name__=='__main__':main()
