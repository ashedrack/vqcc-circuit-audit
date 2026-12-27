# Copyright 2026 Syed Asad Ali. Licensed under Apache-2.0. Credits: Syed Asad Ali, working with a team of AI agents (GPT-6 Astra Pro, Gemini 4 Argon, Fable 5.2, Mythos 5.2 and Opus 5.5), with Claude Science supporting the research.
"""Enumerate exact, order-preserving schedules of independent Givens batches and price their new transitions."""
from design import *
import functools
def main():
    safe_job();assert (DIR/"cache_prices.json").is_file()
    z=arrays(SAFE/"package40/submission.npz");ee=z["tree_edges"].reshape(15,5,2);W=z["angle_words"].astype(np.uint8).reshape(1220,15,5)
    count=[c["toffoli_per_call"] for c in json.loads(own(PKG/"manifest.json").read_text())["loaders"]]
    verts=[set(v.ravel().tolist()) for v in ee];deps=[sum(1<<j for j in range(i) if verts[i]&verts[j]) for i in range(15)]
    cap=3_000_000;full=(1<<15)-1;trans={};adj=lambda i,j:len(set([i,j]))==2 and abs(i-j)==1
    @functools.cache
    def countp(mask):
        if mask==full:return 1
        return sum(countp(mask|1<<i) for i,d in enumerate(deps) if not(mask>>i)&1 and d&~mask==0)
    @functools.cache
    def score(mask,last):
        if mask==full:return [(0,())]
        cand=[]
        for i,d in enumerate(deps):
            if (mask>>i)&1 or d&~mask:continue
            val=count[max(i,last)] if adj(last,i) else (260 if min(i,last)>=3 else 286)
            for s,ordr in score(mask|1<<i,i):cand.append((s+val,(i,)+ordr))
        return sorted(cand)[:20]
    best=score(1,0)
    # Enumerate legal boundary pairs without relying on the pricing estimates.
    q={(1,0)};edges=set()
    for depth in range(1,15):
        new=set()
        for mask,last in q:
            for i,d in enumerate(deps):
                if (mask>>i)&1 or d&~mask:continue
                edges.add(tuple(sorted((last,i))));new.add((mask|1<<i,i))
        q=new
    u=decoder(W.reshape(1220,75),ee.reshape(75,2),8);base=json.loads(own(HERE/"control_bound.json").read_text())
    tested=[]
    for v,sched in best:
        o=[0,*sched];out=decoder(W[:,o,:].reshape(1220,75),ee[o].reshape(75,2),8)
        assert np.array_equal(u,out)
        L=count[0]+v
        tested.append(dict(order=o,conditional_L=L,conditional_T=6662+2*L,Q=427,conditional_public_BE=294636928.59/(427*(6662+2*L)),all_vectors_bitwise_equal=True))
    save_json(DIR/"commuting_schedule_frontier.json",dict(label="[measured] exact DAG and source-vector identity; conditional L/T/Q for fresh edges are modelled from predeclared 185-pair/full-cache estimate",
       legal_schedules=countp(1),fresh_edges=[list(p) for p in sorted(edges) if not adj(*p)],deps=deps,
       unchanged_vector_certified_rank_floor_mHa=1000*base["full"]["ranks"]["352"]["lower"],top=tested,
       source_sha=sha(SAFE/"package40/submission.npz")))
    print("[measured] DAG",deps,"legal orders",countp(1),"novel feasible transitions",len([p for p in edges if not adj(*p)]),"exact source bound mHa",1000*base["full"]["ranks"]["352"]["lower"],"[modelled] best",tested[:2],flush=True)
if __name__=="__main__":main()
