# Copyright 2026 Syed Asad Ali. Licensed under Apache-2.0. Credits: Syed Asad Ali, working with a team of AI agents (GPT-6 Astra Pro, Gemini 4 Argon, Fable 5.2, Mythos 5.2 and Opus 5.5), with Claude Science supporting the research.
"""Search for a paired smaller product space whose syndromes reside on very few light blocks."""
from sector_search import *
import itertools
def packmask(v):
    return int.from_bytes(np.packbits(v,bitorder="little").tobytes(),"little")
def main():
    safe_job();ap=argparse.ArgumentParser()
    ap.add_argument("k",type=int);ap.add_argument("save",type=int);ap.add_argument("--light",type=int,default=30)
    ap.add_argument("--blocks",type=int,default=4);ap.add_argument("--trials",type=int,default=350);ap.add_argument("--seed",type=int,default=1);ap.add_argument("--limit",type=int,default=3)
    a=ap.parse_args();k=a.k;assert (DIR/"prices.json").is_file()
    raw=arrays(PKG/"submission.npz")["angle_words"].astype(np.uint8);order=observe(k,raw);light=order[-a.light:]
    st,B,fs,fn,loc=local_factors(k);rng=random.Random(334303*a.seed+k)
    base=[nullspace(vec,105) for vec in fs]
    FF=[coordinate_basis(v) for v in fn]
    TT=[coordinate_basis([packmask(x) for x in uint_matrix(vec,105).T]) for vec in fs]
    root=dict(k=k,parts=[list(range(3*i,3*i+3)) for i in range(5)])
    ds=2*len(st["explicit_products"]);goal=ds-2*a.save
    caches=[{} for _ in base]
    def cut(i,target):
        if target not in caches[i]:
            try:q=coordinates(coordinates(target,FF[i]),TT[i])
            except ValueError:q=0
            if q:q=reduce(q,basis(base[i]))
            caches[i][target]=q
        return caches[i][target]
    print("[measured] single-block compressible syndromes among light blocks",[[h for h in reversed(light) if cut(i,1<<h)] for i in range(5)],flush=True)
    hits=[];high=0;rbest=0;skips=0;seen=set()
    rng2=np.random.default_rng(9490+a.seed);p=np.linspace(.6,1.5,a.light);p/=sum(p)
    for it in range(a.trials):
        S=list(map(int,rng2.choice(light,size=a.blocks,replace=False,p=p)))
        vals=[sum((1<<S[j]) for j in bits(m)) for m in range(1,1<<len(S))]
        cand=[[(v,cut(i,v)) for v in vals if cut(i,v)] for i in range(5)]
        parts=list(range(5));rng.shuffle(parts)
        if it%5<2:parts=parts[:1]
        elif it%5<4:parts=parts[:2]
        else:parts=parts[:4]
        options=[(i,v,q) for i in parts for v,q in cand[i]];rng.shuffle(options)
        added=[[] for b in base];hmap=[[] for b in base];n=0
        for i,v,q in options:
            if not reduce(q,basis([*base[i],*added[i]])):continue
            if not potential([*base[i],*added[i],q]):continue
            added[i].append(q);hmap[i].append(v);n+=1
            if n==2*a.save:break
        if n!=2*a.save:skips+=1;continue
        key=tuple(tuple(sorted(ex)) for ex in added)
        if key in seen:continue
        seen.add(key);cuts=[b+x for b,x in zip(base,added)];pp,hist=candidates(root,cuts)
        span=len(basis(x for p0 in pp for x in p0[:2]));high=max(high,span)
        if span!=goal:continue
        rank=rank_pairs(pp,rng);rbest=max(rbest,rank)
        if rank!=goal:continue
        ht=0
        for vs in hmap:
            for y in vs:ht|=y
        dest=DIR/f"sp{k}d{a.save}l{a.light}b{a.blocks}s{a.seed}i{it}.json"
        hd=[h for h in order if not (ht>>h)&1]
        save_json(dest,dict(label="[measured] proper independently pairable product subspace preserving every protected high block",k=k,save=a.save,heavy=hd,B=B,parts=root["parts"],dim=goal,base=base,
                  hits=[dict(cuts=cuts,added=added,attempt=it)],max_span=span,probe_rank=rank,unprotected=list(bits(ht))))
        hits.append(dest.name);print("[measured] law",dest.name,"isolated light blocks",list(bits(ht)),flush=True)
        if len(hits)>=a.limit:break
    print("[measured] final",k,"save",a.save,"sampled",it+1,"complete candidate spaces",len(seen),"incomplete local spans",skips,"best pair column span",high,"best alternating rank",rbest,"hits",hits,flush=True)
if __name__=="__main__":main()
