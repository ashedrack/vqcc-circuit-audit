# Copyright 2026 Syed Asad Ali. Licensed under Apache-2.0. Credits: Syed Asad Ali, working with a team of AI agents (GPT-6 Astra Pro, Gemini 4 Argon, Fable 5.2, Mythos 5.2 and Opus 5.5), with Claude Science supporting the research.
"""Discover adjacent reduced product spaces admitting exactly the same isolated high-block support."""
from sparse_law import *
def key(k,h,i,j):return f"pairlaw{k}h{h}c{i}x{j}"
def blocks_info(k):
    st,B,fs,fn,loc=local_factors(k);base=[nullspace(x,105) for x in fs];F=[coordinate_basis(v) for v in fn]
    T=[coordinate_basis([packmask(x) for x in uint_matrix(v,105).T]) for v in fs]
    # A high histogram of helper truth functions can have a kernel in a larger sector. Every element
    # here gives a different covector having exactly the same response on the actual data.
    rr=[]
    for vals in fn:
        rows=uint_matrix(vals,77).T
        rr.append(nullspace([packmask(v) for v in rows],len(vals)))
    return st,B,base,F,T,rr
def find(k,h,info,rng,limit,attempts):
    st,B,base,F,T,rr=info;al=int(st["high_cache_plan"]["alpha"]);assert (al>>h)&1==0
    pairs=2*len(st["explicit_products"]);dim=pairs-2;part=[list(range(3*i,3*i+3)) for i in range(5)]
    options=[]
    for j in range(5):
        try:v=coordinates(1<<h,F[j])
        except ValueError:continue
        masks=[0]+[1<<m for m in range(min(len(rr[j]),7))]
        if len(rr[j]):masks+=[rng.randrange(1,1<<len(rr[j])) for _ in range(min(9,2**len(rr[j])-1))]
        qset=set()
        for m in masks:
            co=v^xorcols(rr[j],m)
            q=reduce(coordinates(co,T[j]),basis(base[j]))
            if q and q not in qset and potential(base[j]+[q]):options.append((j,q))
            qset.add(q)
    choices=list(itertools.combinations(range(len(options)),2));rng.shuffle(choices)
    hits=[]
    for i,j in choices[:attempts]:
        a,q=options[i];b,s=options[j];add=[[] for _ in base];add[a].append(q);add[b].append(s)
        if a==b and not potential(base[a]+add[a]):continue
        cuts=[x+y for x,y in zip(base,add)];pp,_=candidates(dict(k=k,parts=part),cuts)
        if len(basis(v for p in pp for v in p[:2]))!=dim or rank_pairs(pp,rng)!=dim:continue
        dest=DIR/(key(k,h,i,j)+".json")
        if not dest.exists():
            save_json(dest,dict(label="[measured] one new paired high-block code with localized physical syndrome, prior to numerical words or executable build",
                k=k,save=1,heavy=[n for n in range(77) if n!=h],B=B,parts=part,dim=dim,base=base,hits=[dict(cuts=cuts,added=add,attempt=i*len(options)+j)],
                max_span=dim,probe_rank=dim,unprotected=[h],keep_cache=True))
        else:
            cached=json.loads(own(dest).read_text());assert cached["hits"][0]["cuts"]==cuts
        hits.append(dest.name)
        if len(hits)>=limit:break
    return hits
def main():
    safe_job();ap=argparse.ArgumentParser();ap.add_argument("k",type=int);ap.add_argument("--light",type=int,default=14);ap.add_argument("--seed",default=3,type=int)
    ap.add_argument("--variants",type=int,default=2);ap.add_argument("--tries",type=int,default=24);a=ap.parse_args();k=a.k
    assert 1<=k<=13 and (DIR/"cache_prices.json").is_file();raw=arrays(PKG/"submission.npz")["angle_words"].astype(np.uint8)
    b=arrays(PKG/"submission.npz");wt=arrays(SAFE/"a0_floor_weights.npz")["floor_w"];ed=b["tree_edges"];u=decoder(raw[76:],ed,8).reshape(8,143,76)
    g=curvature(raw[76:].astype(float)*np.pi/128,u,wt,ed).reshape(1144,75)
    G=np.zeros((1232,75));G[76:1220]=g
    sensitivity=G[:,5*k:5*k+5].reshape(77,16,5).sum(axis=(1,2));rng=random.Random(12853*a.seed+k)
    infos=[blocks_info(ix) for ix in [k,k+1]];alpha=[int(i[0]["high_cache_plan"]["alpha"]) for i in infos]
    order=[int(h) for h in np.argsort(sensitivity) if h>=5 and not ((alpha[0]|alpha[1])>>int(h))&1][:a.light]
    out=[]
    for h in order:
        left=find(k,h,infos[0],rng,a.variants,a.tries);right=find(k+1,h,infos[1],rng,a.variants,a.tries)
        if left or right:out.append(dict(h=h,l=left,r=right))
        print("[measured] pair",k,k+1,"physical block",h,"left/right witnesses",len(left),len(right),flush=True)
    dest=DIR/f"pairboard{k}n{a.light}v{a.variants}s{a.seed}.json"
    save_json(dest,dict(label="[measured] source-only potential adjacent-pair plans, frozen before numerical training",k=k,light=order,options=out))
if __name__=="__main__":main()
