# Copyright 2026 Syed Asad Ali. Licensed under Apache-2.0. Credits: Syed Asad Ali, working with a team of AI agents (GPT-6 Astra Pro, Gemini 4 Argon, Fable 5.2, Mythos 5.2 and Opus 5.5), with Claude Science supporting the research.
"""Enumerate small paired cuts supported on one or two light high blocks outside the inherited high parity plane."""
from sparse_law import *
def main():
    safe_job();ap=argparse.ArgumentParser();ap.add_argument("k",type=int);ap.add_argument("--light",type=int,default=34);ap.add_argument("--n",type=int,default=18)
    ap.add_argument("--seed",type=int,default=1);ap.add_argument("--sites",type=int,default=1);a=ap.parse_args()
    k=a.k;assert (DIR/"cache_prices.json").is_file()
    raw=arrays(PKG/"submission.npz")["angle_words"].astype(np.uint8);order=observe(k,raw);light=list(reversed(order[-a.light:]))
    st,B,fs,fn,loc=local_factors(k);base=[nullspace(x,105) for x in fs]
    root=dict(k=k,parts=[list(range(3*i,3*i+3)) for i in range(5)]);al=int(st["high_cache_plan"]["alpha"])
    T=[coordinate_basis([packmask(r) for r in uint_matrix(x,105).T]) for x in fs]
    F=[coordinate_basis(x) for x in fn];pool=[]
    for h in light:
        if (al>>h)&1:continue
        for j in range(5):
            try:c=coordinates(1<<h,F[j])
            except ValueError:continue
            q=reduce(coordinates(c,T[j]),basis(base[j]))
            assert q
            pool.append((h,j,q))
    ds=2*len(st["explicit_products"]);goal=ds-2;rng=random.Random(478+a.seed+k)
    comb=[(u,v) for u,v in itertools.combinations(pool,2) if (u[0]==v[0])==(a.sites==1)]
    pos={h:i for i,h in enumerate(light)}
    comb.sort(key=lambda cs:sum(pos[c[0]] for c in cs)+rng.uniform(0,5))
    hits=[];mx=0;mr=0
    for no,(u,v) in enumerate(comb):
        if len(hits)>=a.n:break
        add=[[] for b in base];add[u[1]].append(u[2]);add[v[1]].append(v[2])
        cuts=[b+x for b,x in zip(base,add)]
        if any(len(basis(x))!=len(x) or not potential(x) for x in cuts):continue
        pp,_=candidates(root,cuts);span=len(basis(x for p in pp for x in p[:2]));mx=max(mx,span)
        if span!=goal:continue
        rank=rank_pairs(pp,rng);mr=max(mr,rank)
        if rank!=goal:continue
        ls=sorted({u[0],v[0]});dest=DIR/f"unit{k}p{a.sites}l{a.light}s{a.seed}n{no}.json"
        save_json(dest,dict(label="[measured] same physical high plane and one fewer independent product at the linear witness stage, numerical fill and polarization still required",
                  k=k,save=1,heavy=[h for h in order if h not in ls],B=B,parts=root["parts"],dim=goal,base=base,
                  hits=[dict(cuts=cuts,added=add,attempt=no)],max_span=span,probe_rank=rank,unprotected=ls,keep_cache=True))
        print("[measured] localized witness",dest.name,"light blocks",ls,"sectors",u[1],v[1],flush=True);hits.append(dest.name)
    print("[measured] sites",a.sites,"candidates",len(comb),"hits retained",len(hits),"max span",mx,"max paired rank",mr,flush=True)
if __name__=="__main__":main()
