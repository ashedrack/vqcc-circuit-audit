# Copyright 2026 Syed Asad Ali. Licensed under Apache-2.0. Credits: Syed Asad Ali, working with a team of AI agents (GPT-6 Astra Pro, Gemini 4 Argon, Fable 5.2, Mythos 5.2 and Opus 5.5), with Claude Science supporting the research.
"""Choose independent rank cuts by their actual light-block syndromes and measure pairability."""
from sparse_law import *
def main():
    safe_job();ap=argparse.ArgumentParser();ap.add_argument("k",type=int);ap.add_argument("save",type=int);ap.add_argument("--light",type=int,default=48)
    ap.add_argument("--trials",type=int,default=950);ap.add_argument("--seed",type=int,default=1);ap.add_argument("--limit",type=int,default=4)
    ap.add_argument("--mode",default="single");a=ap.parse_args();k=a.k;assert (DIR/"prices.json").is_file()
    raw=arrays(PKG/"submission.npz")["angle_words"].astype(np.uint8);order=observe(k,raw);light=order[-a.light:];st,B,fs,fn,loc=local_factors(k)
    root=dict(k=k,parts=[list(range(3*i,3*i+3)) for i in range(5)]);base=[nullspace(x,105) for x in fs]
    F=[coordinate_basis(x) for x in fn];T=[coordinate_basis([packmask(r) for r in uint_matrix(x,105).T]) for x in fs]
    al=int(st["high_cache_plan"]["alpha"]);print("[measured] source high-cache parity active blocks",list(bits(al)),flush=True)
    pool=[];ranks={h:len(order)-order.index(h) for h in order}
    for i in range(5):
        b=basis(base[i]);v=[]
        for cnt in ((1,2) if a.mode=="coupled" else (1,)):
            for sites in itertools.combinations(reversed(light),cnt):
                mask=sum(1<<h for h in sites)
                try:code=coordinates(mask,F[i])
                except ValueError:continue
                q=reduce(coordinates(code,T[i]),b)
                # Exclude sites touching the upper-cache parity when requested. This leaves all
                # high operands legal in the original small high cache before the polar correction.
                if a.mode=="high" and mask&al:continue
                v.append((q,mask,sum(ranks[h] for h in sites)))
        v.sort(key=lambda z:z[2]);pool.append(v)
    print("[measured] candidates by sector",[len(x) for x in pool],flush=True)
    ds=2*len(st["explicit_products"]);goal=ds-2*a.save;rng=random.Random(745373*a.seed+k);seen=set();hits=[];high=rank=0
    profiles=list(dict.fromkeys([(2*a.save,), (2*a.save-2,2),(2*a.save-1,1),(a.save,a.save),(2*a.save-2,1,1)]))
    for it in range(a.trials):
        profile=profiles[it%len(profiles)];profile=[n for n in profile if n>0];rng.shuffle(profile)
        part=rng.sample(range(5),len(profile));add=[[] for _ in base];sites=0
        for j,n in zip(part,profile):
            if len(pool[j])<n:continue
            tmp=sorted(pool[j],key=lambda v:rng.random()*(1+v[2]/(a.light*.7))**1.1)
            for q,supp,cost in tmp:
                if reduce(q,basis(base[j]+add[j])) and potential(base[j]+add[j]+[q]):
                    add[j].append(q);sites|=supp
                if len(add[j])==n:break
        if sum(map(len,add))!=2*a.save:continue
        key=tuple(tuple(sorted(row)) for row in add)
        if key in seen:continue
        seen.add(key);cuts=[b+x for b,x in zip(base,add)];pp,_=candidates(root,cuts)
        sp=len(basis(z for pair in pp for z in pair[:2]));high=max(high,sp)
        if sp!=goal:continue
        r=rank_pairs(pp,rng);rank=max(rank,r)
        if r!=goal:continue
        dst=DIR/f"loc{k}d{a.save}l{a.light}m{a.mode}s{a.seed}i{it}.json"
        save_json(dst,dict(label="[measured] sparse-syndrome product space with authenticated full-span paired witness",k=k,save=a.save,heavy=[h for h in order if not (sites>>h)&1],
               B=B,parts=root["parts"],dim=goal,base=base,hits=[dict(cuts=cuts,added=add,attempt=it)],max_span=sp,probe_rank=r,unprotected=list(bits(sites))))
        hits.append(dst.name);print("[measured] admitted algebraic space",dst.name,list(bits(sites)),flush=True)
        if len(hits)>=a.limit:break
    print("[measured] examined",len(seen),"qualified",hits,"max_span",high,"best sampled alternating rank",rank,flush=True)
if __name__=="__main__":main()
