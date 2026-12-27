# Copyright 2026 Syed Asad Ali. Licensed under Apache-2.0. Credits: Syed Asad Ali, working with a team of AI agents (GPT-6 Astra Pro, Gemini 4 Argon, Fable 5.2, Mythos 5.2 and Opus 5.5), with Claude Science supporting the research.
"""Price a partly paired tensor basis. Independent unpaired columns may remain when the full paired space does not exist."""
from pair_laws import *
def main():
    safe_job();ap=argparse.ArgumentParser();ap.add_argument("--k",type=int,default=14);ap.add_argument("--run",type=int,default=1);ap.add_argument("--depth",type=int,default=10);ap.add_argument("--probes",type=int,default=95);ap.add_argument("--width",type=int,default=7);ap.add_argument("--light",type=int,default=42);a=ap.parse_args()
    assert (DIR/"nested_sector_prices.json").is_file();k=a.k;st,B,base,F,T,rr=blocks_info(k);npair=len(st["explicit_products"]);alpha=st["high_cache_plan"]["alpha"]
    raw=arrays(PKG/"submission.npz")["angle_words"].astype(np.uint8);order=observe(k,raw)[::-1][:a.light];rng=random.Random(29641+a.run);sources={};hmap={};seed=[]
    for h in order:
        if ((alpha>>h)&1) or h<5:continue
        for j in range(5):
            try:co=coordinates(1<<h,F[j])
            except ValueError:continue
            eq=[co,*[co^v for v in rr[j][:3]]]
            for z in eq:
                q=reduce(coordinates(z,T[j]),basis(base[j]));key=(j,q)
                if q and potential(base[j]+[q]):hmap[key]=h
    pool=list(hmap);ranks={h:i for i,h in enumerate(order)};root=dict(k=k,parts=[list(range(3*i,3*i+3)) for i in range(5)])
    parents={1:[],2:[]};known=("-neither-",) if k!=14 else ("unit14p1l34s1n*.json","loc14d2l40msingles4i*.json")
    for pattern in known:
        for f in sorted(DIR.glob(pattern)):
            j=json.loads(own(f).read_text());old=tuple(sorted((i,q) for i,v in enumerate(j["hits"][0]["added"]) for q in v))
            if len(old) in (2,4) and all(z in hmap for z in old):parents[len(old)//2].append(old)
    if not parents[1]:parents[0]=[()];first=1
    else:first=2
    res=[];local={}
    for depth in range(first,a.depth+1):
        pre=parents.get(depth-1,[]);cand={}
        for ix,old in enumerate(pre):
            h0={hmap[z] for z in old}
            for x,y in itertools.combinations([z for z in pool if z not in old],2):
                v=tuple(sorted([*old,x,y]))
                h=h0|{hmap[x],hmap[y]};price=.4*len(h)+sum((ranks[j]+2)**.65 for j in h)*.22
                v0=(price+1)*rng.uniform(.45,1.52)
                if v0<cand.get(v,1e30):cand[v]=v0
        if not pre:break
        # Always include complete two-gate examples found by earlier source-only searches.
        for x in parents.get(depth,[]):cand[x]=-4
        ii=0;feas=[];high=-10000;spmax=0;best=[]
        for old in sorted(cand,key=cand.get):
            add=[[] for row in base]
            for j,q in old:add[j].append(q)
            cuts=[bs+eq for bs,eq in zip(base,add)]
            good=True
            for j,eq in enumerate(add):
                sig=(j,tuple(eq))
                if sig not in local:local[sig]=len(basis(cuts[j]))==len(cuts[j]) and potential(cuts[j])
                if not local[sig]:good=False;break
            if not good:continue
            ii+=1;pp,_=candidates(root,cuts);dim=2*npair-len(old);sp=len(basis(x for z in pp for x in z[:2]));spmax=max(spmax,sp)
            # The randomized alternating rank certifies a number of independent pairs. Remaining directions
            # can be completed by rank-one single columns since all five local spaces passed potential().
            ra=rank_pairs(pp,rng);assert ra%2==0 and ra<=sp<=dim
            left=dim-ra;net=npair-(ra//2+left);high=max(high,net)
            support=sorted({hmap[z] for z in old});fr=(net-.09*len(support)-.001*sum(ranks[h] for h in support)+rng.uniform(0,.045))
            feas.append((fr,old,support,add,cuts,net,ra,dim))
            if ii>=a.probes:break
        if not feas:break
        feas.sort(key=lambda x:x[0],reverse=True);parents[depth]=[];seen=set();top=[]
        for x in feas:
            if tuple(x[2]) in seen:continue
            seen.add(tuple(x[2]));parents[depth].append(x[1]);top.append(x)
            if len(top)>=a.width:break
        for ix,(_,_,support,add,cuts,net,ra,dim) in enumerate(top[:3]):
            if net<1:continue
            name=f"part{k}s{a.run}d{depth}g{net}j{ix}";save_json(DIR/(name+".json"),dict(label="[modelled] actual randomized paired-rank witness plus full rank-one completable sectors, pending extraction, numerical words and executable proof",k=k,save=net,heavy=[h for h in range(77) if h not in support],B=B,parts=root["parts"],dim=dim,base=base,hits=[dict(cuts=cuts,added=add,attempt=ix)],max_span=dim,probe_rank=ra,unprotected=support,keep_cache=True,with_singles=dim-ra));res.append(name)
        print("[measured] depth",depth,"tested",ii,"largest paired-column span",spmax,"best predicted saving",high,"best support,paired,dimension",[(z[2],z[6],z[7]) for z in top[:2]],flush=True)
    save_json(DIR/f"part{k}s{a.run}_front.json",dict(label="[measured] finite architecture scan before dictionary freeze",cases=res,source=sha(PKG/"plans"/f"angle_k_{k}.json")))
if __name__=="__main__":main()
