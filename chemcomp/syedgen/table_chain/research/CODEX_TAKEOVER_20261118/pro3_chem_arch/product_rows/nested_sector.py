# Copyright 2026 Syed Asad Ali. Licensed under Apache-2.0. Credits: Syed Asad Ali, working with a team of AI agents (GPT-6 Astra Pro, Gemini 4 Argon, Fable 5.2, Mythos 5.2 and Opus 5.5), with Claude Science supporting the research.
"""Compose independently feasible source-local sector cuts while rechecking all global paired-product ranks."""
from pair_laws import *
def main():
    safe_job();ap=argparse.ArgumentParser();ap.add_argument("--k",type=int,default=14);ap.add_argument("--run",type=int,default=1);ap.add_argument("--max",type=int,default=12);ap.add_argument("--bwidth",type=int,default=7);ap.add_argument("--probes",type=int,default=45);ap.add_argument("--light",type=int,default=32);a=ap.parse_args()
    assert (DIR/"nested_sector_prices.json").is_file();k=a.k;raw=arrays(PKG/"submission.npz")["angle_words"].astype(np.uint8);order=observe(k,raw)[::-1][:a.light]
    st,B,base,F,T,rels=blocks_info(k);alpha=st["high_cache_plan"]["alpha"];rng=random.Random(5543+a.run);atoms=[];local={}
    for rank,h in enumerate(order):
        if alpha>>h&1:continue
        for j in range(5):
            try:co=coordinates(1<<h,F[j])
            except ValueError:continue
            q0=reduce(coordinates(co,T[j]),basis(base[j]))
            # If a sector has kernel freedom, distinct covectors can give the same localized high sign.
            cc=list(rels[j]);options=[q0]+[reduce(coordinates(co^v,T[j]),basis(base[j])) for v in cc[:3]]
            for q in sorted(set(options)):
                if q and potential([*base[j],q]):atoms.append((h,j,q,rank))
    root=dict(k=k,parts=[list(range(3*i,3*i+3)) for i in range(5)]);allsize=2*len(st["explicit_products"]);saved=[];front=[()];global_seen=set()
    print("[measured] atoms",len(atoms),"light truth blocks",len(set(v[0] for v in atoms)),"source paired dimension",allsize,flush=True)
    def vals(ix):
        out=[[] for _ in base]
        for i in ix:out[atoms[i][1]].append(atoms[i][2])
        return out
    for d in range(1,a.max+1):
        todo={}
        for ii,parent in enumerate(front):
            site0={atoms[i][0] for i in parent}
            for i,j in itertools.combinations([i for i in range(len(atoms)) if i not in parent],2):
                ids=tuple(sorted([*parent,i,j]));
                if ids in global_seen:continue
                sites=site0|{atoms[i][0],atoms[j][0]};cnt=len(sites)
                ranks=[atoms[ix][3] for ix in ids]
                # Try both heavily concentrated updates and lower-weight distributed completions.
                merit=(cnt*(3. if ii%3 else 1.2)+sum((u+1)**.75 for u in ranks)*.16+max(ranks)*.12)
                score=merit*(.58+.84*rng.random());prev=todo.get(ids)
                if prev is None or score<prev:todo[ids]=score
        priority=sorted(todo,key=todo.get);hit=[];spans=0;ne=0;localbad=0
        for ids in priority:
            if len(hit)>=a.bwidth*3 or ne>=a.probes*a.bwidth:break
            global_seen.add(ids);add=vals(ids);cuts=[bb+v for bb,v in zip(base,add)]
            ok=True
            for si,extra in enumerate(add):
                key=(si,tuple(sorted(extra)))
                if key not in local:local[key]=len(basis(cuts[si]))==len(cuts[si]) and potential(cuts[si])
                if not local[key]:ok=False;break
            if not ok:localbad+=1;continue
            ne+=1;pp,_=candidates(root,cuts);dim=allsize-2*d;sp=len(basis(x for p in pp for x in p[:2]))
            if sp!=dim:continue
            spans+=1
            if rank_pairs(pp,rng)!=dim:continue
            sites=sorted({atoms[ix][0] for ix in ids});hit.append((len(sites)+.08*sum(order.index(h) for h in sites)+rng.uniform(0,.28),ids,sites,add,cuts))
        if not hit:
            print("[measured] no extension",d,ne,localbad,spans,flush=True);break
        hit.sort();front=[];chosen=[];bysite=set()
        for entry in hit:
            _,ids,sites,add,cuts=entry
            sig=tuple(sites)
            if sig in bysite:continue
            bysite.add(sig);front.append(ids);chosen.append(entry)
            if len(front)>=a.bwidth:break
        for entry in hit:
            if len(front)>=a.bwidth:break
            if entry[1] not in front:front.append(entry[1])
        for ix,(_,ids,ls,add,cuts) in enumerate(chosen[:3]):
            name=f"nested{k}r{a.run}d{d}j{ix}";dst=DIR/(name+".json")
            save_json(dst,dict(label="[measured] targeted numeric function space with globally witnessed GF(2^8) paired rank; protected high slices retained exactly before remaking the physical table",k=k,save=d,heavy=[h for h in range(77) if h not in ls],B=B,parts=root["parts"],dim=allsize-2*d,base=base,hits=[dict(cuts=cuts,added=add,attempt=ix)],max_span=allsize-2*d,probe_rank=allsize-2*d,unprotected=ls,keep_cache=True))
            saved.append(name)
        print("[measured] removed products",d,"viable spans",spans,"pairable",len(hit),"global tests",ne,"front supports",[x[2] for x in chosen[:3]],flush=True)
    save_json(DIR/f"nested{k}r{a.run}_front.json",dict(label="[measured] finite nested-pair architecture search before loading the tensor or building a circuit",pairs=saved,source=sha(PKG/"plans"/f"angle_k_{k}.json")))
if __name__=="__main__":main()
