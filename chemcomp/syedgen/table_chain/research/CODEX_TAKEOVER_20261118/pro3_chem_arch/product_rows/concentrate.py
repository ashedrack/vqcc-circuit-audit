# Copyright 2026 Syed Asad Ali. Licensed under Apache-2.0. Credits: Syed Asad Ali, working with a team of AI agents (GPT-6 Astra Pro, Gemini 4 Argon, Fable 5.2, Mythos 5.2 and Opus 5.5), with Claude Science supporting the research.
"""Search successive sector cuts, keeping complete high-sensitivity blocks exact and ranking all pair-columns before the next cut."""
from sector_search import *
def main():
    safe_job();ap=argparse.ArgumentParser();ap.add_argument("k",type=int);ap.add_argument("heavy",type=int);ap.add_argument("save",type=int)
    ap.add_argument("--width",type=int,default=12);ap.add_argument("--draw",type=int,default=32);ap.add_argument("--seed",type=int,default=1)
    args=ap.parse_args();k=args.k;assert (DIR/"prices.json").is_file()
    raw=arrays(PKG/"submission.npz")["angle_words"].astype(np.uint8);hb=observe(k,raw)[:args.heavy]
    st,B,fs,fn,loc=local_factors(k);rng=random.Random(13103*args.seed+args.heavy+k)
    base=[nullspace(vec,105) for vec in fs]
    root=dict(k=k,parts=[list(range(3*i,3*i+3)) for i in range(5)])
    ds=2*len(st["explicit_products"]);goal=ds-2*args.save;full=[];ps0,_=candidates(root,base)
    # Cache every original rank-one column in every allowed pairing. A pair survives newly imposed cuts exactly when its two columns do.
    local_ix={};cols=[];pair_ids=[]
    for p in ps0:
        ids=[]
        for x in p[:2]:
            if x not in local_ix:local_ix[x]=len(cols);cols.append(x)
            ids.append(local_ix[x])
        pair_ids.append(ids)
    vals=uint_matrix(cols,525)
    ids=np.array(pair_ids);nt=len(cols)
    for i,vec in enumerate(fs):
        tr=uint_matrix(fn[i],77).T
        truth=[comb(xor,(v for bit,v in zip(tr[h],vec) if bit),0) for h in hb]
        ext=extend_basis(base[i],nullspace(truth,105))
        if len(ext)>20:masks=[rng.randrange(1,1<<len(ext)) for _ in range(4096)]
        else:
            masks=list(range(1,1<<len(ext)));rng.shuffle(masks);masks=masks[:6000]
        chunk=vals[:,105*i:105*(i+1)]
        arr=[xorcols(ext,m) for m in masks]
        # Bias toward heavy-block annihilators sparing many original rank-one pairs.
        counts=[]
        for j in range(0,len(arr),100):
            batch=arr[j:j+100];res=(uint_matrix(batch,105)@chunk.T)&1
            killed=res[:,ids[:,0]]|res[:,ids[:,1]]
            counts+=list(killed.sum(axis=1).astype(int))
        order=np.argsort(counts,kind="stable")
        full.append([arr[ii] for ii in order[:max(40,args.draw*2)]])
        print("[measured] sector",i,"available",len(arr),"least original pairs hit",counts[order[0]] if len(order) else None,flush=True)
    active=[(ds,tuple(() for i in base),list(range(5)))]
    hits=[];maxspan=0;rank=0
    for lev in range(1,2*args.save+1):
        seen=set();states=[]
        for _,extra,inds in active:
            # Rotate the low-sector preference among the retained beam and preserve design diversity.
            for i in inds:
                if not full[i]:continue
                chosen=list(full[i][:max(6,args.draw//2)])+rng.sample(full[i],min(len(full[i]),args.draw//2))
                for q in chosen:
                    trial=tuple(tuple(sorted(set(e)|{q})) if n==i else e for n,e in enumerate(extra))
                    if trial in seen or trial==extra:continue
                    seen.add(trial)
                    if any(len(basis([*b,*ex]))!=len(b)+len(ex) for b,ex in zip(base,trial)):continue
                    # Recompute intersections after each new equation. Pairwise sums can create new legal directions.
                    cuts=[b+list(ex) for b,ex in zip(base,trial)]
                    pp,_=candidates(root,cuts)
                    sp=len(basis(x for p in pp for x in p[:2]))
                    if lev==2*args.save:maxspan=max(maxspan,sp)
                    if sp<ds-lev:continue
                    if lev==2*args.save:
                        r=rank_pairs(pp,rng);rank=max(rank,r)
                        if r==goal:hits.append(dict(cuts=cuts,added=[list(e) for e in trial],attempt=len(seen)))
                        if len(hits)>=2:break
                    else:
                        # Larger pair dictionaries generally have more freedom at the next depth.
                        states.append((len(pp)+rng.random()*max(1,len(pp)*.03),trial,list(range(5))))
                if len(hits)>=2:break
            if len(hits)>=2:break
        print("[measured] depth",lev,"tested",len(seen),"complete pair span",len(states),"final hits",len(hits),flush=True)
        if not states or hits:break
        states.sort(key=lambda z:-z[0]);active=states[:args.width]
    dest=DIR/f"beam{k}h{args.heavy}d{args.save}w{args.width}p{args.draw}s{args.seed}.json"
    save_json(dest,dict(label="[measured] trainable spaces supported by an alternating-rank witness on the own heavy blocks",k=k,save=args.save,heavy=hb,B=B,
            parts=root["parts"],dim=goal,base=base,hits=hits,max_span=maxspan,probe_rank=rank))
if __name__=="__main__":main()
