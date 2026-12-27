# Copyright 2026 Syed Asad Ali. Licensed under Apache-2.0. Credits: Syed Asad Ali, working with a team of AI agents (GPT-6 Astra Pro, Gemini 4 Argon, Fable 5.2, Mythos 5.2 and Opus 5.5), with Claude Science supporting the research.
"""Beam search over exact frozen high-block cosets with true two-body, one-body and gap at the source weights."""
from unit_train import *
from incumbent import current
def main():
    safe_job();ap=argparse.ArgumentParser();ap.add_argument("--pattern",default="loc14d2l40msingles4i*.json")
    ap.add_argument("--seed",type=int,default=4);ap.add_argument("--keep",type=int,default=4);ap.add_argument("--breadth",type=int,default=9);ap.add_argument("--trials",type=int,default=6);args=ap.parse_args()
    source=SAFE/"package40/submission.npz";b=arrays(source);raw=b["angle_words"].astype(np.uint8);inp=load_inputs(source)
    sc=SourceScore(raw,b,inp);check(sc,b,inp);pr=arrays(DIR/"physical_prices_k14t7.npz");fp=arrays(DIR/"true_prices_t7.npz")["prices"]
    rng=np.random.default_rng(981+17*args.seed);board=[];n=0
    for path in sorted(DIR.glob(args.pattern)):
        law=json.loads(own(path).read_text());hit=law["hits"][0];sites=law["unprotected"];assert all(h>=5 for h in sites)
        cs={h:{} for h in sites};base=load_regions(sc,sites)
        for t in (3,5,7):
            gen,_,_,st=loader(14,t);masks,hs=extra_constraints(st,law["B"],hit["added"]);ker,pick=restrictions(gen,masks)
            for h in sites:
                sy=sum(((hs[h]&m).bit_count()%2)<<i for i,m in enumerate(masks));u=pick(sy)
                if u is None:continue
                rows,p1=base[h]
                for part,one in [(1.,0.),(.76,.012),(.86,.06),(.92,.15),(.8,.6),(.85,1.6),(.65,3.5)]:
                    px=(part*pr["c2"][h]+(1-part)*fp[h]+one*pr["c1"][h])[...,:1<<t]
                    _,x,c=refine(u,ker,None,px,t,rng,args.trials)
                    dm=(uint_matrix([x],80*t).reshape(16,5,t)@(1<<np.arange(t))).astype(np.uint8)
                    if t==7:dm|=(dm&64)<<1
                    ni=raw[rows].copy();ni[:,70:]^=dm[:len(rows)]
                    key=dm.tobytes()
                    if key in cs[h]:continue
                    assert all(not ((c^hs[h])&v).bit_count()%2 for v in masks)
                    m=sc.try_block(rows,ni,p1);cs[h][key]=(dm,c,ni,m)
        state=sc.exact
        frontier=[(0,[],{k:float(v) for k,v in state.items()})]
        def fun(z):
            a=z["e1sq"]-19.99987**2;d=z["e2sq"]-19.99987**2
            return 14*max(0.,d)+.75*max(0.,a)+.04*a+.42*d+400*max(0.,3.91489804-z["gap"])
        for h in sites:
            layer=[]
            for _,arr,z in frontier:
                for o in cs[h].values():
                    tmp={k:z[k]+o[-1][k]-state[k] for k in z}
                    layer.append((fun(tmp),[*arr,(h,o)],tmp))
            frontier=sorted(layer,key=lambda q:q[0])[:args.breadth]
        for _,options,est in frontier:
            rr=np.concatenate([base[h][0] for h,o in options]);ni=np.vstack([o[2] for h,o in options])
            m=sc.try_block(rr,ni,sc.prep(rr));n+=1
            board.append((fun(m),str(path),options,m,law));print("[measured] actual",path.stem,len(options),m,flush=True)
    board.sort(key=lambda e:e[0]);seen=set();out=[]
    for val,pp,options,m,law in board:
        path=own(pp);y=raw.copy();mask=[0]*77;cc=[0]*77;tail=np.zeros((12,5),np.uint8)
        for h,(dm,c,ni,_) in options:
            rows=base[h][0] if h in base else np.arange(16*h,min(1220,16*h+16))
            y[rows]=ni;seven=dm&127
            mask[h]=sum(int(v)<<(7*j) for j,v in enumerate(seven.ravel()));cc[h]=c
            if h==76:tail=dm[4:]
        ky=y.tobytes()
        if ky in seen:continue
        seen.add(ky);j=len(out);tag=f"mult14s{args.seed}j{j}f{sha(path)[:7]}"
        dst=output(HERE/(tag+".npz"));assert not dst.exists()
        np.savez_compressed(dst,words=y,w=arrays(SAFE/"a0_floor_weights.npz")["floor_w"],bits=8)
        save_json(HERE/(tag+"_freeze.json"),dict(label="[measured] genuine light-block table frozen before independent certified floor",designs={tag:dict(sha256=sha(dst))},sample=list(range(17,2926,61)),source_sha=sha(source),law_sha=sha(path)))
        save_json(DIR/(tag+"_model.json"),dict(label="[measured] literal full-physics row changes at package40 weights",k=14,save=law["save"],law=path.name,law_sha=sha(path),hit=0,t=7,repaired=law["unprotected"],
          source_coeff=[str(v) for v in cc],masks=[str(v) for v in mask],tail=tail.astype(int).tolist(),changed_words=int((y!=raw).sum()),raw_metrics=m,source=sha(source)))
        out.append((tag,val,m))
        if len(out)>=args.keep:break
    save_json(DIR/f"mult14s{args.seed}_screen.json",dict(label="[measured] finite block combinations and exact physics on frozen grids",examined=n,retained=out))
    print("[measured] frozen fronts",out,flush=True)
def load_regions(sc,sites):
    select={h:np.arange(h*16,min(1220,h*16+16)) for h in sites}
    return {h:(rows,sc.prep(rows)) for h,rows in select.items()}
if __name__=="__main__":main()
