# Copyright 2026 Syed Asad Ali. Licensed under Apache-2.0. Credits: Syed Asad Ali, working with a team of AI agents (GPT-6 Astra Pro, Gemini 4 Argon, Fable 5.2, Mythos 5.2 and Opus 5.5), with Claude Science supporting the research.
"""Refit the numerical words within an admitted matched-product code using fresh full-physics residuals after every block."""
from paired_train import *
from train import packv,unpackv
def score(m,mode):
    e1=m["e1sq"]-19.99983**2;e2=m["e2sq"]-19.99985**2
    if mode=="physical":return 9*max(0,e2)+.95*max(0,e1)+.35*e2+.018*e1
    if mode=="one":return 4*max(0,e2-2.4)+.95*max(0,e1)+.65*e2+.16*e1
    if mode=="two":return 10*max(0,e2)+.17*max(0,e1)+.72*e2+.034*e1
    raise ValueError(mode)
def main():
    safe_job();ap=argparse.ArgumentParser();ap.add_argument("tag");ap.add_argument("--run",type=int,default=1);ap.add_argument("--sweeps",type=int,default=2)
    ap.add_argument("--trials",type=int,default=4);ap.add_argument("--extra",type=int,default=11);ap.add_argument("--mode",choices=("physical","one","two"),default="physical");ap.add_argument("--weights",default=None);a=ap.parse_args()
    fg=own(HERE/(a.tag+".npz"));cert=json.loads(own(HERE/(a.tag+"_bound.json")).read_text());assert cert["frozen_sha"]==sha(fg) and cert["full"]["ranks"]["352"]["lower"]<.015
    model=json.loads(own(DIR/(a.tag+"_model.json")).read_text());law=json.loads(own(DIR/model["law"]).read_text());assert (DIR/"cache_prices.json").is_file() and model["k"]==14
    source=SAFE/"package40/submission.npz";base=arrays(source);inp=load_inputs(source)
    if a.weights:other=arrays(own(DIR/"compiled"/a.tag/(a.weights+".npz")));base["W"]=other["W"];base["H2_I"]=other["H2_I"]
    raw=arrays(fg)["words"].astype(np.uint8);sc=SourceScore(raw,base,inp);check(sc,base,inp);initial=dict(sc.exact)
    old=arrays(PKG/"submission.npz")["angle_words"].astype(np.uint8);assert np.array_equal(raw[:,:70],old[:,:70]);rng=np.random.default_rng(61829+a.run)
    st=json.loads(own(PKG/"plans/angle_k_14.json").read_text());alpha=st["high_cache_plan"]["alpha"];mask,hs=extra_constraints(st,law["B"],law["hits"][model["hit"]]["added"])
    candidates={};tlist=[3,5,7]
    for t in tlist:
        g,_,_,_=loader(14,t);ker,_=restrictions(g,mask);candidates[t]=ker
    mf=list(map(int,model["masks"]));cf=list(map(int,model["source_coeff"]));lt=np.array(model["tail"],np.uint8);base_sites=[h for h in range(5,77) if mf[h] and not (alpha>>h)&1]
    extra=np.array([h for h in range(5,77) if h not in base_sites and not (alpha>>h)&1],int);hist=[]
    print("[measured] joint code entry",sc.exact,"charged resources",law["save"],"mapped sites",base_sites,flush=True)
    for it in range(a.sweeps):
        order=[*base_sites,*rng.choice(extra,min(a.extra,len(extra)),replace=False).tolist()];rng.shuffle(order)
        for h in order:
            rs=np.arange(16*h,min(1220,16*h+16));prep=sc.prep(rs);c1,c2=angular(sc,sc.raw,rs,14,7);entry=score(sc.exact,a.mode);best=None
            for t in tlist:
                ker=candidates[t];ds=[]
                for one in (0.,.035,.23,1.5,8.,45.,230.):
                    price=(c2+one*c1)[...,:1<<t];v,x,c=refine((0,0),ker,None,price,t,rng,a.trials)
                    if x and (x,c) not in ds:ds.append((x,c))
                for x,c in ds:
                    delta=unpackv([x],t)[0].reshape(16,5).astype(np.uint8)
                    if t==7:delta|=(delta&64)<<1
                    new=sc.raw[rs].copy();new[:,70:]^=delta[:len(rs)];iv=sc.try_block(rs,new,prep);v=score(iv,a.mode)
                    if v<entry-1e-9 and (best is None or v<best[0]):best=(v,iv,c,delta,new)
            if best:
                v,iv,c,delta,new=best;sc.try_block(rs,new,prep,True);mf[h]^=packv((delta&127).ravel(),7);cf[h]^=c
                if h==76:lt^=delta[4:]
                assert all((((hs[h]^cf[h])&q).bit_count()%2)==0 for q in mask)
                hist.append(dict(sweep=it,site=h,physical=iv,objective=v));print("[measured] committed full finite response",it,h,iv,flush=True)
        if not hist or hist[-1]["sweep"]!=it:break
    if not hist:print("[measured] no finite code move reduced objective",flush=True);return
    assert np.array_equal(sc.raw[:76],old[:76]);check(sc,base,inp)
    name=f"legal{a.mode}{a.run}_{a.tag}";dst=output(HERE/(name+".npz"));assert not dst.exists()
    np.savez_compressed(dst,words=sc.raw,w=arrays(fg)["w"],bits=8)
    save_json(HERE/(name+"_freeze.json"),dict(label="[measured] ground-state tensor used for training after parent admission. Frozen before independent certificate.",source_sha=sha(fg),designs={name:dict(sha256=sha(dst))},sample=list(range(17,2926,61))))
    model.pop("copyright",None);model.update(k=14,t=7,masks=[str(x) for x in mf],source_coeff=[str(c) for c in cf],tail=lt.astype(int).tolist(),repaired=[h for h in range(77) if mf[h]],changed_words=int(np.count_nonzero(sc.raw!=old)),raw_metrics=sc.exact,initial_physical=initial,training_trace=hist,training_weights=a.weights or "package40")
    save_json(DIR/(name+"_model.json"),model);print("[measured] frozen",name,sc.exact,flush=True)
if __name__=="__main__":main()
