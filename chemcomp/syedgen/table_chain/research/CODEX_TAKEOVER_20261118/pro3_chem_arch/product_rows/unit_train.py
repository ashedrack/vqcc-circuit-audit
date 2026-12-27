# Copyright 2026 Syed Asad Ali. Licensed under Apache-2.0. Credits: Syed Asad Ali, working with a team of AI agents (GPT-6 Astra Pro, Gemini 4 Argon, Fable 5.2, Mythos 5.2 and Opus 5.5), with Claude Science supporting the research.
"""Screen every localized law against literal finite physical changes, preserving every other high block."""
from sector_fit import *
from block_score import SourceScore,load_inputs,check
def main():
    safe_job();ap=argparse.ArgumentParser();ap.add_argument("k",type=int);ap.add_argument("--pattern",default="unit14p1l34s1n*.json")
    ap.add_argument("--run",type=int,default=1);ap.add_argument("--trials",default=5,type=int);ap.add_argument("--keep",default=8,type=int);a=ap.parse_args()
    k=a.k;assert k==14 and (DIR/"cache_prices.json").is_file()
    base=arrays(SAFE/"package40/submission.npz");raw=base["angle_words"].astype(np.uint8);inp=load_inputs(SAFE/"package40/submission.npz")
    sc=SourceScore(raw,base,inp);check(sc,base,inp);prices=arrays(DIR/"physical_prices_k14t7.npz");fp=arrays(DIR/"true_prices_t7.npz")["prices"]
    jobs=list(sorted(DIR.glob(a.pattern)));rng=np.random.default_rng(7571*a.run);ranks=[];all_trials=0;best=1e20;seen=set()
    for t in (3,5,7):
        gen,coord,vals,st=loader(k,t)
        for f in jobs:
            law=json.loads(own(f).read_text());ls=law["unprotected"]
            assert len(ls)==1;h=ls[0];hit=law["hits"][0];masks,hs=extra_constraints(st,law["B"],hit["added"])
            ker,pick=restrictions(gen,masks);sy=sum(((hs[h]&m).bit_count()%2)<<j for j,m in enumerate(masks));part=pick(sy)
            if not part:continue
            rows=np.arange(16*h,min(1220,16*(h+1)));pr=sc.prep(rows)
            for om,body in [(0.,1.),(.012,.7),(.07,.85),(.3,.75),(1.2,.8)]:
                px=(body*prices["c2"][h]+(1-body)*fp[h]+om*prices["c1"][h])[...,:1<<t]
                _,x,c=refine(part,ker,None,px,t,rng,a.trials)
                key=(h,t,x,sha(f))
                if key in seen:continue
                seen.add(key)
                dm=(uint_matrix([x],80*t).reshape(16,5,t)@(1<<np.arange(t))).astype(np.uint8)
                if t==7:dm|=(dm&64)<<1
                ny=raw[rows].copy();ny[:,70:]^=dm[:len(rows)]
                m=sc.try_block(rows,ny,pr)
                assert all(((hs[h]^c)&mask).bit_count()%2==0 for mask in masks)
                # Compare finite squared-error deficits. An undisturbed or slightly negative
                # first-body margin makes the separate weight fit appreciably easier.
                e1=m["e1sq"]-19.99999**2;e2=m["e2sq"]-19.99999**2
                raw_ok=max(e1,e2)<=0 and m["gap"]>3.914898 and m["lambda_eff"]<46.9467352503
                v=20*max(e2,0)+.9*max(e1,0)+max(0.,3.914898-m["gap"])*650+.04*(e1+6*e2)
                if raw_ok:v-=1000
                ranks.append((v,dict(h=h,t=t,x=x,c=c,dm=dm.copy(),law=f,ny=ny.copy(),m=m,raw_ok=raw_ok,om=om,body=body)))
                all_trials+=1
                if v<best:best=v;print("[measured] best exact",f.stem,h,t,v,m,flush=True)
    ranks.sort(key=lambda z:z[0]);chosen=[];omit=set()
    for val,d in ranks:
        sig=(d["h"],d["ny"].tobytes())
        if sig in omit:continue
        omit.add(sig);chosen.append((val,d))
        if len(chosen)>=a.keep:break
    summary=[]
    for j,(val,d) in enumerate(chosen):
        h=d["h"];t=d["t"];f=d["law"];rows=np.arange(h*16,min((h+1)*16,1220));new=raw.copy();new[rows]=d["ny"]
        name=f"one{k}n{a.run}i{j}h{h}t{t}f{sha(f)[:5]}"
        dest=output(HERE/(name+".npz"));assert not dest.exists()
        np.savez_compressed(dest,words=new,w=arrays(SAFE/"a0_floor_weights.npz")["floor_w"],bits=8)
        save_json(HERE/(name+"_freeze.json"),dict(label="[measured] one-site legal numerical table frozen before rank-bounded certificate",designs={name:dict(sha256=sha(dest))},sample=list(range(17,2926,61)),source_sha=PINS[PKG/"submission.npz"],law_sha=sha(f)))
        xs=[0]*77;cs=[0]*77;xs[h]=d["x"];cs[h]=d["c"]
        save_json(DIR/(name+"_model.json"),dict(label="[measured] finite physical response at original package40 weights",law=f.name,law_sha=sha(f),hit=0,k=k,t=t,save=1,keep_cache=True,repaired=[h],
          tail=(d["dm"][4:] if h==76 else np.zeros((12,5),dtype=np.uint8)).astype(int).tolist(),changed_words=int(np.sum(new!=raw)),
          masks=[str(x) for x in xs],source_coeff=[str(c) for c in cs],raw_metrics=d["m"],eligible_physics=d["raw_ok"]))
        summary.append(dict(tag=name,law=f.name,raw_metrics=d["m"],objective=val,physically_bank_priced=d["raw_ok"]))
    save_json(DIR/f"one{k}_run{a.run}_screen.json",dict(label="[measured] exact joint physics screens at the original weights. No circuit or release claim.",count=all_trials,chosen=summary))
    print("[measured] tested",all_trials,"retained",[(x["tag"],round(x["raw_metrics"]["e1sq"],5),round(x["raw_metrics"]["e2sq"],5)) for x in summary],flush=True)
if __name__=="__main__":main()
