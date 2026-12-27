# Copyright 2026 Syed Asad Ali. Licensed under Apache-2.0. Credits: Syed Asad Ali, working with a team of AI agents (GPT-6 Astra Pro, Gemini 4 Argon, Fable 5.2, Mythos 5.2 and Opus 5.5), with Claude Science supporting the research.
"""Train the admissible light blocks against both physical errors, keeping each heavy block exact."""
from sector_fit import *
def main():
    safe_job();ap=argparse.ArgumentParser();ap.add_argument("law");ap.add_argument("t",type=int);ap.add_argument("one",type=float)
    ap.add_argument("--jitter",type=int,default=0);ap.add_argument("--trials",type=int,default=6)
    ap.add_argument("--body",type=float,default=.65)
    a=ap.parse_args();f=own(DIR/(a.law+".json"));law=json.loads(f.read_text());k=law["k"];t=a.t;assert k==14
    if not law["hits"]:return
    m=arrays(DIR/"physical_prices_k14t7.npz");fp=arrays(DIR/"true_prices_t7.npz")["prices"]
    # Exact single-cell E2 changes at source weights and transported pure-floor weights.
    # c1 is the linear-eigenvalue one-body response; full metrics are measured separately.
    prices=(a.body*m["c2"]+(1-a.body)*fp+a.one*m["c1"])[...,:1<<t]
    gen,coord,vals,st=loader(k,t)
    raw=arrays(PKG/"submission.npz")["angle_words"].astype(np.uint8);wt=arrays(SAFE/"a0_floor_weights.npz")["floor_w"]
    for i,hit in enumerate(law["hits"]):
        masks,hs=extra_constraints(st,law["B"],hit["added"]);ker,pick=restrictions(gen,masks)
        rng=np.random.default_rng(30399+712*a.jitter+i);heavy=set(law["heavy"]);res=[];proxy=0
        for h,old in enumerate(hs):
            y=sum(((old&m).bit_count()%2)<<j for j,m in enumerate(masks))
            if h in heavy:
                assert not y;res.append((0,0));continue
            init=pick(y)
            if init is None:break
            val,x,c=refine(init,ker,None,prices[h],t,rng,a.trials)
            assert all(((c^old)&bit).bit_count()%2==0 for bit in masks)
            res.append((x,c));proxy+=val
        if len(res)!=77:continue
        dm=(uint_matrix([x for x,c in res],80*t).reshape(77,16,5,t)@(1<<np.arange(t))).reshape(1232,5).astype(np.uint8)
        if t==7:dm|=(dm&64)<<1
        new=raw.copy();new[:,70:]^=dm[:1220]
        assert np.array_equal(new[:76],raw[:76]) and np.array_equal(((new>>7)^(new>>6))&1,((raw>>7)^(raw>>6))&1)
        name=f"jnt{k}h{len(heavy)}d{law['save']}f{sha(f)[:5]}i{i}t{t}o{round(a.one*1000)}b{round(a.body*100)}r{a.trials}s{a.jitter}"
        out=output(HERE/(name+".npz"));assert not out.exists()
        np.savez_compressed(out,words=new,w=wt,bits=8)
        save_json(HERE/(name+"_freeze.json"),dict(label="[measured] frozen joint physical dictionary before separate sampled and full rank certificate",designs={name:dict(sha256=sha(out))},sample=list(range(17,2926,61)),source_sha=PINS[PKG/"submission.npz"],law=f.name,law_sha=sha(f),hit=i))
        save_json(DIR/(name+"_model.json"),dict(label="[measured] legal solutions on separate light blocks of the source-only subspace",law=f.name,law_sha=sha(f),hit=i,k=k,save=law["save"],t=t,repaired=[h for h,(x,c) in enumerate(res) if x],tail=dm[1220:].astype(int).tolist(),changed_words=int(np.sum(new!=raw)),
              one_weight=a.one,raw_weight=a.body,proxy=proxy,model="physical_prices_k14t7.npz",masks=[str(x) for x,c in res],source_coeff=[str(c) for x,c in res]))
        print("[measured]",name,"mixed cell objective",proxy,"changed",np.sum(new!=raw),flush=True)
if __name__=="__main__":main()
