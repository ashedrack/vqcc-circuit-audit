# Copyright 2026 Syed Asad Ali. Licensed under Apache-2.0. Credits: Syed Asad Ali, working with a team of AI agents (GPT-6 Astra Pro, Gemini 4 Argon, Fable 5.2, Mythos 5.2 and Opus 5.5), with Claude Science supporting the research.
"""Choose among legal light-cell completions by the exact end-to-end physical costs of each block move."""
from joint_fit import *
from block_score import SourceScore,check,load_inputs
def main():
    safe_job();ap=argparse.ArgumentParser();ap.add_argument("source");ap.add_argument("--seed",default=4,type=int);ap.add_argument("--sweeps",default=1,type=int);ap.add_argument("--trials",type=int,default=3);ap.add_argument("--blocks",type=int,default=72)
    args=ap.parse_args();src=args.source;model=json.loads(own(DIR/(src+"_model.json")).read_text())
    lawpath=own(DIR/model["law"]);law=json.loads(lawpath.read_text());hit=law["hits"][model["hit"]]
    assert law["k"]==14;raw=arrays(PKG/"submission.npz")["angle_words"].astype(np.uint8);start=arrays(HERE/(src+".npz"))["words"]
    stat=arrays(SAFE/"package40/submission.npz");inp=load_inputs(SAFE/"package40/submission.npz")
    current=SourceScore(start,stat,inp);print("[measured] exact starting state",check(current,stat,inp),flush=True)
    px=arrays(DIR/"physical_prices_k14t7.npz");fl=arrays(DIR/"true_prices_t7.npz")["prices"]
    t=model["t"];cols=1<<t
    gen,coord,vals,st=loader(14,t);masks,hs=extra_constraints(st,law["B"],hit["added"]);ker,pick=restrictions(gen,masks)
    m0=[(int(x),int(c)) for x,c in zip(model["masks"],model["source_coeff"])];old=m0.copy()
    order=observe(14,raw);sel=[h for h in reversed(order) if h>=5][:args.blocks]
    rng=np.random.default_rng(3711+args.seed)
    upper=295040795.10/(427*(14720-2*(law["save"]-1)))
    def objective(z):
        # An independent one-dimensional gap repair is priced conservatively; greedy changes
        # maximize the smaller hard-cap margin once the errors meet their targets.
        return (max(z["e2sq"]-399.97,0)*6+max(z["e1sq"]-399.93,0)*.4+
                    .16*z["e2sq"]+.008*z["e1sq"]+max(z["lambda_eff"]-upper+.0003,0)*45+max(3.91490-z["gap"],0)*300)
    change=0;history=[]
    for sweep in range(args.sweeps):
        for step,h in enumerate(sel):
            rows=np.arange(h*16,min(1220,h*16+16))
            prepared=current.prep(rows);cand={m0[h]};sy=sum(((hs[h]&m).bit_count()%2)<<j for j,m in enumerate(masks));part=pick(sy)
            if not sy:cand.add((0,0))
            for om,body in [(0.,1.),(.015,.7),(.065,.95),(.18,.95),(.5,.85)]:
                price=(body*px["c2"][h]+(1-body)*fl[h]+om*px["c1"][h])[...,:cols]
                val,x,c=refine(part,ker,None,price,t,rng,args.trials);cand.add((x,c))
            best=(objective(current.exact),m0[h],None)
            for x,c in cand:
                if (x,c)==m0[h]:continue
                assert all(((hs[h]^c)&ch).bit_count()%2==0 for ch in masks)
                dm=(uint_matrix([x],80*t).reshape(16,5,t)@(1<<np.arange(t))).astype(np.uint8)
                if t==7:dm|=(dm&64)<<1
                nw=raw[rows].copy();nw[:,70:]^=dm[:len(rows)]
                state=current.try_block(rows,nw,prepared);v=objective(state)
                if v<best[0]-1e-8:best=(v,(x,c),nw)
            if best[2] is not None:
                new=current.try_block(rows,best[2],prepared,True);m0[h]=best[1];change+=1
                history.append(dict(sweep=sweep,h=h,state=new));print("[measured] accepted block",sweep,h,new,flush=True)
            if step%20==19:print("[measured] examined blocks",sweep,step+1,flush=True)
        if len(history) and check(current,stat,inp)["error_2"]<=.01999999 and current.exact["e1sq"]<=19.99999**2 and current.exact["gap"]>3.914898 and current.exact["lambda_eff"]<upper:break
    met=check(current,stat,inp);name=f"bfit_{src}_b{args.blocks}g{args.trials}s{args.seed}w{args.sweeps}"
    out=output(HERE/(name+".npz"));assert not out.exists()
    np.savez_compressed(out,words=current.raw,w=arrays(SAFE/"a0_floor_weights.npz")["floor_w"],bits=8)
    save_json(HERE/(name+"_freeze.json"),dict(label="[measured] frozen pre-priced physical block design",designs={name:dict(sha256=sha(out))},sample=list(range(17,2926,61)),source_sha=PINS[PKG/"submission.npz"],source=src))
    tail=uint_matrix([m0[76][0]],80*t).reshape(16,5,t)@(1<<np.arange(t));tail=tail.astype(np.uint8)
    if t==7:tail|=(tail&64)<<1
    q=dict(model);q.pop("copyright",None);q.update(label="[measured] final block design and exact original-weight physical metrics",source=src,source_sha=sha(HERE/(src+".npz")),tail=tail[4:].astype(int).tolist(),masks=[str(x) for x,c in m0],source_coeff=[str(c) for x,c in m0],history=history,metrics=met,changed_words=int(np.sum(current.raw!=raw)))
    save_json(DIR/(name+"_model.json"),q)
    print("[measured] frozen",name,"accepted",change,met,flush=True)
if __name__=="__main__":main()
