# Copyright 2026 Syed Asad Ali. Licensed under Apache-2.0. Credits: Syed Asad Ali, working with a team of AI agents (GPT-6 Astra Pro, Gemini 4 Argon, Fable 5.2, Mythos 5.2 and Opus 5.5), with Claude Science supporting the research.
"""Refine high-cache repairs on two blocks with a linear joint word code that accounts for polarized high products."""
from distributed_high import *
def expanding(xs,n):return uint_matrix(xs,7*n).reshape(len(xs),n,7)@(1<<np.arange(7))
def decode_g(grid,gen,rng,tries):
    n=len(grid);islot=np.arange(n);want=np.argmin(grid,axis=1);packed=packv(want,7);v=np.arange(128)
    rel=np.stack([np.min(np.where((v^want[:,None])&(1<<j),grid,np.inf),axis=1)-grid[islot,want] for j in range(7)],axis=1).ravel()
    keep=(float(grid[:,0].sum()),0,0)
    for tr in range(tries):
        order=np.argsort(-(rel+1e-16)*np.exp(rng.normal(0,.25+.4*tr,len(rel))),kind="stable")
        rows=row_reduce(gen,order);x=c=0;occupied=0
        # row_reduce returned a fully reduced information set. Locate the pivot for each basis row.
        remain=(1<<(n*7))-1
        for val,coef in rows:
            available=val&remain
            if not available:raise ArithmeticError("dependent codeword")
            # The pivot was the most reliable bit not used by a preceding row.
            # With full reduction, earlier pivot bits are zero on all other basis rows.
            br=next(int(j) for j in order if val>>int(j)&1)
            if (packed^x)>>br&1:x^=val;c^=coef
        G=expanding([z for z,co in rows],n).astype(np.uint8)
        for v0,c0 in [(x,c),keep[1:]]:
            curr=expanding([v0],n)[0].astype(np.uint8);actual=float(grid[islot,curr].sum())
            for step in range(11):
                costs=grid[islot,G^curr].sum(axis=1);j=int(np.argmin(costs))
                if costs[j]<actual-2e-10:
                    actual=float(costs[j]);v0^=rows[j][0];c0^=rows[j][1];curr^=G[j];continue
                ix=np.argsort(costs)[:18];aa,bb=np.triu_indices(len(ix),k=1);a=ix[aa];b=ix[bb]
                vals=grid[islot,G[a]^G[b]^curr].sum(axis=1);j=int(np.argmin(vals))
                if vals[j]>=actual-2e-10:break
                ca,cb=int(a[j]),int(b[j]);actual=float(vals[j]);v0^=rows[ca][0]^rows[cb][0];c0^=rows[ca][1]^rows[cb][1];curr^=G[ca]^G[cb]
            if actual<keep[0]:keep=(actual,v0,c0)
    return keep
def main():
    safe_job();ap=argparse.ArgumentParser();ap.add_argument("tag");ap.add_argument("--run",type=int,default=1);ap.add_argument("--steps",type=int,default=48);ap.add_argument("--tries",type=int,default=2)
    ap.add_argument("--kind",choices=["source","joint"],default="source");a=ap.parse_args();rng=np.random.default_rng(632911+a.run)
    assert (HERE/(a.tag+"_bound.json")).is_file();model=json.loads(own(DIR/(a.tag+"_model.json")).read_text());k=model["k"];al=model["alpha"];bt=model["beta"]
    z=arrays(PKG/"submission.npz");raw=z["angle_words"].astype(np.uint8);wt=arrays(SAFE/"a0_floor_weights.npz")["floor_w"];px=prepare_cost(raw,z["tree_edges"],wt,k,a.kind)
    start=arrays(HERE/(a.tag+".npz"))["words"];delm=np.zeros((1232,5),np.uint8);delm[:1220]=(start[:,5*k:5*k+5]^raw[:,5*k:5*k+5])&127
    delm[1220:]=np.asarray(model["tail"],np.uint8)&127;delm=delm.reshape(77,80)
    H=list(map(int,model["high_truth"]));C=list(map(int,model["pure_truth"]));gen,co,vals,st=loader(k,7)
    fc=st["explicit_products"];n=sum(map(len,co));canon={j:ii for ii,g in enumerate(co) for j in g}
    def pol(v):return highpol(v,fc,co)
    def f(h):return float(px[h].reshape(80,128)[np.arange(80),delm[h]].sum())
    ranks=np.array([f(h) for h in range(77)]);startscore=ranks.sum();hist=[];tested={}
    unitrep=sum(1<<(35*q) for q in range(16));plane=lambda h:((al>>h)&1)|(((bt>>h)&1)<<1)
    for it in range(a.steps):
        groups=[h for h in range(5,77) if plane(h)==2]
        odds=np.maximum(ranks[groups]-ranks[groups].min(),.0001)
        aa=int(rng.choice(groups,p=odds/odds.sum()))
        bb=min((h for h in groups if h!=aa),key=lambda h:rng.random()*(1+tested.get(tuple(sorted([aa,h])),0))**2)
        idx=tuple(sorted([aa,bb]));tested[idx]=tested.get(idx,0)+1
        u=H[aa]^H[bb];dif={}
        for i in range(0,n,2):
            dif[1<<i]=fc[canon[i]]["out"] if (u>>(i+1))&1 else 0
            dif[1<<(i+1)]=fc[canon[i+1]]["out"] if (u>>i)&1 else 0
        dif[0]=0
        J=[(x|((x^(dif[c]*unitrep))<<560),c) for x,c in gen]
        cost=np.vstack([px[h].reshape(80,128)[np.arange(80)[:,None],delm[h,:,None]^np.arange(128)] for h in (aa,bb)])
        val,x,c=decode_g(cost,J,rng,a.tries)
        if val>=ranks[aa]+ranks[bb]-1e-8:continue
        move=expanding([x],160)[0].reshape(2,80).astype(np.uint8)
        diff=(x&((1<<35)-1))^pol(H[aa])^pol(H[aa]^c)
        for h,d in zip([aa,bb],move):
            H[h]^=c;C[h]^=diff;delm[h]^=d;ranks[h]=f(h)
        assert abs(ranks[aa]+ranks[bb]-val)<1e-7
        hist.append([it,aa,bb,float(ranks.sum())]);print("[measured] improved",hist[-1],flush=True)
    if not hist:print("[measured] no pair improvement");return
    assert xorcols(H,bt)==xorcols(H,al)==xorcols(C,bt)==xorcols(C,al)==0
    dm=delm.reshape(1232,5);eight=dm|(dm&64)<<1;new=raw.copy().reshape(1220,15,5);new[:,k:]^=eight[:1220,None,:];new=new.reshape(1220,75)
    name=f"prh_{a.tag}_s{a.run}";dst=output(HERE/(name+".npz"));assert not dst.exists();np.savez_compressed(dst,words=new,w=wt,bits=8)
    save_json(HERE/(name+"_freeze.json"),dict(label="[measured] distributed pair-refined word grid frozen before its independent certificate",designs={name:dict(sha256=sha(dst))},sample=list(range(17,2926,61)),source_grid_sha=sha(HERE/(a.tag+".npz")),kind=a.kind))
    model.pop("copyright",None);model.update(high_truth=[str(x) for x in H],pure_truth=[str(x) for x in C],tail=eight[1220:].astype(int).tolist(),changes=int(np.sum(new!=raw)),weighted_cost=float(ranks.sum()),source_grid_sha=sha(dst),repairs=hist)
    save_json(DIR/(name+"_model.json"),model);print("[measured] frozen",name,startscore,float(ranks.sum()),flush=True)
if __name__=="__main__":main()
