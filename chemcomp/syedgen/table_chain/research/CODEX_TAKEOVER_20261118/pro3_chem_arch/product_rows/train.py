# Copyright 2026 Syed Asad Ali. Licensed under Apache-2.0. Credits: Syed Asad Ali, working with a team of AI agents (GPT-6 Astra Pro, Gemini 4 Argon, Fable 5.2, Mythos 5.2 and Opus 5.5), with Claude Science supporting the research.
"""Fit legal word changes in an affine coset of a pre-priced, strictly smaller physical product plan."""
from design import *
def restrict(gen,coords,dropped):
    axes=[i for p in dropped for i in coords[p]];piv={};ker=[]
    for x,c in gen:
        s=sum(((c>>v)&1)<<i for i,v in enumerate(axes))
        while s:
            j=s.bit_length()-1
            if j not in piv:
                piv[j]=(s,x,c);break
            r,a,b=piv[j];s^=r;x^=a;c^=b
        if not s:ker.append((x,c))
    def select(s):
        x=c=0
        while s:
            q=piv.get(s.bit_length()-1)
            if q is None:return None
            r,a,b=q;s^=r;x^=a;c^=b
        return x,c
    return ker,select
def packv(v,t):
    bb=((v[:,None]>>np.arange(t))&1).reshape(-1)
    return int.from_bytes(np.packbits(bb.astype(np.uint8),bitorder="little").tobytes(),"little")
def unpackv(xs,t):
    return (uint_matrix(xs,80*t).reshape(len(xs),80,t)@(1<<np.arange(t))).astype(np.uint8)
def refine(initial,ker,ref,price,t,rng,trials):
    M=1<<t;grid=np.arange(M)
    cost=price.reshape(80,M)
    desired=np.argmin(cost,axis=1);des=packv(desired,t)
    reliability=np.stack([np.min(np.where(((grid[None,:]^desired[:,None])&(1<<b))!=0,cost,np.inf),axis=1)-cost[np.arange(80),desired] for b in range(t)],axis=1).reshape(-1)
    best=(np.inf,0,0)
    for it in range(trials):
        priority=np.argsort(-(reliability+1e-18)*np.exp(rng.normal(0,.22+.18*it,len(reliability))),kind="stable")
        rows=[list(x) for x in ker];pivots=[];pos=0
        for bit in priority:
            m=1<<int(bit);j=next((j for j in range(pos,len(rows)) if rows[j][0]&m),None)
            if j is None:continue
            rows[pos],rows[j]=rows[j],rows[pos];v,b=rows[pos]
            for l,r in enumerate(rows):
                if l!=pos and r[0]&m:r[0]^=v;r[1]^=b
            pivots.append(m);pos+=1
            if pos==len(rows):break
        assert pos==len(rows)
        x,c=initial
        for (a,b),m in zip(rows,pivots):
            if (des^x)&m:x^=a;c^=b
        starts=[(x,c)]
        if best[0]<np.inf:starts.append(best[1:])
        # Simple generator steps and pairs of cheap moves are taken only on actual cost decreases.
        gs=unpackv([a for a,b in rows],t)
        for x,c in starts:
            curr=unpackv([x],t)[0];val=float(cost[np.arange(80),curr].sum())
            for sweep in range(10):
                allval=cost[np.arange(80),gs^curr].sum(axis=1)
                j=int(np.argmin(allval))
                if allval[j]<val-1e-11:
                    val=float(allval[j]);x^=rows[j][0];c^=rows[j][1];curr^=gs[j];continue
                top=np.argsort(allval,kind="stable")[:22]
                a,b=np.triu_indices(len(top),1);a=top[a];b=top[b]
                v2=cost[np.arange(80),gs[a]^gs[b]^curr].sum(axis=1)
                j=int(np.argmin(v2))
                if v2[j]>=val-1e-11:break
                aa=a[j];bb=b[j];x^=rows[aa][0]^rows[bb][0];c^=rows[aa][1]^rows[bb][1];curr^=gs[aa]^gs[bb];val=float(v2[j])
            if val<best[0]:best=(val,x,c)
    return best
def main():
    safe_job();ap=argparse.ArgumentParser()
    ap.add_argument("t",type=int);ap.add_argument("drop",nargs="+",type=int)
    ap.add_argument("--trials",type=int,default=3);ap.add_argument("--run",type=int,default=0)
    ap.add_argument("--const",type=int,default=0);args=ap.parse_args()
    t=args.t;k=14;drops=args.drop;assert len(set(drops))==len(drops) and 2<=len(drops)<=16
    gz=arrays(DIR/"true_prices_t7.npz")["prices"][:,:,:,:1<<t]
    assert (DIR/"prices.json").is_file() and (WORK/"logs/product_exact_crosscheck.log").is_file()
    z=arrays(PKG/"submission.npz");raw=z["angle_words"].astype(np.uint8)
    wt=arrays(SAFE/"a0_floor_weights.npz")["floor_w"]
    gen,co,vals,st=loader(k,t);ker,pick=restrict(gen,co,drops)
    rng=np.random.default_rng(472+args.run)
    allm=[];total=0.
    for h in range(77):
        s=0;pos=0
        for d in drops:
            s|=int(vals[h,d])<<pos;pos+=len(co[d])
        p=pick(s^args.const)
        if p is None:raise ValueError("this deletion has an unavailable high-block syndrome")
        sc,x,c=refine(p,ker,None,gz[h],t,rng,args.trials)
        allm.append((x,c));total+=sc
        if h in (3,38,76):print("[measured] blocks",h+1,"sum of individual predicted physical changes mHa2",total,flush=True)
    name="rsub"+str(t)+"p"+"x".join(map(str,drops))+f"g{args.trials}r{args.run}c{args.const}"
    freeze_grid(raw,k,t,st,drops,args.const,allm,name,wt)
    report=own(HERE/(name+"_freeze.json"))
    dj=json.loads(report.read_text());dj["label"]="[measured] frozen after optimization on the physical tensor within a pre-priced product subspace"
    dj["training_single_cell_model_mHa2"]=total;report.write_text(json.dumps(dj,indent=2)+"\n")
    print("[measured] frozen candidate",name,"effective correction directions",len(ker),"cellwise price mHa2",total,flush=True)
if __name__=="__main__":main()
