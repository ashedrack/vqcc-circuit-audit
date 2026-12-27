# Copyright 2026 Syed Asad Ali. Licensed under Apache-2.0. Credits: Syed Asad Ali, working with a team of AI agents (GPT-6 Astra Pro, Gemini 4 Argon, Fable 5.2, Mythos 5.2 and Opus 5.5), with Claude Science supporting the research.
"""Fit the high parity and its light-block repairs jointly, using free parity directions in the syndrome solve."""
from distributed_high import *
from cachelib import HIGH_BITS,FULL,helper_vectors
def affine(eq,n):
    cb={}
    for r,t in eq:
        while r:
            j=r.bit_length()-1
            if j not in cb:cb[j]=(r,t);break
            v,y=cb[j];r^=v;t^=y
        if not r and t:return None,[]
    x=0
    for j,(r,y) in sorted(cb.items()):
        if ((r&x).bit_count()&1)!=y:x|=1<<j
    return x,nullspace([r for r,y in eq],n)
def mode_basis(v,piv,actions,item):
    ans=1<<len(actions)
    while v:
        j=v.bit_length()-1
        if j not in piv:
            piv[j]=v,ans;actions.append(item);return
        d,ix=piv[j];v^=d;ans^=ix
def joint_solve(hc,ch,st,co,nc,base,free,active,pool,rng,jitter,pure):
    N=nc+35 if pure else nc;vbase=[c|(int(q)<<nc) if pure else c for c,q in zip(hc,ch)]
    z=xorcols(vbase,base);piv={};actions=[]
    for v in free:mode_basis(xorcols(vbase,v),piv,actions,(-1,v,0))
    rows=[i for i in pool if i[1] in active]
    if jitter:rows.sort(key=lambda a:a[0]*np.exp(rng.normal(0,jitter)))
    for val,h,x,c,pure_s in rows:
        sy=c|(pure_s<<nc) if pure else c
        mode_basis(sy,piv,actions,(h,x,c))
        if len(piv)>=N:break
    use=0
    while z:
        d=piv.get(z.bit_length()-1)
        if d is None:return None
        z^=d[0];use^=d[1]
    beta=base;corr={h:[0,0] for h in active}
    for j in bits(use):
        h,x,c=actions[j]
        if h<0:beta^=x
        else:corr[h][0]^=x;corr[h][1]^=c
    assert all(beta>>h&1 for h in active)
    return beta,corr
def main():
    safe_job();ap=argparse.ArgumentParser();ap.add_argument("k",type=int);ap.add_argument("--run",type=int,default=2);ap.add_argument("--trials",type=int,default=14);ap.add_argument("--repeat",type=int,default=3)
    ap.add_argument("--kind",choices=["source","joint"],default="source");ap.add_argument("--keep",type=int,default=3);args=ap.parse_args()
    k=args.k;assert (WORK/"high_rows/prices.json").is_file() and (HERE/"dhigh14r1j0_bound.json").is_file()
    b=arrays(PKG/"submission.npz");raw=b["angle_words"].astype(np.uint8);ed=b["tree_edges"];w=arrays(SAFE/"a0_floor_weights.npz")["floor_w"]
    st,ds,h1,h2,l1,l2,out,ch,tt=data(k,raw);alpha=st["high_cache_plan"]["alpha"];gen,co,vals,_=loader(k,7);nc=sum(map(len,co))
    hc=[sum((int(h2[h,j])<<ix[0])|((int(h1[h,j])<<ix[1]) if len(ix)>1 else 0) for j,ix in enumerate(co)) for h in range(77)]
    px=prepare_cost(raw,ed,w,k,args.kind);rng=np.random.default_rng(1037+11*args.run)
    hs=[h for h in range(5,77) if not (alpha>>h)&1];eq=[(v,0) for v in [FULL,*HIGH_BITS,*helper_vectors(raw),1<<76]]
    cheap=np.array([np.mean(np.min(px[h,...,1:8],axis=-1)) for h in hs])
    p0=local_menus(gen,px,hs,rng,args.repeat)
    pol=lambda c:highpol(c,st["explicit_products"],co)
    hemi={h:pol(hc[h]) for h in hs};plook={}
    def vpolar(h,c):
        x=(h,c)
        if x not in plook:plook[x]=pol(hc[h]^c)^hemi[h]
        return plook[x]
    pool=[(v,h,xx,c,(xx&((1<<35)-1))^vpolar(h,c)) for v,h,xx,c in p0]
    best=[];print("[measured] independent high parity search",k,nc,"paid columns",len(pool),flush=True)
    for tr in range(args.trials):
        cnt=min(len(hs),[12,17,23,28,9,20][tr%6])
        noise=rng.uniform(.55,1.45,len(hs)) if tr%2 else rng.uniform(.08,2.2,len(hs))
        order=np.argsort(np.maximum(cheap-cheap.min(),0)*noise+rng.uniform(0,.12*max(.00001,cheap.std()),len(hs)))
        active={hs[i] for i in order[:cnt]}
        x,free=affine(eq+[(1<<h,1) for h in active],77)
        if x is None:continue
        for pure in (False,True):
            result=joint_solve(hc,ch,st,co,nc,x,free,active,pool,rng,(tr%3)*.3,pure)
            if result is None:continue
            beta,corr=result;cost,delta,cs,nnew=complete(corr,active,beta,hc,ch,st,co,px)
            best.append((cost,delta,cs,nnew,beta,sorted(active),pure))
        print("[measured] trial",tr,"best weighted angular cost",min((z[0] for z in best),default=None),flush=True)
    best.sort(key=lambda q:q[0]);seen=set()
    for cost,delta,cs,newc,beta,active,pure in best:
        key=delta.tobytes()
        if key in seen:continue
        if len(seen)>=args.keep:break
        tag=f"lhigh{k}r{args.run}j{len(seen)}";seen.add(key);dm=delta|((delta&64)<<1)
        y=raw.copy().reshape(1220,15,5);y[:,k:]^=dm.reshape(1232,5)[:1220,None,:];y=y.reshape(1220,75)
        dst=output(HERE/(tag+".npz"));assert not dst.exists();np.savez_compressed(dst,words=y,w=w,bits=8)
        save_json(HERE/(tag+"_freeze.json"),dict(label="[measured] numerical dictionary for a new jointly learned high parity and explicit repairs, frozen before bound",designs={tag:dict(sha256=sha(dst))},sample=list(range(17,2926,61)),source_sha=PINS[PKG/"submission.npz"],kind=args.kind))
        save_json(DIR/(tag+"_model.json"),dict(label="[measured] numerical high functions in the stated intersection; actual gate synthesis pending physical admission",k=k,alpha=alpha,beta=beta,active=active,pure_in_ranking=pure,
            high_truth=[str(h^c) for h,c in zip(hc,cs)],pure_truth=[str(int(v)) for v in newc],tail=dm.reshape(1232,5)[1220:].astype(int).tolist(),changes=int((y!=raw).sum()),weighted_cost=cost,source_grid_sha=sha(dst)))
        print("[measured] frozen",tag,active,cost,"cells",np.sum(y!=raw),flush=True)
if __name__=="__main__":main()
