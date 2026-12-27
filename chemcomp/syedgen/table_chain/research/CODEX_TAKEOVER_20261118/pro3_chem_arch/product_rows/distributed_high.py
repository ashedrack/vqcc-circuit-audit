# Copyright 2026 Syed Asad Ali. Licensed under Apache-2.0. Credits: Syed Asad Ali, working with a team of AI agents (GPT-6 Astra Pro, Gemini 4 Argon, Fable 5.2, Mythos 5.2 and Opus 5.5), with Claude Science supporting the research.
"""Distribute the deleted high-cache operand syndromes over low-impact cells while preserving every original product."""
from design import *
from train import packv,unpackv
sys.path.insert(0,str(own(WORK/"high_rows")))
from project import data,cuts,ff,take_xor
def bitpack(vals):
    return int.from_bytes(np.packbits(np.asarray(vals,dtype=np.uint8),bitorder="little").tobytes(),"little")
def highpol(c,spec,coords):
    v=0
    for p,ix in zip(spec,coords):
        if len(ix)==2 and (c>>ix[0])&1 and (c>>ix[1])&1:v^=p["out"]
    return v
def local_menus(gen,px,hs,rng,repeat):
    options=[]
    grid=np.arange(128);n=560
    for h in hs:
        price=px[h].reshape(80,128);best=np.argmin(price,axis=1)
        rel=np.stack([np.min(np.where((grid^best[:,None])&(1<<j),price,np.inf),axis=1)-price[np.arange(80),best] for j in range(7)],axis=1).ravel()
        unique=set(tuple(x) for x in gen)
        for i in range(repeat):
            order=np.argsort(-(rel+1e-17)*np.exp(rng.normal(0,.25+.45*i,n)),kind="stable")
            rows=row_reduce(gen,order);unique.update(map(tuple,rows))
        uu=sorted(unique);truth=unpackv([x for x,c in uu],7)
        val=price[np.arange(80),truth].sum(axis=1)-price[:,0].sum()
        for v,(x,c) in zip(val,uu):
            if c:options.append((max(1e-13,float(v)),h,x,c))
    return sorted(options)
def prepare_cost(raw,ed,w,k,kind):
    if kind=="joint":
        assert k==14
        p=arrays(DIR/"physical_prices_k14t7.npz");return .8*p["c2"]+.2*arrays(DIR/"true_prices_t7.npz")["prices"]+.07*p["c1"]
    g=np.zeros((1220,75));u=decoder(raw[76:],ed,8).reshape(8,143,76)
    g[76:]=curvature(raw[76:].astype(float)*np.pi/128,u,w,ed).reshape(-1,75)
    return angular_cost(raw,g,k,7)
def solve_basis(z,pool,active,rng,jitter):
    piv={};use=[];ordered=pool if not jitter else sorted(pool,key=lambda r:r[0]*np.exp(rng.normal(0,jitter)))
    for v,h,x,c in ordered:
        if h not in active:continue
        f=c;mix=1<<len(use)
        while f:
            k=f.bit_length()-1
            if k not in piv:
                piv[k]=f,mix;use.append((h,x,c));break
            q,a=piv[k];f^=q;mix^=a
        if len(use)>=z.bit_length() and len(piv)>=380:break
    sel=0
    while z:
        v=piv.get(z.bit_length()-1)
        if v is None:return None
        z^=v[0];sel^=v[1]
    corr={h:[0,0] for h in active}
    for j in bits(sel):
        h,x,c=use[j];corr[h][0]^=x;corr[h][1]^=c
    return corr
def offset_dp(cost,sy):
    grid=np.arange(128);val=np.full(128,np.inf);val[0]=0.;backs=[];ix=grid[:,None]^grid
    for row in cost:
        t=val[ix]+row[None,:];best=t.argmin(axis=1);backs.append(best);val=t[grid,best]
    ret=[]
    for lab in reversed(backs):
        v=int(lab[sy]);ret.append(v);sy^=v
    assert not sy;return list(reversed(ret))
def complete(corr,active,beta,hc,ch,st,coord,px):
    delta=np.zeros((77,16,5),np.uint8);new=np.array(ch,np.uint64);cs=[0]*77
    for h in active:
        x,c=corr[h];cs[h]=c;truth=unpackv([x],7)[0].reshape(16,5);delta[h]=truth
        sh=int(sum(int(z)<<(7*j) for j,z in enumerate(truth[0])))^highpol(hc[h],st["explicit_products"],coord)^highpol(hc[h]^c,st["explicit_products"],coord)
        new[h]^=np.uint64(sh)
    needed=int(np.bitwise_xor.reduce(new[ff(beta)]))
    hi=list(sorted(active));grid=np.arange(128)
    for j in range(5):
        cost=np.stack([px[h,:,j][np.arange(16)[:,None],delta[h,:,j,None]^grid].sum(axis=0) for h in hi])
        vv=offset_dp(cost,(needed>>(7*j))&127)
        for h,m in zip(hi,vv):delta[h,:,j]^=m;new[h]^=np.uint64(m<<(7*j))
    assert not int(np.bitwise_xor.reduce(new[ff(beta)]))
    cc=0
    for h in ff(beta):cc^=hc[h]^cs[h]
    assert cc==0
    cost=px.reshape(-1,128)[np.arange(77*80),delta.ravel()].sum()
    return float(cost),delta,cs,new
def main():
    safe_job();a=argparse.ArgumentParser();a.add_argument("k",type=int);a.add_argument("--run",type=int,default=1);a.add_argument("--repeat",type=int,default=2)
    a.add_argument("--ncuts",type=int,default=14);a.add_argument("--keep",type=int,default=2);a.add_argument("--kind",choices=["source","joint"],default="source");args=a.parse_args()
    k=args.k;assert (WORK/"high_rows/prices.json").is_file();base=arrays(PKG/"submission.npz");raw=base["angle_words"].astype(np.uint8);ed=base["tree_edges"]
    wf=arrays(SAFE/"a0_floor_weights.npz")["floor_w"];px=prepare_cost(raw,ed,wf,k,args.kind);rng=np.random.default_rng(237+args.run)
    st,ds,h1,h2,l1,l2,out,ch,tt=data(k,raw);alpha=st["high_cache_plan"]["alpha"];gen,co,vs,_=loader(k,7)
    hc=[sum(((int(h2[h,j])<<ix[0])|((int(h1[h,j])<<ix[1]) if len(ix)>1 else 0)) for j,ix in enumerate(co)) for h in range(77)]
    helper=((raw[::16,:5]>>7)^(raw[::16,:5]>>6))&1
    choices=[]
    for drop in cuts(st,tt):
        beta=xorcols(ds[8:],sum(1<<i for i in drop));active={h for h in ff(beta) if h>=5 and not (alpha>>h)&1}
        if len(active)<4 or np.any(np.bitwise_xor.reduce(helper[ff(beta)],axis=0)):continue
        choices.append((len(active),tuple(drop),beta,active))
    choices.sort(key=lambda u:(-u[0],len(u[1]),u[1]));choices=choices[:args.ncuts]
    assert choices
    allhs=set.union(*[v[3] for v in choices]);pool=local_menus(gen,px,allhs,rng,args.repeat);best=[]
    print("[measured] candidate cache cuts, local moves",[(v[0],v[1]) for v in choices],len(pool),flush=True)
    for n,(nblock,drop,beta,active) in enumerate(choices):
        required=xorcols(hc,beta)
        for rep in range(2):
            sol=solve_basis(required,pool,active,rng,.5*rep)
            if sol is None:continue
            v,delta,cs,nc=complete(sol,active,beta,hc,ch,st,co,px)
            best.append((v,drop,beta,delta,cs,nc))
    best.sort(key=lambda r:r[0]);sig=set()
    for j,(v,drop,beta,delta,cs,nc) in enumerate(best):
        if len(sig)>=args.keep:break
        key=delta.tobytes()
        if key in sig:continue
        sig.add(key);tag=f"dhigh{k}r{args.run}j{len(sig)-1}";dm=delta|(delta&64)<<1
        y=raw.copy().reshape(1220,15,5);y[:,k:]^=dm.reshape(1232,5)[:1220,None,:];y=y.reshape(1220,75)
        dst=output(HERE/(tag+".npz"));assert not dst.exists();np.savez_compressed(dst,words=y,w=wf,bits=8)
        save_json(HERE/(tag+"_freeze.json"),dict(label="[measured] distributed numeric high-plane repair frozen before a new rank certificate",designs={tag:dict(sha256=sha(dst))},sample=list(range(17,2926,61)),source_sha=PINS[PKG/"submission.npz"],kind=args.kind))
        save_json(DIR/(tag+"_model.json"),dict(label="[measured] explicit high coefficients in the source cache with one terminal dimension removed",k=k,alpha=alpha,beta=beta,drop=list(drop),source_plan_sha=sha(PKG/"plans"/f"angle_k_{k}.json"),
           high_truth=[str(h^c) for h,c in zip(hc,cs)],pure_truth=[str(int(v)) for v in nc],tail=dm.reshape(1232,5)[1220:].astype(int).tolist(),changes=int((y!=raw).sum()),weighted_cost=v,source_grid_sha=sha(dst)))
        print("[measured] frozen",tag,"cut",drop,"cost",v,"cells changed",np.sum(y!=raw),flush=True)
if __name__=="__main__":main()
