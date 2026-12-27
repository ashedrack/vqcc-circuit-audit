# Copyright 2026 Syed Asad Ali. Licensed under Apache-2.0. Credits: Syed Asad Ali, working with a team of AI agents (GPT-6 Astra Pro, Gemini 4 Argon, Fable 5.2, Mythos 5.2 and Opus 5.5), with Claude Science supporting the research.
"""Fit a cheaper explicit bilinear product subspace to numerical rotation words, block by block."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"row_importance"))
from common import *
from freeze import curvature
import itertools, argparse
DIR=output(WORK/"product_rows")
sys.path.insert(0,str(own(PKG/"compiler")))
from parity_recover import outer,basis,nullspace
def bits(x):
    while x:
        v=x&-x;x-=v;yield v.bit_length()-1
def xorcols(xs,i):
    y=0
    for j in bits(i):y^=xs[j]
    return y
def uint_matrix(xs,n):
    width=(n+7)//8
    buf=b"".join(int(x).to_bytes(width,"little") for x in xs)
    return np.unpackbits(np.frombuffer(buf,np.uint8).reshape(-1,width),axis=1,bitorder="little")[:,:n]
def loader(k,t,state=None):
    st=state if state is not None else json.loads(own(PKG/"plans"/f"angle_k_{k}.json").read_text())
    cols=[];coords=[];spec=st["explicit_products"]
    for p in spec:
        J=[]
        for l in ("l1","l2"):
            if p[l]:
                J.append(len(cols));cols.append(outer(p[l],p["out"]))
        coords.append(J)
    assert len(basis(cols))==len(cols)
    A=uint_matrix(cols,15*35).T
    forbidden=[i for i in range(15*35) if (i%35)%7>=t]
    cr=nullspace([int.from_bytes(np.packbits(A[i],bitorder="little").tobytes(),"little") for i in forbidden],len(cols))
    def truth(v):
        z=0
        for l in range(16):
            c=0
            for m in range(1,16):
                if (l&m)==m:c^=(v>>(35*(m-1)))&((1<<35)-1)
            for j in range(5):
                val=c>>(7*j)&127
                assert val<1<<t
                z|=val<<((l*5+j)*t)
        return z
    gen=[(truth(xorcols(cols,x)),x) for x in cr]
    for j in range(5*t):gen.append((sum(1<<(j+l*5*t) for l in range(16)),0))
    assert len(basis(a for a,_ in gen))==len(gen)
    af=list(map(int,st["explicit_high_coefficients"]))
    assert len(af)==len(cols)
    truthcoef=[sum(sum(int((h&m)==m) for m in bits(f))%2<<h for h in range(77)) for f in af]
    tv=uint_matrix(truthcoef,77).T
    vals=np.stack([tv[:,q[0]]+(2*tv[:,q[1]] if len(q)>1 else 0) for q in coords],axis=1)
    return gen,coords,vals,st
def row_reduce(gen,priority):
    rows=[list(x) for x in gen];pos=0
    for s in priority:
        m=1<<int(s)
        p=next((j for j in range(pos,len(rows)) if rows[j][0]&m),None)
        if p is None:continue
        rows[pos],rows[p]=rows[p],rows[pos];a,b=rows[pos]
        for i,r in enumerate(rows):
            if i!=pos and r[0]&m:r[0]^=a;r[1]^=b
        pos+=1
        if pos==len(rows):break
    assert pos==len(rows)
    return rows
def angular_cost(raw,importance,k,t):
    n=len(raw);nb=15-k
    full=np.zeros((1232,nb,5),np.uint8);g=np.zeros((1232,nb,5))
    full[:n]=raw[:,5*k:].reshape(n,nb,5);g[:n]=importance[:,5*k:].reshape(n,nb,5)
    masks=np.arange(1<<t)
    if t==7:masks|=(masks&64)<<1
    wd=((full[:,:,:,None]^masks)-full[:,:,:,None]+128)%256-128
    return (g[:,:,:,None]*wd**2).sum(axis=1).reshape(77,16,5,1<<t)*(1e6*(np.pi/128)**2)
def menu(gen,coord,prices,t,rng,trials):
    n=80*t;choices={(0,0)}
    p=prices.reshape(80,-1)
    single=p[:,(1<<np.arange(t))].reshape(-1)
    for it in range(trials):
        order=np.argsort(-(single+1e-19)*np.exp(rng.normal(0,.12+.38*it,n)),kind="stable")
        rows=row_reduce(gen,order); choices.update(map(tuple,rows))
    def evaluate(groups):
        part=uint_matrix([a for a,b in groups],n).reshape(-1,80,t)@(1<<np.arange(t))
        return p[np.arange(80),part].sum(axis=1)
    gs=list(choices);val=evaluate(gs);ordered=[gs[i] for i in np.argsort(val,kind="stable")]
    for (x,u),(y,v) in itertools.combinations(ordered[1:48],2):choices.add((x^y,u^v))
    gs=list(choices);val=evaluate(gs);ix=np.argsort(val,kind="stable")
    gs=[gs[i] for i in ix];val=val[ix]
    rawcc=uint_matrix([b for a,b in gs],max(max(q) for q in coord)+1)
    proj=np.stack([rawcc[:,q[0]]+(2*rawcc[:,q[1]] if len(q)>1 else 0) for q in coord],axis=1)
    return dict(gs=gs,val=val,proj=proj)
def simple(single,syn,v,menu):
    wh=np.flatnonzero(syn==v)
    if len(wh):return float(menu["val"][wh[0]]),int(wh[0])
    return 1e50,-1
def price_drops(drops,blocks,vals,const=None,draw=False):
    d=len(drops);size=1<<(2*d);total=np.zeros(size)
    ss=[]
    for h,b in enumerate(blocks):
        syn=np.zeros(len(b["gs"]),np.uint32);s=0
        for j,p in enumerate(drops):
            syn|=b["proj"][:,p].astype(np.uint32)<<(2*j)
            s|=int(vals[h,p])<<(2*j)
        # All enumerated options are explicit feasible word changes. A missing syndrome costs infinity.
        kinds,ix=np.unique(syn,return_index=True)
        side=np.full(size,1e35)
        side[kinds.astype(int)^s]=b["val"][ix]
        total+=side
        if draw:ss.append((syn,s))
    c0=int(np.argmin(total)) if const is None else int(const)
    if not draw:return float(total[c0]),c0
    moves=[]
    for b,(sy,s) in zip(blocks,ss):
        ix=np.flatnonzero(sy==(s^c0))
        if not len(ix):return None
        moves.append(b["gs"][ix[0]])
    return moves
def freeze_grid(raw,k,t,st,drops,c0,moves,name,wt):
    n=len(raw)
    data=uint_matrix([a for a,cc in moves],80*t).reshape(77,16,5,t)@(1<<np.arange(t))
    change=data.reshape(1232,5).astype(np.uint8)[:n]
    if t==7:change|=(change&64)<<1
    y=raw.copy().reshape(n,15,5);y[:,k:]^=change[:,None,:]
    y=y.reshape(n,75)
    assert np.array_equal(((y>>7)^(y>>6))&1,((raw>>7)^(raw>>6))&1) and np.any(y!=raw)
    p=output(HERE/(name+".npz"));assert not p.exists()
    np.savez_compressed(p,words=y,w=wt,bits=8)
    cfg=dict(k=k,t=t,deleted=list(map(int,drops)),constant=c0,
        original_plan_sha=sha(PKG/"plans"/f"angle_k_{k}.json"),corrections=[str(cc) for a,cc in moves],
        truth_corrections=[str(a) for a,cc in moves],physical_rows=int(np.any(y!=raw,axis=1).sum()))
    save_json(DIR/(name+"_plan_model.json"),dict(label="[modelled] retained explicit product ceiling; numerical word changes fixed",**cfg))
    save_json(HERE/(name+"_freeze.json"),dict(label="[measured] source-only fixed product-subspace dictionary",designs={name:dict(sha256=sha(p))},sample=list(range(17,2926,61)),model=cfg))
def main():
    safe_job();ap=argparse.ArgumentParser();ap.add_argument("k",type=int);ap.add_argument("t",type=int)
    ap.add_argument("--trials",type=int,default=3);ap.add_argument("--tops",type=int,default=18);args=ap.parse_args()
    k,t=args.k,args.t;assert (DIR/"prices.json").is_file() and 1<=t<=5
    z=arrays(PKG/"submission.npz");raw=z["angle_words"].astype(np.uint8);ed=z["tree_edges"];wt=arrays(SAFE/"a0_floor_weights.npz")["floor_w"]
    u=decoder(raw[76:],ed,8).reshape(8,143,76);g=np.zeros_like(raw,float)
    g[76:]=curvature(raw[76:].astype(float)*np.pi/128,u,wt,ed).reshape(-1,75)
    one=decoder(raw[:76],ed,8)
    amp=np.zeros((76,76));amp[:,0]=1.
    for i,(a,b) in enumerate(ed):
        v=amp[:,a].copy()
        g[:76,i]=2*v*v*np.repeat([.52,.22,.11,.025,.18],16)[:76]**2
        amp[:,b]=v*np.sin(raw[:76,i]*np.pi/128);amp[:,a]=v*np.cos(raw[:76,i]*np.pi/128)
    gen,coords,vals,st=loader(k,t);px=angular_cost(raw,g,k,t)
    print("[measured]",k,t,"pure-high and low-bit tangent dimensions",len(gen),len(coords),flush=True)
    rng=np.random.default_rng(4897+k+23*t)
    blocks=[menu(gen,coords,p,t,rng,args.trials) for p in px]
    singles=sorted((price_drops([j],blocks,vals),j) for j in range(len(coords)))
    elite=[j for a,j in singles[:args.tops]]
    x=sorted((price_drops(q,blocks,vals),q) for q in itertools.combinations(elite,2))
    print("[measured]",k,t,"least single and pair modeled angular cost mHa2",singles[:3],x[:3],flush=True)
    group=[(2,i,a) for i,a in enumerate(x[:3])]
    if x[0][0][0]<1e34:
        for d in (3,4):
            parents=[q for a,q in x[:3]]
            variants=set(tuple(sorted((*q,j))) for q in parents for j in elite if j not in q)
            x=sorted((price_drops(q,blocks,vals),q) for q in variants)
            if not x or x[0][0][0]>=1e34:break
            group.append((d,0,x[0]))
    for d,i,((sc,c0),ds) in group:
        if sc>=1e34:continue
        m=price_drops(ds,blocks,vals,c0,True)
        name=f"prod{k}t{t}d{d}i{i}r{args.trials}"
        freeze_grid(raw,k,t,st,ds,c0,m,name,wt)
        print("[measured]",name,"angular proxy",sc,"dropped",ds,flush=True)
if __name__=="__main__":main()
