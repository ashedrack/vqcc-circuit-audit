# Copyright 2026 Syed Asad Ali. Licensed under Apache-2.0. Credits: Syed Asad Ali, working with a team of AI agents (GPT-6 Astra Pro, Gemini 4 Argon, Fable 5.2, Mythos 5.2 and Opus 5.5), with Claude Science supporting the research.
"""Discrete weighted row optimization under literal XOR-delta constraints and copy-rank budgets."""
from screens import frozen
from common import *
from refit import measure
from scipy.linalg import solve_triangular
import argparse
import time
import math

def words_to_u(W,edges):
    u=decoder(W,edges,8)
    return u/np.linalg.norm(u,axis=1,keepdims=True)

def refit_factors(p,weight,t,sweeps):
    r,b,c=weight.shape
    chol=np.linalg.cholesky(p@p.transpose(0,2,1))
    q=np.stack([solve_triangular(l,a,lower=True,check_finite=False) for l,a in zip(chol,p)])
    f=chol.transpose(0,2,1)@weight
    cross=(q.reshape(r*b,-1)@q.reshape(r*b,-1).T).reshape(r,b,r,b).transpose(0,2,1,3).copy()
    target=(q@t)@q.transpose(0,2,1)
    for it in range(sweeps):
        for i in range(r):
            idx=[j for j in range(r) if j!=i]
            v=(cross[i,idx]@f[idx]).transpose(1,0,2).reshape(b,-1)
            m=target[i]-v@v.T
            e,V=np.linalg.eigh(.5*(m+m.T))
            f[i]=V[:,-c:]*np.sqrt(np.maximum(e[-c:],0.))
    return np.stack([solve_triangular(l.T,ff,check_finite=False) for l,ff in zip(chol,f)])

def moves(mode):
    # A lower-six-bit common XOR exactly preserves the top-two-bit helper as well as
    # the literal delta at every interior transition of its declared suffix.
    if mode.startswith("release") or mode=="pair44":
        # Rank44 owner D1 source. Release only the specified lanes in batch one;
        # the other four-to-one bit planes and the fully coded tail retain their constraints.
        lanes=int(mode.removeprefix("release")) if mode!="pair44" else 0
        for col in range(15):
            step=1 if col<5 or 5<=col<5+min(lanes,5) or 10<=col<10+max(0,lanes-5) else 2
            for sign in (-1,1):yield ("add",(col,),sign*step)
        if mode=="pair44":
            for j in range(5):
                for da in (-1,1):
                    for db in (-1,1):yield ("pair",(5+j,10+j),(da,db))
    elif mode.startswith("relative"):
        for j in range(5):
            for bit in (1,2,4):
                yield ("xor",tuple(range(5+j,75,5)),bit)
        for col in range(15):
            delta=1 if col<5 else 2
            for sign in (-1,1):yield ("add",(col,),sign*delta)
    elif mode.startswith("prefix"):
        for col in range(15):
            for sign in (-1,1):yield ("add",(col,),sign)
        for j in range(5):
            for bit in (1,2,4):
                yield ("xor",tuple(range(10+j,75,5)),bit)
    else:raise ValueError(mode)

def apply(y,op):
    name,cols,d=op; cols=list(cols)
    if name=="xor":y[:,cols]^=np.uint8(d)
    elif name=="pair":
        original=y[:,cols].copy()
        for col,step in zip(cols,d):apply(y,("add",(col,),step))
        bad=np.any(y[:,cols]==original,axis=1)
        y[np.ix_(bad,cols)]=original[bad]
    else:
        old=y[:,cols].astype(int)
        new=(old+d)%256
        hy=lambda a:((a>>7)^(a>>6))&1
        y[:,cols]=np.where(hy(old)==hy(new),new,old)

def solve_transport(p,inv,w,pn,changed):
    ww=w.copy()
    for r in range(len(p)):
        which=np.flatnonzero(changed[r])
        if not len(which):continue
        co=(pn[r,which]@p[r].T)@inv[r]
        wnew=np.linalg.solve(co[:,which].T,w[r,which])
        ww[r]-=co.T@wnew
        ww[r,which]+=wnew
    return ww

def iteration(W,w,edges,t,mode,it,mcount,eligible=None):
    r,b,c=w.shape; body=W[76:].copy(); n=r*b
    u=words_to_u(body,edges).reshape(r,b,-1)
    p=pack(u)
    w=refit_factors(p,w,t,12)
    G=p@p.transpose(0,2,1); inv=np.linalg.inv(G)
    f=w.transpose(0,2,1)@p
    ff=f.reshape(r*c,-1); dmat=ff.T@ff-t
    start=float(np.vdot(dmat,dmat)*1e6)
    z=w@f; g=(w@(f@dmat))
    # Exact projection of the gradient after preserving its current component in each group.
    g-=((g@p.transpose(0,2,1))@inv)@p
    z2=np.sum(z*z,axis=2)
    s=np.sum(w*w,axis=2)
    ops=list(moves(mode))
    if mcount:ops=ops[:mcount]
    costs=np.full((len(ops),r,b),np.inf)
    dnorm=float(np.linalg.norm(dmat))
    for oi,op in enumerate(ops):
        new=body.copy();apply(new,op)
        u1=words_to_u(new,edges).reshape(r,b,-1)
        ov=(u1@u.transpose(0,2,1))**2
        co=ov@inv
        ci=np.diagonal(co,axis1=1,axis2=2)
        l2=np.maximum(0.,1.-np.sum(co*ov,axis=2))
        ok=(np.abs(ci)>.65)&np.any(new!=body,axis=1).reshape(r,b)
        if eligible is not None:ok&=eligible.reshape(r,b)
        eta=np.where(ok,ci,1.)
        # The missing quadratic residual term is evaluated exactly for the best moves below.
        linear=4*np.sum(pack(u1)*g,axis=2)/eta
        qcost=2*z2*l2/(eta**2)+(s*l2/(eta**2))**2
        costs[oi]=np.where(ok & (l2>1e-14),(linear+qcost-2*s*dnorm*l2/(eta**2))*1e6,np.inf)
    rank=np.argsort(costs.reshape(-1),kind="stable")
    nshort=min(len(rank),max(500,np.count_nonzero(costs<0)),6000)
    idx=rank[:nshort]
    opix,rows=np.divmod(idx,n)
    x=body[rows].copy()
    for oi in np.unique(opix):
        which=opix==oi
        tmp=x[which].copy();apply(tmp,ops[oi]);x[which]=tmp
    pp=pack(words_to_u(x,edges))
    exact=np.full(len(idx),np.inf)
    for group in range(r):
        jj=np.flatnonzero(rows//b==group)
        if not len(jj):continue
        ir=rows[jj]%b
        co=(pp[jj]@p[group].T)@inv[group]
        coeff=co[np.arange(len(jj)),ir]
        zp=pp[jj]-co@p[group]
        a2=np.sum(zp*zp,axis=1); sr=s[group,ir]/(coeff*coeff)
        exact[jj]=1e6*(4*np.sum(zp*g[group,ir],axis=1)/coeff +
            2*z2[group,ir]*a2/(coeff*coeff)+sr*sr*a2*a2+
            2*sr*np.sum((zp@dmat)*zp,axis=1))
    exact[~np.isfinite(costs.reshape(-1)[idx])]=np.inf
    selected=[]; used=set()
    for j in np.argsort(exact):
        row=int(rows[j])
        if exact[j]>=-1e-9:break
        if row not in used:
            selected.append(j);used.add(row)
    chosen=len(selected)
    print("[measured]",mode,it,"start_mHa2",start,"moves_screened",len(ops)*n,"exact_prices",len(idx),
          "distinct_improving",chosen,"best_single_mHa2",float(np.min(exact)),flush=True)
    while selected:
        good=rows[selected]; out=body.copy();out[good]=x[selected]
        pg=pack(words_to_u(out,edges)).reshape(p.shape)
        changed=np.zeros(n,bool);changed[good]=True
        ww=solve_transport(p,inv,w,pg,changed.reshape(r,b))
        value=measure(pg,ww,t)
        if value<start-1.e-8:
            W=W.copy();W[76:]=out
            print("[measured]",mode,it,"simultaneous_accepted",len(good),"transported_mHa2",value,flush=True)
            return W,ww,value,len(good)
        selected=selected[:len(selected)//2]
    return W,w,start,0

def main():
    safe_job()
    a=argparse.ArgumentParser();a.add_argument("mode",choices=["prefix43","relative44","pair44"]+["release"+str(x) for x in (1,2,3,4,5,10)]);a.add_argument("iters",type=int)
    a.add_argument("--moves",type=int,default=0)
    args=a.parse_args();mode=args.mode
    seed="controlc43" if mode=="prefix43" else "relative44"
    zz=arrays(HERE/(seed+".npz")); edges=zz.get("edges")
    if edges is None:edges=arrays(PKG/"submission.npz")["tree_edges"]
    w=arrays(HERE/(seed+"_fit.npz"))["w"] if mode=="prefix43" else zz["w"]
    W=zz["words"].astype(np.uint8);source=W.copy()
    cert=json.loads(own(HERE/(seed+"_bound.json")).read_text())
    rank=str(w.shape[0]*w.shape[-1]);lower=cert["full"]["ranks"][rank]["lower"]
    print("[measured]",mode,"seed rank-relaxed lower mHa",lower*1e3,flush=True)
    t=np.load(verify(TARGET),mmap_mode="r",allow_pickle=False)
    dest=output(HERE/(mode+"_learn.npz"));begin=0
    if dest.exists():
        d=arrays(dest);W=d["words"];w=d["w"];begin=int(d["it"]);assert str(d["seed_sha"])==sha(HERE/(seed+".npz"))
    for it in range(begin+1,begin+args.iters+1):
        W,w,value,count=iteration(W,w,edges,t,mode,it,args.moves)
        assert np.array_equal(W[:76],source[:76])
        assert np.array_equal(((W>>7)^(W>>6))&1,((source>>7)^(source>>6))&1)
        # The free first three batches may change deltas 0..3 only.
        a0=W.reshape(len(W),15,5);a1=source.reshape(len(W),15,5)
        assert np.array_equal(a0[:,4:]^a0[:,3:-1],a1[:,4:]^a1[:,3:-1])
        tmp=output(dest.with_suffix(".tmp.npz"))
        np.savez_compressed(tmp,words=W,w=w,edges=edges,bits=8,it=it,mHa2=value,seed_sha=sha(HERE/(seed+".npz")))
        os.replace(tmp,dest)
        if not count:break
if __name__=="__main__":main()
