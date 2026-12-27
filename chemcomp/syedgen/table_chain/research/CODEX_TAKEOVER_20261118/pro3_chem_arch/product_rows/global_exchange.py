# Copyright 2026 Syed Asad Ali. Licensed under Apache-2.0. Credits: Syed Asad Ali, working with a team of AI agents (GPT-6 Astra Pro, Gemini 4 Argon, Fable 5.2, Mythos 5.2 and Opus 5.5), with Claude Science supporting the research.
"""Rank arbitrary cross-group row exchanges with exact one-group insertion/deletion spectra, then fit both groups."""
from group_addr_search import *
from scipy.linalg import eigvalsh
def topval(matrix,c):
    e=eigvalsh(matrix,subset_by_index=[len(matrix)-c,len(matrix)-1],driver="evr",check_finite=False)
    e=np.maximum(e,0);return float(e@e)
def marginals(p,w,t,limit):
    R,B,C=w.shape;flat=p.reshape(R*B,-1);G=flat@flat.T;PHT=(flat@t)@flat.T;f=w.swapaxes(1,2)@p
    pxf=flat@f.reshape(R*C,-1).T;sumproj=pxf@pxf.T
    rem=np.full(R*B,np.inf);add=np.zeros((R,R*B));xmat=[]
    for r in range(R):
        ids=np.arange(r*B,(r+1)*B);cf=pxf[:,r*C:(r+1)*C];kh=PHT-sumproj+cf@cf.T
        ch=np.linalg.cholesky(G[np.ix_(ids,ids)]);Tq=solve_triangular(ch,kh[ids],lower=True,check_finite=False);base=solve_triangular(ch,Tq[:,ids].T,lower=True,check_finite=False)
        e,U=np.linalg.eigh(.5*(base+base.T));sum0=np.maximum(e[-C:],0)@np.maximum(e[-C:],0)
        uG=U.T@solve_triangular(ch,G[ids],lower=True,check_finite=False);uH=U.T@Tq;uInv=U.T@solve_triangular(ch,np.eye(B),lower=True,check_finite=False)
        # Project onto every leave-one-out subspace by a Householder mapping of its exact dual direction.
        for i,ii in enumerate(ids):
            v=uInv[:,i].copy();v/=np.linalg.norm(v);v[-1]+=np.copysign(1.,v[-1]);v/=np.linalg.norm(v)
            q=v[:-1];eq=e[:-1]*q;part=np.diag(e[:-1])-2*(np.outer(q,eq)+np.outer(eq,q))+4*(np.sum(e*v*v))*np.outer(q,q)
            rem[ii]=1e6*(sum0-topval(part,C))
        outside=np.setdiff1d(np.arange(len(rem)),ids);norm=np.maximum(0,1-np.sum(uG*uG,axis=0));safe=norm>1e-10
        nn=np.sqrt(np.where(safe,norm,1.));b=(uH-e[:,None]*uG)/nn
        d=(np.diag(kh)-2*np.sum(uG*uH,axis=0)+np.sum(e[:,None]*uG*uG,axis=0))/(nn*nn)
        A=np.zeros((B+1,B+1));A[np.arange(B),np.arange(B)]=e
        # Only eigenvalues above rank C can affect the retained mass. Use all B for the final score.
        for j in outside:
            if not safe[j]:continue
            A[:-1,-1]=A[-1,:-1]=b[:,j];A[-1,-1]=d[j]
            add[r,j]=1e6*(topval(A,C)-sum0)
        xmat.append(kh[np.ix_(ids,ids)].copy())
        print("[measured] group",r,"minimum deletion cost",np.min(rem[ids]),"maximum unrestricted insertion gain",add[r].max(),flush=True)
    return G,PHT,f,rem,add
def main():
    safe_job();ap=argparse.ArgumentParser();ap.add_argument("source",choices=["d1","own43"]);ap.add_argument("--run",type=int,default=1);ap.add_argument("--refine",type=int,default=28);ap.add_argument("--sweeps",type=int,default=6);a=ap.parse_args()
    assert (DIR/"global_exchange_prices.json").is_file();tag,raw,ed,w,cert=load_source(a.source)
    T=np.load(verify(TARGET),mmap_mode="r");u=decoder(raw[76:],ed,8);p=pack(u).reshape(*w.shape[:2],-1);w=refit_factors(p,w,T,55);R,B,C=w.shape;entry=measure(p,w,T)
    G,PH,F,loss,gain=marginals(p,w,T,a.refine);helper=(((raw[76:,:5]>>7)^(raw[76:,:5]>>6))&1)@(1<<np.arange(5))
    data=[];g=np.arange(len(helper))//B
    for i in range(R*B):
        ids=np.flatnonzero((g>g[i])&(helper==helper[i]))
        for j in ids:
            value=loss[i]+loss[j]-gain[g[i],j]-gain[g[j],i];data.append((value,int(i),int(j)))
    data.sort();top=[];bygroup={}
    for h,i,j in data:
        pair=(i//B,j//B);v=bygroup.setdefault(pair,[])
        if len(v)<2:v.append((h,i,j))
    fflat=F.reshape(R*C,-1);pf=(p.reshape(R*B,-1)@fflat.T).reshape(R*B,R,C);local={}
    for h,i,j in sorted(set(data[:a.refine]+[k for v in bygroup.values() for k in v])):
        r,s=i//B,j//B
        if (r,s) not in local:
            rows=np.r_[r*B+np.arange(B),s*B+np.arange(B)];g2=G[np.ix_(rows,rows)];ff=pf[rows][:,[k for k in range(R) if k not in (r,s)]].reshape(2*B,-1);kt=PH[np.ix_(rows,rows)]-ff@ff.T
            old=[np.arange(B),B+np.arange(B)];ww=[w[r],w[s]];part=1e6*scorepart(ww,[[g2[np.ix_(v,z)] for z in old] for v in old],[kt[np.ix_(v,v)] for v in old])
            local[r,s]=g2,kt,old,ww,part
        g2,kt,old,ww,val0=local[r,s];l=int(i%B);k=int(j%B)+B;v0=old[0].copy();v1=old[1].copy();v0[l],v1[k-B]=k,l
        val,wr=local_fit(g2,kt,old,[v0,v1],ww,a.sweeps);top.append((entry+val-val0,h,i,j,v0,v1))
    top.sort(key=lambda x:x[0]);results=[]
    for jj,(v,h,i,j,v0,v1) in enumerate(top[:7]):
        r,s=i//B,j//B;g2,kt,old,ww,val0=local[r,s];val,wr=local_fit(g2,kt,old,[v0,v1],ww,32);real=entry+val-val0;results.append(dict(earlier=v,marginal=h,cost=real,pair=[i+76,j+76]))
        if jj<2 and real<entry-1e-5:
            tw=w.copy();tw[r],tw[s]=wr;rows=raw.copy();rows[[i+76,j+76]]=rows[[j+76,i+76]];nm=f"gex{a.source}s{a.run}j{jj}";dst=output(HERE/(nm+".npz"));assert not dst.exists()
            np.savez_compressed(dst,words=rows,w=tw,bits=8,edges=ed)
            save_json(HERE/(nm+"_freeze.json"),dict(label="[measured] reallocation retains all projectors and exchanges two group memberships",parent=tag,source_sha=sha(HERE/(tag+".npz")),designs={nm:dict(sha256=sha(dst))},sample=list(range(17,2926,61)),exchange=[i+76,j+76]))
    results.sort(key=lambda x:x["cost"]);print("[measured] global exchange",a.source,"reference",entry,"eligible",len(data),"least independent prediction",data[:3],"best conditional two groups",results[:4],flush=True)
    save_json(DIR/f"gex_{a.source}_r{a.run}.json",dict(label="[measured] exact one-group leave-one / add-one squared spectral mass, then attained joint two-group entry at fixed six groups. Source guard and equal helper across exchanged addresses.",entry=entry,source_sha=sha(HERE/(tag+".npz")),eligible=len(data),refits=len(top),best=results,rank_lower_mHa=1000*cert["full"]["ranks"][str(R*C)]["lower"]))
if __name__=="__main__":main()
