# Copyright 2026 Syed Asad Ali. Licensed under Apache-2.0. Credits: Syed Asad Ali, working with a team of AI agents (GPT-6 Astra Pro, Gemini 4 Argon, Fable 5.2, Mythos 5.2 and Opus 5.5), with Claude Science supporting the research.
"""Optimize allocation to fixed-rank groups under permutations realizable with affine address gates."""
from design import *
from scipy.linalg import solve_triangular
from relative_learn import measure,refit_factors
import functools
def low_matrices():
    # Preserve the physical four-address tail and the twelve one-body positions in high block four.
    lo=np.arange(16);F=[]
    for a,b in itertools.permutations((1,2,3),2):
        for c,d in itertools.permutations((4,8,12),2):
            for m,n in itertools.product(range(4),repeat=2):
                cols=[a,b,c|m,d|n];perm=np.array([xorcols(cols,int(j)) for j in lo],np.int64)
                assert len(set(perm))==16 and set(perm[:4])==set(range(4))
                F.append((cols,perm))
    return F
def scorepart(w,G,H):
    fw=[G[i][j]@w[j] for i in range(2) for j in range(2)]
    return sum(np.sum((w[i].T@fw[2*i+j])**2) for i in range(2) for j in range(2))-2*sum(np.sum(w[i]*(H[i]@w[i])) for i in range(2))
def local_fit(g,kt,old,sel,w0,sweeps):
    local=[np.asarray(v,dtype=int) for v in sel];C=w0[0].shape[1]
    G=[[g[np.ix_(r,s)] for s in local] for r in local];H=[kt[np.ix_(r,r)] for r in local]
    ch=[np.linalg.cholesky(G[i][i]) for i in range(2)]
    qg=solve_triangular(ch[0],G[0][1],lower=True,check_finite=False);qg=solve_triangular(ch[1],qg.T,lower=True,check_finite=False).T
    hs=[];f=[]
    for r in range(2):
        z=solve_triangular(ch[r],H[r],lower=True,check_finite=False);hs.append(solve_triangular(ch[r],z.T,lower=True,check_finite=False))
        start=g[np.ix_(local[r],old[r])]@w0[r]
        f.append(solve_triangular(ch[r],start,lower=True,check_finite=False))
    for it in range(sweeps):
        for i,h in enumerate(hs):
            z=(qg if i==0 else qg.T)@f[1-i];a=h-z@z.T
            val,vec=np.linalg.eigh(.5*(a+a.T));f[i]=vec[:,-C:]*np.sqrt(np.maximum(val[-C:],0))
    w=[solve_triangular(ch[j].T,f[j],check_finite=False) for j in range(2)]
    return 1e6*scorepart(w,G,H),w
def load_source(source):
    tag="controlc43" if source=="own43" else "relative44"
    z=arrays(HERE/(tag+".npz"));path=HERE/(tag+"_fit.npz")
    w=arrays(path)["w"] if path.is_file() else z["w"]
    cert=json.loads(own(HERE/(tag+"_bound.json")).read_text())
    assert cert["frozen_sha"]==sha(HERE/(tag+".npz")) and cert["full"]["ranks"][str(8*w.shape[-1])]["lower"]<.015
    edges=z.get("edges")
    if edges is None:edges=arrays(PKG/"submission.npz")["tree_edges"]
    return tag,z["words"].astype(np.uint8),edges,w,cert
def main():
    safe_job();ap=argparse.ArgumentParser();ap.add_argument("source",choices=("own43","d1"));ap.add_argument("--run",type=int,default=1);ap.add_argument("--limit",type=int,default=36);ap.add_argument("--sweeps",type=int,default=3);ap.add_argument("--maxswap",type=int,default=4);args=ap.parse_args()
    assert (DIR/"group_address_prices.json").is_file()
    base,words,ed,w,cert=load_source(args.source);p=pack(decoder(words[76:],ed,8));T=np.load(verify(TARGET),mmap_mode="r")
    w=refit_factors(p.reshape(8,143,-1),w,T,25);old_groups=np.arange(1144).reshape(8,143)
    G=p@p.T;F=(w.transpose(0,2,1)@p.reshape(8,143,-1));R=F.reshape(-1,2926).T@F.reshape(-1,2926)-T;entry=1e6*np.vdot(R,R)
    Z=np.einsum("rbc,rci->rbi",w,F);importance=np.einsum("rbi,rbi->rb",Z,Z).ravel()
    M=low_matrices();records=[]
    print("[measured] fixed-grid reference",base,entry,"bound mHa",1000*cert["full"]["ranks"][str(8*w.shape[-1])]["lower"],flush=True)
    for j in range(1,8):
        split=76+143*j; h,c=divmod(split,16);offset=(j-1)*143;vold=[np.arange(143),np.arange(143,286)]
        sl=np.arange(offset,offset+286);ps=p[sl];g=G[np.ix_(sl,sl)];others=F[[k for k in range(8) if k not in (j-1,j)]].reshape(-1,2926)
        gproj=ps@others.T;kt=(ps@T)@ps.T-gproj@gproj.T
        ww=[w[j-1],w[j]];score0=1e6*scorepart(ww,[[g[np.ix_(r,s)] for s in vold] for r in vold],[kt[np.ix_(r,r)] for r in vold])
        options={}
        local_block=(16*h-76-offset)+np.arange(16)
        for mi,(cols,pm) in enumerate(M):
            for t in range(16):
                where=pm[:c]^t
                new=tuple(sorted(int(a) for a in where))
                if new in options:continue
                changed=sorted(set(new)^set(range(c)))
                if len(changed)>args.maxswap*2:continue
                source_w=np.sum(importance[offset+local_block[changed]])
                selL=np.sort(np.r_[np.setdiff1d(vold[0],local_block),local_block[list(new)]])
                selR=np.setdiff1d(np.arange(286),selL)
                assert len(selL)==143 and len(selR)==143
                options[new]=(float(source_w),mi,t,selL,selR)
        kk=sorted(options.items(),key=lambda x:x[1][0]);tested=[]
        for ids,(loss,mi,t,l,r) in kk[:args.limit]:
            s,wr=local_fit(g,kt,vold,[l,r],ww,args.sweeps);val=entry+s-score0
            tested.append((val,ids,mi,t,len(set(ids)^set(range(c)))//2))
        tested.sort();keep=[]
        for approx,ids,mi,t,nmoves in tested[:7]:
            loss,_,_,l,r=options[ids];s,wr=local_fit(g,kt,vold,[l,r],ww,24)
            keep.append(dict(mHa2=float(entry+s-score0),initial_est=approx,left=list(ids),matrix=M[mi][0],translation=t,nmoved=nmoves))
        keep.sort(key=lambda z:z["mHa2"]);records.append(dict(boundary=j,h=h,cut=c,alternatives=len(options),tested=len(tested),front=keep))
        print("[measured] boundary",j,h,c,"tested",len(tested),"best",[(x["nmoved"],round(x["mHa2"]-entry,5)) for x in keep[:3]],flush=True)
    save_json(DIR/f"group_{args.source}_r{args.run}.json",dict(label="[measured] attainable two-group updates with other groups frozen. Projector union and rank certificate preserved. Joint global implementability measured independently.",entry_mHa2=float(entry),source=base,source_sha=sha(HERE/(base+".npz")),bound=cert["full"]["ranks"][str(8*w.shape[-1])]["lower"],records=records))
if __name__=="__main__":main()
