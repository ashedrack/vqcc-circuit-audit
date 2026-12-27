# Copyright 2026 Syed Asad Ali. Licensed under Apache-2.0. Credits: Syed Asad Ali, working with a team of AI agents (GPT-6 Astra Pro, Gemini 4 Argon, Fable 5.2, Mythos 5.2 and Opus 5.5), with Claude Science supporting the research.
"""Add one residual-aligned seven-bit projector per group at a time, preserving every original physical primary."""
from partner_seed import *
from relative_learn import refit_factors
from scipy.linalg import cho_factor,cho_solve
def quant(u,ed):
    uu=u/np.linalg.norm(u,axis=-1,keepdims=True)
    return (np.rint(invert(uu.reshape(-1,76),ed)*(64/np.pi)).astype(np.int64)%128).astype(np.uint8)
def unpack(a):
    i,j=np.triu_indices(76);c=np.where(i==j,1.,np.sqrt(2.));r=np.empty((len(a),76,76));r[:,i,j]=r[:,j,i]=a/c;return r
def newrow(p,w,words,bank,ed,R,free):
    B,C=w.shape;F=w.T@p;Y=F@R;fr=F@F.T
    old_u=decoder(words,ed,7);mat=unpack(w@Y);grad=np.einsum('nij,nj->ni',mat,old_u)
    grad-=np.sum(grad*old_u,axis=1,keepdims=True)*old_u
    grad/=np.maximum(np.linalg.norm(grad,axis=1,keepdims=True),1e-15)
    candidates=[bank]
    for amp in (.024,.055,.11,.23,.42):
        candidates.append(quant(old_u+amp*grad,ed));candidates.append(quant(old_u-amp*grad,ed))
    if free:
        packed=unpack(Y)
        val,vec=np.linalg.eigh(packed)
        extra=np.concatenate([vec[:,:,0],vec[:,:,1],vec[:,:,-1],vec[:,:,-2]],axis=0)
        candidates.append(quant(extra,ed))
    candidates=np.unique(np.vstack(candidates),axis=0);v=pack(decoder(candidates,ed,7))
    cov=cho_factor(p@p.T,check_finite=False)
    coeff=cho_solve(cov,p@v.T,check_finite=False).T;normal=v-coeff@p
    norm=np.linalg.norm(normal,axis=1);normsafe=np.maximum(norm,1e-12)
    normed=normal/normsafe[:,None];b=normed@Y.T
    eig,O=np.linalg.eigh(fr);d=b@O
    approx=np.sum(d*d/np.maximum(eig,1.5e-8),axis=1);approx[norm<1e-7]=-1
    idx=np.argsort(-approx)[:38];n=normed[idx];eta=np.sum((n@R)*n,axis=1);proposals=[]
    for ix,s in zip(idx,eta):
        lin=d[ix];hess=eig+s
        # Stationary condition for the exact quartic in the C newly freed copy coefficients.
        low=max(0.,-float(hess.min()))+1e-16;hi=max(.0001,low*2)
        def secular(sr):return np.sum((lin/(hess+sr))**2)-sr
        if secular(low)<0:continue
        while secular(hi)>0:hi=2*hi+.001
        for uu in range(45):
            mid=(low+hi)/2
            if secular(mid)>0:low=mid
            else:hi=mid
        D=-(lin/(hess+hi))@O.T;nn=np.vdot(D,D)
        delta=4*D@b[ix]+2*D@(fr@D)+2*s*nn+nn*nn
        proposals.append((delta,ix,D))
    assert proposals
    delta,idx,D=min(proposals,key=lambda v:v[0]);newfrac=D/norm[idx]
    return candidates[idx],np.vstack((w-coeff[idx,:,None]*newfrac,newfrac)),1e6*float(delta)
def main():
    safe_job();ap=argparse.ArgumentParser();ap.add_argument("--run",type=int,default=1);ap.add_argument("--max-extra",type=int,default=7);ap.add_argument("--sweeps",type=int,default=8);args=ap.parse_args()
    assert 1<=args.max_extra<=7 and (HERE/"extr7b150novel_bound.json").is_file()
    base,prior,s,alt,bank,mass=getdata();ed=base["edges"];startw=base["W7_two"].reshape(8,143,75).astype(np.uint8);w=base["w"].copy();words=startw.copy()
    T=np.load(verify(TARGET),mmap_mode="r");wd=output(DIR/f"learned_partners{args.run}.npz");init=0
    if wd.is_file():
        prev=arrays(wd);assert str(prev["source_sha"])==sha(s);init=int(prev["extra"]);words=prev["words"];w=prev["w"]
    for j in range(init,args.max_extra):
        p=pack(decoder(words.reshape(-1,75),ed,7)).reshape(8,words.shape[1],2926)
        w=refit_factors(p,w,T,args.sweeps);f=w.transpose(0,2,1)@p;F=f.reshape(352,-1);D=F.T@F-T;entry=1e6*np.vdot(D,D);neww=[];nextw=[];expected=entry
        for r in range(8):
            row,ww,diff=newrow(p[r],w[r],words[r],bank[r],ed,D,True)
            tb=np.vstack((words[r],row));pn=pack(decoder(tb,ed,7));ff=ww.T@pn
            prev=f[r];D+=ff.T@ff-prev.T@prev;observed=1e6*np.vdot(D,D)
            assert abs((observed-expected)-diff)<1.5e-5,(observed,expected,diff)
            expected=observed;neww.append(ww);nextw.append(tb)
        w=np.stack(neww);words=np.stack(nextw);extra=j+1
        tmp=output(wd.with_suffix(".tmp.npz"));np.savez_compressed(tmp,words=words,w=w,extra=extra,source_sha=sha(s),mHa2=expected);os.replace(tmp,wd)
        print("[measured] added",extra,"per group entering mHa2",entry,"direct attained",expected,flush=True)
        if extra in [2,5,7]:
            tag=f"res7r{args.run}b{143+extra}";path=output(HERE/(tag+".npz"));assert not path.exists()
            full=np.vstack([prior["angle_words"][:76],words.reshape(-1,75)]).astype(np.uint8)
            np.savez_compressed(path,words=full,w=w,bits=7,edges=ed)
            save_json(HERE/(tag+"_freeze.json"),dict(label="[measured] target-trained extra seven-bit projectors, frozen before independent full and small-sample validation",
                designs={tag:dict(sha256=sha(path))},sample=list(range(17,2926,61)),seed_sha=sha(s),pool_sha=sha(alt),target_sha=PINS[TARGET],
                other_source_sha=sha(SAFE/"package40/submission.npz"),onebody_sha=sha(TR/"seqA_submission_like.npz"),retained_primaries=int(np.all(words[:,:143]==startw,axis=2).sum())))
if __name__=="__main__":main()
