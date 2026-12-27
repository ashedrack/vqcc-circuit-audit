# Copyright 2026 Syed Asad Ali. Licensed under Apache-2.0. Credits: Syed Asad Ali, working with a team of AI agents (GPT-6 Astra Pro, Gemini 4 Argon, Fable 5.2, Mythos 5.2 and Opus 5.5), with Claude Science supporting the research.
"""Restore the full physical constraints using independent row contractions and rank-43 orthogonal complements."""
from fixed_one import *
from block_score import SourceScore
from relative_learn import refit_factors
from scipy.linalg import null_space,cho_factor,cho_solve
from scipy.optimize import linear_sum_assignment
def contract(sc,b,p):
    hp=sc.hc-sc.unpack(b.ravel()@p.reshape(-1,p.shape[-1]))
    ev,v=np.linalg.eigh(hp)
    _,ix=linear_sum_assignment(-np.abs(sc.v@v))
    R=(sc.v.T*ev[ix])@sc.v-hp
    d=(sc.v@R*sc.v).sum(axis=1)
    mat=R-(v[:,ix]*d)@v[:,ix].T
    grad=2*(p@(mat[sc.ij]*sc.sc))
    return np.vdot(R,R),grad,ev
def repair_b(sc,p,b,a,w,reg,weighted):
    cap=.01999984**2
    gram=p.reshape(-1,2926)@p.reshape(-1,2926).T
    mass=np.sum((np.abs(w)>1e-8)*a[:,None,:]**2,axis=2)
    scale=np.maximum(mass,1e-6) if weighted else np.ones_like(mass)
    fact=cho_factor(gram+np.diag(reg/scale.ravel()),check_finite=False)
    for it in range(12):
        e,grad,ev=contract(sc,b,p)
        if e<=cap+1e-14:break
        d=cho_solve(fact,grad.ravel(),check_finite=False).reshape(b.shape)
        deriv=np.vdot(d,grad)
        if deriv<=0:break
        step=(e-cap+1e-14)/deriv
        for f in [1.,.5,.25,.125]:
            nxt=b-f*step*d
            if contract(sc,nxt,p)[0]<e:
                b=nxt;break
        else:break
    e,grad,ev=contract(sc,b,p)
    return b,e,ev
def main():
    safe_job();ap=argparse.ArgumentParser();ap.add_argument("tag");ap.add_argument("--name",default="fiber");ap.add_argument("--sweeps",default=12,type=int);ap.add_argument("--weight-package",type=int,default=40);args=ap.parse_args()
    tag=args.tag;root=output(DIR/"compiled"/tag);comp=json.loads(own(root/"compiled.json").read_text());k=comp["k"]
    man=json.loads(own(PKG/"manifest.json").read_text());tn=6662+2*(4029-man["loaders"][k]["toffoli_per_call"]+comp["toffolis"]);bank=bank_cost()/(427*tn)
    assert args.weight_package in (40,47,48)
    source=(SAFE/"package40/submission.npz") if args.weight_package==40 else own(PKG.parent/f"package{args.weight_package}"/"submission.npz");z=arrays(source);ww=arrays(HERE/(tag+".npz"))["words"].astype(np.int64);w0=z["W"];ed=z["tree_edges"];a0=z["H2_I"]-w0.sum(axis=1)
    T=np.load(verify(TARGET),mmap_mode="r");inp=load_inputs(source)
    sc=SourceScore(ww,z,inp);p=sc.p.reshape(8,143,2926);b0=np.einsum('rbc,rc->rb',w0,a0);u=decoder(ww[76:],ed,8).reshape(8,143,76)
    print("[measured] source W on new grid",sc.exact,flush=True)
    best=None
    for reg,weighted in [(.03,True),(.002,True),(.1,False),(.5,True)]:
        b,e,ev=repair_b(sc,p,b0.copy(),a0,w0,reg,weighted)
        if e>.01999999**2:continue
        gapgoal=3.914898045
        a=a0*np.sqrt((gapgoal-sc.K+2*np.minimum(ev,0).sum())*2/np.vdot(a0,a0))
        an=(a*a).sum(axis=1);b0new=np.einsum('rbc,rc->rb',w0,a);need=b-b0new
        O=np.stack([null_space(ar.reshape(1,-1)) for ar in a])
        Q=b[:,:,None]*a[:,None,:]/an[:,None,None]
        basevec=np.einsum('rb,rbi->ri',b,p)/np.sqrt(an[:,None]);Tf=T-basevec.T@basevec
        v0=w0@O;vf=refit_factors(p,v0,Tf,args.sweeps)
        for r in range(8):
            mat,_=orthogonal_procrustes(vf[r],v0[r]);vf[r]=vf[r]@mat
        wf=Q+vf@O.transpose(0,2,1)
        for cutoff in [1e-8,1e-5,0]:
            solid=(abs(w0)>cutoff) if cutoff else np.ones_like(w0,bool)
            zz=solid*a[:,None,:];den=(zz*zz).sum(axis=2)
            zz=np.where((den>1e-15)[:,:,None],zz,a[:,None,:]);den=(zz*zz).sum(axis=2)
            ws=w0+(need/den)[:,:,None]*zz
            for mode in ["sparse","full"]:
                D=constrained_ray(ws,a,wf-ws,solid if mode=="sparse" else np.ones_like(w0))
                # Also allow a full projected ray if current support cannot satisfy the factor fit.
                wc,alpha=first_cross(ws,D,p,T)
                if wc is None:continue
                assert np.max(abs(np.einsum('rbc,rc->rb',wc,a)-b))<1e-11
                h=a+wc.sum(axis=1);m=metric(ww,wc,h,ed,inp)
                print("[measured] ray",reg,weighted,cutoff,mode,alpha,m,flush=True)
                assert abs(m["error_1"]-np.sqrt(e))<1e-9 and abs(m["E_gap"]-gapgoal)<3e-9
                if ok(m) and (best is None or best[0]>m["lambda_eff"]):best=(m["lambda_eff"],wc.copy(),h.copy(),m)
                if best and best[0]<bank:break
            if best and best[0]<bank:break
        if best and best[0]<bank:break
    if best is None:print("[measured] no joint endpoint",flush=True);return
    lv,w,h,m=best;dst=output(root/(args.name+".npz"));assert not dst.exists()
    np.savez_compressed(dst,**dict(z,angle_words=ww,W=w,H2_I=h,U=u))
    save_json(root/(args.name+"_physics.json"),dict(label="[measured] direct official physical equations; full executable cost pending",metrics=m,physical_caps=ok(m),T=tn,Q=427,score_at_measured_TQ=lv*tn*427,candidate_sha=sha(dst),source_npz_sha=sha(source)))
    print("[measured] fiber endpoint",lv,"[modelled] score",lv*tn*427,"bank BE",bank,flush=True)
if __name__=="__main__":main()
