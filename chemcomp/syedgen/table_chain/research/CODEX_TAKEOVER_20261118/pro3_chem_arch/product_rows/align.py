# Copyright 2026 Syed Asad Ali. Licensed under Apache-2.0. Credits: Syed Asad Ali, working with a team of AI agents (GPT-6 Astra Pro, Gemini 4 Argon, Fable 5.2, Mythos 5.2 and Opus 5.5), with Claude Science supporting the research.
"""Restore the two physical error margins separately using aligned copy weights and one-body offsets."""
from physics import *
from scipy.linalg import orthogonal_procrustes
from scipy.optimize import minimize,brentq
from relative_learn import measure,words_to_u
import time
shim.ARM=DIR;shim.PKG=PKG;shim.check_base=lambda:own(PKG/"submission.npz")
sys.modules["schur"]=s
sys.path.insert(0,str(own(SAFE)))
from offsets import OffsetProblem
class Bankable(Exception):pass
def along(seed,end,p,t,cap):
    # The residual matrix is quadratic along a weight line. Evaluate its squared quartic
    # with literal residuals at the endpoints and the two mixed terms in between.
    f0=(seed.transpose(0,2,1)@p).reshape(-1,2926)
    df=((end-seed).transpose(0,2,1)@p).reshape(-1,2926)
    r=f0.T@f0-t;v=f0.T@df;v=v+v.T;zz=df.T@df
    co=np.array([np.vdot(r,r),2*np.vdot(r,v),np.vdot(v,v)+2*np.vdot(r,zz),2*np.vdot(v,zz),np.vdot(zz,zz)])*1e6
    def obj(a):return np.polynomial.polynomial.polyval(a,co)-cap
    if obj(0)<=0:return seed,0
    if obj(1)>0:return None,None
    m=brentq(obj,0.,1.,xtol=1e-13)
    return seed+m*(end-seed),m
def main():
    safe_job();ap=argparse.ArgumentParser();ap.add_argument("tag");ap.add_argument("--name",default="aligned");ap.add_argument("--iters",default=65,type=int)
    args=ap.parse_args();tag=args.tag
    root=output(DIR/"compiled"/tag);comp=json.loads(own(root/"compiled.json").read_text())
    words=arrays(HERE/(tag+".npz"))["words"].astype(np.int64)
    base=arrays(SAFE/"package40/submission.npz");ed=base["tree_edges"];w0=base["W"];h0=base["H2_I"]
    wf=arrays(HERE/(tag+"_fit.npz"))["w"];inp=load_inputs(SAFE/"package40/submission.npz");t=np.load(verify(TARGET),mmap_mode="r")
    p0=pack(words_to_u(base["angle_words"][76:],ed)).reshape(8,143,-1);p=pack(words_to_u(words[76:],ed)).reshape(p0.shape)
    projected=np.linalg.solve(p@p.transpose(0,2,1),(p@p0.transpose(0,2,1))@w0)
    maxlambda=295040795.10/((6662+2*(4029-259+comp["toffolis"]))*427)
    xo=w0.transpose(0,2,1)@p0;xf=wf.transpose(0,2,1)@p
    savepath=output(root/(args.name+".npz"));assert not savepath.exists()
    best=None
    tries=[]
    for label,seed,mode in [("ordinary",w0,"weights"),("projected",projected,"weights"),("copy-factors",projected,"factors")]:
        wr=wf.copy()
        for k in range(8):
            q,_=orthogonal_procrustes(wf[k],w0[k]) if mode=="weights" else orthogonal_procrustes(xf[k].T,xo[k].T)
            wr[k]=wf[k]@q
        w,a=along(seed,wr,p,t,399.9984)
        if w is None:continue
        e2=measure(p,w,t)
        print("[measured] ray",label,"fraction",a,"E2 mHa2",e2,"weight norm change",np.linalg.norm(w-w0),flush=True)
        # Preserve the old offset in X first. The one-body solver then moves on the exact E_gap level set.
        h=h0+(w-w0).sum(axis=1)
        op=OffsetProblem(dict(base,angle_words=words,W=w,H2_I=h),inp)
        op.cap=.019999968;op.gap_goal=3.914898019;op.mode="slack"
        signs=np.sign(h.ravel());signs[signs==0]=-np.sign(op.s[signs==0])
        limits=[(0,None) if v>0 else (None,0) if v<0 else (None,None) for v in signs]
        def fun(x):
            st=op.state(x)
            return st["slack"],st["dpos"]+.5*(op.l*signs+op.s)
        eq=[dict(type="eq",fun=lambda x:op.state(x)["gap"]-op.gap_goal,jac=lambda x:op.state(x)["dgap"]),
            dict(type="ineq",fun=lambda x:1-op.state(x)["e1sq"]/op.cap**2,jac=lambda x:-op.state(x)["de1sq"]/op.cap**2)]
        def cb(x):
            op.state(x)
            if op.best and op.best[0]<maxlambda-2e-7:raise Bankable()
        try:ans=minimize(fun,h.ravel(),method="SLSQP",jac=True,bounds=limits,constraints=eq,callback=cb,options=dict(maxiter=args.iters,ftol=4e-12));op.state(ans.x)
        except Bankable:pass
        print("[measured] offset evaluations",op.n,"best lambda",op.best[0] if op.best else None,"bank BE",maxlambda,flush=True)
        if op.best is None:continue
        val,hv,stats=op.best;hv=hv.reshape(h.shape);m=metric(words,w,hv,ed,inp)
        tries.append(dict(ray=label,blend=a,metrics=m))
        if not ok(m):continue
        if best is None or m["lambda_eff"]<best[0]:best=(m["lambda_eff"],w.copy(),hv.copy(),m)
        if best[0]<maxlambda-1e-8:break
    if best is None:
        save_json(root/(args.name+"_attempts.json"),dict(label="[measured] numerical restoration attempts",trials=tries))
        return
    val,w,h,m=best;tn=6662+2*(4029-259+comp["toffolis"])
    uu=decoder(words[76:],ed,8).reshape(8,143,76)
    np.savez_compressed(savepath,**dict(base,angle_words=words,W=w,H2_I=h,U=uu))
    save_json(root/(args.name+"_physics.json"),dict(label="[measured] physical cap test; resource-price product awaits the actual full circuit verifier",
         physical_caps=ok(m),metrics=m,score_at_measured_TQ=val*tn*427,candidate_sha=sha(savepath),T=tn,Q=427,trials=tries))
    print("[measured] full physics",m,"[modelled] cost",val*tn*427,"bank threshold",maxlambda,flush=True)
if __name__=="__main__":main()
