# Copyright 2026 Syed Asad Ali. Licensed under Apache-2.0. Credits: Syed Asad Ali, working with a team of AI agents (GPT-6 Astra Pro, Gemini 4 Argon, Fable 5.2, Mythos 5.2 and Opus 5.5), with Claude Science supporting the research.
"""Optimize positive per-copy scales at fixed row one-body contractions with exact two-body and gap formulas."""
from fixed_one import *
from scipy.optimize import minimize
def main():
    safe_job();ap=argparse.ArgumentParser();ap.add_argument("tag");ap.add_argument("point");ap.add_argument("--name",default="copy_scale");ap.add_argument("--nit",type=int,default=64);args=ap.parse_args()
    root=output(DIR/"compiled"/args.tag);src=own(root/(args.point+".npz"));old=arrays(src);receipt=json.loads(own(root/(args.point+"_physics.json")).read_text())
    assert sha(src)==receipt["candidate_sha"] and receipt["physical_caps"];Tcount=receipt["T"];Q=receipt["Q"];bank=bank_cost()/(Q*Tcount)
    words=old["angle_words"];edges=old["tree_edges"];w=old["W"];h=old["H2_I"];a=h-w.sum(axis=1);inp=load_inputs(SAFE/"package40/submission.npz")
    m0=metric(words,w,h,edges,inp);assert ok(m0);p=pack(words_to_u(words[76:],edges)).reshape(8,143,-1);f=(w.transpose(0,2,1)@p).reshape(352,-1)
    T=np.load(verify(TARGET),mmap_mode="r");R=f.T@f-T;G=(f@f.T)**2;g=((f@R)*f).sum(axis=1);an=(a*a).ravel();net=w.sum(axis=1).ravel();l=np.abs(w).sum(axis=1).ravel();aa=a.ravel()
    e0=float(np.vdot(R,R));assert abs(e0-m0["error_2"]**2)<1e-13
    l20=M.lambda_h2(w,a);gap0=m0["E_gap"];l1=m0["Lambda"]-l20
    scale=.001
    def evals(y):
        x=1+scale*y;d=scale*y
        if np.min(x)<=0:raise ArithmeticError("nonpositive scale")
        gap=gap0+.5*(an@(1/x-1));dg=-.5*an/x**2
        hnew=x*net+aa
        ll=l1+.25*np.sum(x*(l*l+net*net)+an/x+2*net*aa+2*l*np.abs(hnew))
        dl=.25*(l*l+net*net-an/x**2+2*l*np.sign(hnew)*net)
        le=np.sqrt(gap*(2*ll-gap));de=((ll-gap)*dg+gap*dl)/le
        gp=G@d;ee=e0+2*d@g+d@gp
        return le,de*scale,gap,dg*scale,ee,2*scale*(g+gp)
    cap=.019999986**2;gap_target=3.914898007
    # E1 is invariant. For a source already on its E2 face, retain a tiny feasible interior.
    best=None
    for rad in [2.,12.,45.]:
        start=np.zeros(352) if best is None else best[1].copy()
        def objective(y):v=evals(y);return 100*(v[0]-m0["lambda_eff"]),100*v[1]
        eq=[dict(type="eq",fun=lambda y:1e3*(evals(y)[2]-gap_target),jac=lambda y:1e3*evals(y)[3]),
            dict(type="ineq",fun=lambda y:1e6*(cap-evals(y)[4]),jac=lambda y:-1e6*evals(y)[5])]
        ans=minimize(objective,start,bounds=[(-rad,rad)]*352,method="SLSQP",jac=True,constraints=eq,options=dict(maxiter=args.nit,ftol=2e-11))
        vv=evals(ans.x);ss=np.sqrt(1+scale*ans.x.reshape(a.shape));wc=w*ss[:,None,:];hc=a/ss+wc.sum(axis=1);m=metric(words,wc,hc,edges,inp)
        assert abs(m["error_1"]-m0["error_1"])<3e-10 and abs(vv[0]-m["lambda_eff"])<3e-8 and abs(vv[4]-m["error_2"]**2)<1e-12
        print("[measured] constrained copy scales",rad,ans.nit,ans.message,m,"model price",m["lambda_eff"]*Tcount*Q,flush=True)
        if ok(m) and (best is None or m["lambda_eff"]<best[0]):best=m["lambda_eff"],ans.x.copy(),wc,hc,m
        if best and best[0]<bank-1e-9:break
    if best is None:return
    lv,_,wc,hc,m=best;dst=output(root/(args.name+".npz"));assert not dst.exists();np.savez_compressed(dst,**dict(old,W=wc,H2_I=hc))
    save_json(root/(args.name+"_physics.json"),dict(label="[measured] direct chemistry kernel at fixed one-body contractions with per-copy rescaling",metrics=m,physical_caps=ok(m),T=Tcount,Q=Q,
              score_at_measured_TQ=lv*Tcount*Q,candidate_sha=sha(dst),source_npz_sha=sha(src)))
if __name__=="__main__":main()
