# Copyright 2026 Syed Asad Ali. Licensed under Apache-2.0. Credits: Syed Asad Ali, working with a team of AI agents (GPT-6 Astra Pro, Gemini 4 Argon, Fable 5.2, Mythos 5.2 and Opus 5.5), with Claude Science supporting the research.
"""Fit the cheaper physical table on an exact gap surface with joint sparse weight and offset directions."""
from natural import *
from scipy.optimize import minimize
from fixed_one import constrained_ray
class FeasibleGain(Exception):pass
def to_wa(e,j):
    gw,gh=e.unpack_vec(j);return gw+gh[:,None,:],gh
def gap_info(e,w,a):
    ev,v=np.linalg.eigh(e.build_h1p(w,a));g=e.e_upper-e.ecore+e.electrons*e.beta-2*np.minimum(ev,0).sum()+.5*np.vdot(a,a)
    grad=e._pullback_h1p((v*(np.sign(ev)-1))@v.T,w,a,add_ga=a)
    return g,to_wa(e,grad)
def pin(e,w,a,tg):
    g,gr=gap_info(e,w,a);A=np.vdot(a,a);q=np.sqrt(1+2*(tg-g)/A)
    wp=w/q;ap=a*q
    return wp,ap,e.pack_vec(wp,ap+wp.sum(axis=1)),q,gr
def directions(e,w,a,wf,tg,rad):
    p=e.p_pair;F=w.swapaxes(1,2)@p;flat=F.reshape(-1,2926);C=F@F.swapaxes(1,2);G=p@p.swapaxes(1,2);cc=flat@flat.T
    cf=cho_factor(cc+.00015*np.eye(len(cc)),check_finite=False);glob=flat@p.reshape(-1,2926).T
    wp,ap,th,q,_=pin(e,w,a,tg);st=e.eval_state(th);ga=[]
    for v in [st["jac"][0],st["jac"][1],st["grad"]-st["jac"][2]*(st["metrics"]["Lambda"]-tg)/st["metrics"]["lambda_eff"]]:
        ga.append(to_wa(e,v))
    vals=[];widths=[];vecs=[]
    def add(dw,da):
        n=np.sqrt(np.vdot(dw,dw)+np.vdot(da,da)); 
        if n<1e-15:return
        dw=dw/n;da=da/n;df=(dw.swapaxes(1,2)@p).reshape(-1,2926);cross=flat@df.T
        dh=(np.sum(dw*a[:,None,:]+w*da[:,None,:],axis=2).ravel()@p.reshape(-1,2926))
        mag=np.sqrt(max(0,2*(np.vdot(cc,df@df.T)+np.einsum("ij,ji",cross,cross)))+np.vdot(dh,dh)+1.e-7)
        amount=min(.5,rad/mag);v=np.r_[dw.ravel(),da.ravel()]
        if any(abs(v@other)>1.-1e-8 for other in vecs):return
        vecs.append(v);widths.append(amount);vals.append((dw*amount,da*amount))
    def neutral(dw):
        need=np.sum(dw*a[:,None,:],axis=2).ravel()
        return -cho_solve(cf,glob@need,check_finite=False).reshape(a.shape)
    for threshold in (0.,.00002):
        support=(abs(w)>threshold) if threshold else np.ones(w.shape,bool)
        ray=(wf-w)*support;zero=np.zeros_like(a);add(ray,zero);add(ray,neutral(ray));add(constrained_ray(w,a,ray,support),zero)
        for reg in (.00001,.0005):
            ig=inverse_stack(G,reg);ic=inverse_stack(C+.13*a[:,:,None]*a[:,None,:],reg)
            for jj,(jw,ja) in enumerate(ga):
                dw=(ig@(jw*support))@ic;dw*=support
                add(dw,zero);add(dw,neutral(dw))
                if reg<.0001:add(constrained_ray(w,a,dw/max(1.,np.linalg.norm(dw)),support),zero)
    for jw,ja in ga[1:]:
        add(np.zeros_like(w),cho_solve(cf,ja.ravel(),check_finite=False).reshape(a.shape))
        add(np.zeros_like(w),ja)
    return np.stack([x.ravel() for x,y in vals]),np.stack([y.ravel() for x,y in vals])
from scipy.linalg import cho_factor,cho_solve,orthogonal_procrustes
def main():
    safe_job();ap=argparse.ArgumentParser();ap.add_argument("tag");ap.add_argument("--name",default="pinned");ap.add_argument("--nit",default=90,type=int);ap.add_argument("--rounds",default=2,type=int);ap.add_argument("--rad",default=.003,type=float);ap.add_argument("--from-file");ap.add_argument("--neighbors",action="store_true");ap.add_argument("--neighbors-only",action="store_true")
    a0=ap.parse_args();tag=a0.tag;root=output(DIR/"compiled"/tag);comp=json.loads(own(root/"compiled.json").read_text())
    z=arrays(SAFE/"package40/submission.npz");ed=z["tree_edges"];words=arrays(HERE/(tag+".npz"))["words"].astype(np.int64);weights=arrays(root/(a0.from_file+".npz")) if a0.from_file else z
    w=weights["W"].copy();a=(weights["H2_I"]-w.sum(axis=1)).copy()
    wt=arrays(HERE/(tag+"_fit.npz"));assert float(wt["mHa2"])<=19.99999**2 and str(wt["source_sha"])==sha(HERE/(tag+".npz"))
    L=4029-259+comp["toffolis"];T=6662+2*L;bank=bank_cost()/(427*T);tg=3.914898035;cap=19.99994**2
    inp=load_inputs(SAFE/"package40/submission.npz");tar=np.load(verify(TARGET),mmap_mode="r");best=None
    for roundno in range(a0.rounds):
        e=s.SchurActiveFaceEngine(words,ed,w,a+w.sum(axis=1),inp.ref,tar,inp.S,inp.beta_1);e.q_null=e.q_null[:,:0]
        wf=wt["w"].copy()
        for j in range(8):
            o,_=orthogonal_procrustes(wf[j],w[j]);wf[j]=wf[j]@o
        if a0.neighbors or a0.neighbors_only:
            from transfer_faces import transferred
            D,A=transferred(DIR/"compiled",own,arrays,w,a)
            if not a0.neighbors_only:
                d2,a2=directions(e,w,a,wf,tg,a0.rad);D=np.vstack((D,d2));A=np.vstack((A,a2))
        else:D,A=directions(e,w,a,wf,tg,a0.rad)
        zero=np.zeros(len(D));cache={};small=[1e50,None,None];neval=0
        def evaluate(x):
            nonlocal best,neval
            if "x" in cache and np.array_equal(cache["x"],x):return cache["v"]
            ww=w+(x@D).reshape(w.shape);aa=a+(x@A).reshape(a.shape);den=np.vdot(aa,aa)
            wp,ap,th,q,gr=pin(e,ww,aa,tg);st=e.eval_state(th);m=st["metrics"];assert abs(m["E_gap"]-tg)<3e-9
            gp=D@gr[0].ravel()+A@gr[1].ravel();dq=(-gp+(1-q*q)*(A@aa.ravel()))/(q*den)
            grads=[]
            for jv in [st["grad"],st["jac"][0],st["jac"][1]]:
                jw,ja=to_wa(e,jv)
                grads.append((D@jw.ravel())/q+q*(A@ja.ravel())+dq*(np.vdot(ja,aa)-np.vdot(jw,ww)/(q*q)))
            vals=np.array([100*(m["lambda_eff"]-bank),1.e6*m["e2_sq"]-cap,1.e6*m["e1_sq"]-cap]);J=np.stack(grads)*np.array([100.,1e6,1e6])[:,None]
            merit=max(0,vals[1],vals[2])+max(0,.02*vals[0])
            if merit<small[0]:small[:]=[merit,wp.copy(),ap.copy()]
            if ok(m) and (best is None or m["lambda_eff"]<best[0]):
                best=(m["lambda_eff"],wp.copy(),ap.copy());print("[measured] feasible projected iterate",roundno,neval,m["lambda_eff"],m["e1_sq"]*1e6,m["e2_sq"]*1e6,flush=True)
                if best[0]<bank-1e-10:raise FeasibleGain()
            neval+=1;cache.update(x=x.copy(),v=(vals,J));return vals,J
        try:
            v,j=evaluate(zero);xs=np.arange(len(D))%3-1.;xs=xs/max(1,np.linalg.norm(xs));eps=2e-5;vp,_=evaluate(xs*eps);vm,_=evaluate(-xs*eps)
            slope=(vp-vm)/(2*eps);analytic=j@xs
            # At zeros of signed weights the Lambda subgradient may differ. Both physical cap derivatives are smooth here.
            assert np.allclose(slope[1:],analytic[1:],rtol=.001,atol=7e-4),(slope,analytic)
            print("[measured] gap-pinned reduced fit",roundno,len(D),v,slope,analytic,flush=True)
            cons=[dict(type="ineq",fun=lambda x:-evaluate(x)[0][1:],jac=lambda x:-evaluate(x)[1][1:])]
            bounds=[(-3.,3.)]*len(D)
            # First find the smallest smooth coordinate move restoring both error caps.
            # The non-smooth LCU objective only becomes active after this phase.
            feas=minimize(lambda x:(.5*np.vdot(x,x),x),zero,jac=True,method="SLSQP",constraints=cons,bounds=bounds,options=dict(maxiter=a0.nit,ftol=1e-10))
            vd=evaluate(feas.x)[0];print("[measured] smooth feasibility phase",roundno,feas.message,feas.nit,vd,flush=True)
            if max(vd[1:])>1e-6:
                def restore(x):
                    vv,jj=evaluate(x);d=np.maximum(0,vv[1:]);return .5*(d@d)+.000002*(x@x),d@jj[1:]+.000004*x
                rer=minimize(restore,feas.x,jac=True,method="L-BFGS-B",bounds=bounds,options=dict(maxiter=a0.nit,ftol=1e-15))
                start=rer.x if restore(rer.x)[0]<restore(feas.x)[0] else feas.x
                print("[measured] squared cap restoration",roundno,evaluate(start)[0],flush=True)
            else:start=feas.x
            opt=minimize(lambda x:(evaluate(x)[0][0],evaluate(x)[1][0]),start,jac=True,method="SLSQP",constraints=cons,bounds=bounds,options=dict(maxiter=a0.nit,ftol=2e-9))
            print("[measured] projected fit exit",roundno,opt.message,opt.nit,neval,evaluate(opt.x)[0],flush=True)
        except FeasibleGain:break
        if best:w,a=best[1:]
        elif small[1] is not None:w,a=small[1:]
        else:break
    if best is None:print("[measured] no physical endpoint",flush=True);return
    lv,w,a=best;h=a+w.sum(axis=1);m=metric(words,w,h,ed,inp);assert ok(m) and abs(m["lambda_eff"]-lv)<3e-9
    dst=output(root/(a0.name+".npz"));assert not dst.exists();np.savez_compressed(dst,**dict(z,W=w,H2_I=h,angle_words=words,U=decoder(words[76:],ed,8).reshape(8,143,76)))
    save_json(root/(a0.name+"_physics.json"),dict(label="[measured] joint sparse-subspace fit on the exact physical gap surface. Cost requires formal verification.",metrics=m,physical_caps=ok(m),T=T,Q=427,L=L,score_at_measured_TQ=lv*T*427,candidate_sha=sha(dst),source_npz_sha=sha(SAFE/"package40/submission.npz")))
    print("[measured] exact official equations",m,"[modelled] cost",lv*T*427,flush=True)
if __name__=="__main__":main()
