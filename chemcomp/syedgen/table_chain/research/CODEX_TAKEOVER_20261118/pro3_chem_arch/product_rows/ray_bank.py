# Copyright 2026 Syed Asad Ali. Licensed under Apache-2.0. Credits: Syed Asad Ali, working with a team of AI agents (GPT-6 Astra Pro, Gemini 4 Argon, Fable 5.2, Mythos 5.2 and Opus 5.5), with Claude Science supporting the research.
"""Restore a small two-body deficit by its exact quartic and close the gap with one-dimensional physical offsets."""
from align import *
from incumbent import current as bank_cost
def first_cross(w,step,p,t):
    f=(w.transpose(0,2,1)@p).reshape(-1,2926);g=(step.transpose(0,2,1)@p).reshape(-1,2926)
    R=f.T@f-t;mix=f.T@g;mix+=mix.T;z=g.T@g
    coeff=1e6*np.array([np.vdot(R,R),2*np.vdot(R,mix),np.vdot(mix,mix)+2*np.vdot(R,z),2*np.vdot(mix,z),np.vdot(z,z)])
    coeff[0]-=19.999935**2
    if coeff[0]<=0:return w.copy(),0.
    roots=np.polynomial.polynomial.polyroots(coeff)
    real=[x.real for x in roots if abs(x.imag)<1e-8 and 0<x.real<2]
    if not real:return None,None
    alpha=float(min(real));return w+alpha*step,alpha
def project_gap(op,x,tgt,in_slope,normalize=False):
    for _ in range(12):
        st=op.state(x);d=st["gap"]-tgt
        if abs(d)<2e-10:return x
        J=np.stack((st["dgap"],st["de1sq"]))
        if in_slope:
            rhs=np.array([d,0]);scale=np.linalg.norm(J,axis=1);jj=J/scale[:,None]
            step=-jj.T@np.linalg.solve(jj@jj.T,rhs/scale)
        else:step=-d*J[0]/(J[0]@J[0])
        for alpha in .5**np.arange(12):
            y=x+alpha*step
            if abs(op.state(y)["gap"]-tgt)<abs(d):x=y;break
        else:return x
    return x
def main():
    safe_job();ap=argparse.ArgumentParser();ap.add_argument("tag");ap.add_argument("--name",default="ray");a=ap.parse_args()
    root=output(DIR/"compiled"/a.tag);comp=json.loads(own(root/"compiled.json").read_text());k=comp["k"]
    man=json.loads(own(PKG/"manifest.json").read_text());tn=6662+2*(4029-man["loaders"][k]["toffoli_per_call"]+comp["toffolis"])
    bank=bank_cost()/(427*tn);words=arrays(HERE/(a.tag+".npz"))["words"].astype(np.int64);base=arrays(SAFE/"package40/submission.npz")
    w0=base["W"];h0=base["H2_I"];ed=base["tree_edges"];p=pack(words_to_u(words[76:],ed)).reshape(8,143,2926)
    inp=load_inputs(SAFE/"package40/submission.npz");t=np.load(verify(TARGET),mmap_mode="r");wf=arrays(HERE/(a.tag+"_fit.npz"))["w"]
    for j in range(8):
        O,_=orthogonal_procrustes(wf[j],w0[j]);wf[j]=wf[j]@O
    best=None;history=[]
    for name,step in [("original support",(wf-w0)*(abs(w0)>1e-8)),("full",wf-w0),("soft",(wf-w0)*np.minimum(1,abs(w0)/.0005+.08))]:
        w,f=first_cross(w0,step,p,t)
        if w is None:continue
        e2=measure(p,w,t);assert abs(e2-19.999935**2)<1e-5
        for mix in [0,1,.5]:
            seed=h0+mix*(w-w0).sum(axis=1);op=OffsetProblem(dict(base,angle_words=words,W=w,H2_I=seed),inp)
            for keep in [False,True]:
                h=project_gap(op,seed.ravel().copy(),3.914898050,keep);st=op.state(h)
                approx=np.sqrt(st["gap"]*(-op.K+2*st["slack"]))
                print("[measured] ray",name,f,mix,keep,"e1,e2 mHa2",st["e1sq"]*1e6,e2,"gap",st["gap"],"lambda",approx,flush=True)
                if st["e1sq"]>.01999999**2 or st["gap"]<=3.914898:continue
                h=h.reshape(h0.shape);met=metric(words,w,h,ed,inp);assert ok(met) and abs(met["lambda_eff"]-approx)<1e-8
                if best is None or met["lambda_eff"]<best[0]:best=met["lambda_eff"],w.copy(),h.copy(),met
                if best[0]<bank:break
            if best and best[0]<bank:break
        if best and best[0]<bank:break
    if not best:return
    lv,w,h,m=best;dst=output(root/(a.name+".npz"));assert not dst.exists()
    np.savez_compressed(dst,**dict(base,angle_words=words,W=w,H2_I=h,U=decoder(words[76:],ed,8).reshape(8,143,76)))
    save_json(root/(a.name+"_physics.json"),dict(label="[measured] direct complete official chemistry equations on single frozen NPZ. Cost awaits executable verification.",metrics=m,physical_caps=ok(m),T=tn,Q=427,score_at_measured_TQ=lv*tn*427,candidate_sha=sha(dst),source_npz_sha=sha(SAFE/"package40/submission.npz")))
    print("[measured] physical endpoint",m,"[modelled] score",lv*tn*427,"bank_BE",bank,flush=True)
if __name__=="__main__":main()
