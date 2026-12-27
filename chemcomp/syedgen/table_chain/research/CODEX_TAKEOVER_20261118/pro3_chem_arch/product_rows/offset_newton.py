# Copyright 2026 Syed Asad Ali. Licensed under Apache-2.0. Credits: Syed Asad Ali, working with a team of AI agents (GPT-6 Astra Pro, Gemini 4 Argon, Fable 5.2, Mythos 5.2 and Opus 5.5), with Claude Science supporting the research.
"""Fit the one-body offset in its physical matrix metric, with an independently feasible two-body tensor."""
from align import *
def value(st,op):
    return np.sqrt(st["gap"]*(-op.K+2*st["slack"]))
def goal_vec(st,cap,gap):
    return np.array([max(0.0,st["e1sq"]-cap**2),st["gap"]-gap])
def correct(op,seed,reg,cap,gap,bank,nit):
    h=seed.copy();G=op.xc@op.xc.T
    ev,U=np.linalg.eigh(G)
    H=(U*(1/(np.maximum(0,ev)+reg)))@U.T
    scale=np.array([2e-6,2e-4])
    best=None
    for i in range(nit):
        st=op.state(h);err=np.sqrt(st["e1sq"])*1000;le=value(st,op);r=goal_vec(st,cap,gap)
        if i<2 or i%8==0:print("[measured] offset",reg,i,err,st["gap"],le,flush=True)
        if st["e1sq"]<.019999988**2 and st["gap"]>3.914898002:
            if best is None or le<best[0]:best=le,h.copy()
            if le<bank or np.linalg.norm(r/scale)<1e-7:break
        jac=np.stack((st["de1sq"],st["dgap"]))
        jh=jac@H;m=jh@jac.T
        sc=np.sqrt(np.diag(m));dv=-jh.T@(np.linalg.solve(m/sc[:,None]/sc,r/sc)/sc)
        # Safeguard the change of eigenvalue matching and the norm of copy offsets.
        prev=np.linalg.norm(r/scale);success=False
        for step in 0.5**np.arange(18):
            h2=h+step*dv;ns=op.state(h2);score=np.linalg.norm(goal_vec(ns,cap,gap)/scale)
            if score<prev*(1-1e-9):
                h=h2;success=True;break
        if not success:break
    return best
def main():
    safe_job();ap=argparse.ArgumentParser();ap.add_argument("tag");ap.add_argument("--name",default="offset_newton");ap.add_argument("--nit",type=int,default=65)
    a=ap.parse_args();root=output(DIR/"compiled"/a.tag);comp=json.loads(own(root/"compiled.json").read_text())
    words=arrays(HERE/(a.tag+".npz"))["words"].astype(np.int64)
    base=arrays(SAFE/"package40/submission.npz");ed=base["tree_edges"];w0=base["W"];h0=base["H2_I"]
    wf=arrays(HERE/(a.tag+"_fit.npz"))["w"];inp=load_inputs(SAFE/"package40/submission.npz");t=np.load(verify(TARGET),mmap_mode="r")
    p0=pack(words_to_u(base["angle_words"][76:],ed)).reshape(8,143,-1);p=pack(words_to_u(words[76:],ed)).reshape(p0.shape)
    projected=np.linalg.solve(p@p.transpose(0,2,1),(p@p0.transpose(0,2,1))@w0)
    tn=6662+2*(4029-259+comp["toffolis"]);bank=295040795.10/(427*tn)
    xo=(w0.transpose(0,2,1)@p0).reshape(352,-1);wanted=xo.T@(h0-w0.sum(axis=1)).ravel()
    best=None
    for label,seed in [("raw",w0),("projected",projected)]:
        end=wf.copy()
        for r in range(8):
            O,_=orthogonal_procrustes(wf[r],w0[r]);end[r]=wf[r]@O
        w,alpha=along(seed,end,p,t,399.9982);assert w is not None
        h=h0+(w-w0).sum(axis=1);op=OffsetProblem(dict(base,angle_words=words,W=w,H2_I=h),inp)
        h=h.ravel();gram=op.xc@op.xc.T;rhs=op.xc@(wanted-op.xc.T@(h-op.s))
        for reg in [.002,.00002,.0000002,.02]:
            start=h+np.linalg.solve(gram+reg*np.eye(352),rhs)
            ans=correct(op,start,reg,.01999996,3.914898025,bank,a.nit)
            if ans is None:continue
            le,x=ans;m=metric(words,w,x.reshape(h0.shape),ed,inp)
            assert ok(m);print("[measured] feasible",label,reg,m,flush=True)
            if best is None or le<best[0]:best=le,w.copy(),x.copy().reshape(h0.shape),m
            if best[0]<bank:break
        if best and best[0]<bank:break
    if best is None:return
    le,w,h,m=best;dst=output(root/(a.name+".npz"));assert not dst.exists()
    uu=decoder(words[76:],ed,8).reshape(8,143,76)
    np.savez_compressed(dst,**dict(base,angle_words=words,W=w,H2_I=h,U=uu))
    save_json(root/(a.name+"_physics.json"),dict(label="[measured] direct full chemistry equations on a single tensor with a certified constructive loader",
              metrics=m,physical_caps=ok(m),T=tn,Q=427,score_at_measured_TQ=le*tn*427,candidate_sha=sha(dst),source_npz_sha=sha(SAFE/"package40/submission.npz")))
    print("[measured] final offset endpoint",m,"[modelled] price",le*tn*427,flush=True)
if __name__=="__main__":main()
