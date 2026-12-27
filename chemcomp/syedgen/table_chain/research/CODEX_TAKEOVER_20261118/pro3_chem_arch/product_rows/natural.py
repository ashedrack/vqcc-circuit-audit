# Copyright 2026 Syed Asad Ali. Licensed under Apache-2.0. Credits: Syed Asad Ali, working with a team of AI agents (GPT-6 Astra Pro, Gemini 4 Argon, Fable 5.2, Mythos 5.2 and Opus 5.5), with Claude Science supporting the research.
"""Three physical constraints in pair-projector and copy Gram coordinates, with curvature and a line search."""
from restore_caps import *
from incumbent import current as bank_cost
def inverse_stack(matrix,reg):
    ev,U=np.linalg.eigh(matrix)
    return (U*(1/(np.maximum(ev,0)+reg))[...,None,:])@U.swapaxes(-1,-2)
def natural(engine,theta,tg,reg,mu,bank,nit):
    w0,h0=engine.unpack_vec(theta);p=engine.p_pair
    P=inverse_stack(p@p.swapaxes(1,2),.000002)
    F=w0.transpose(0,2,1)@p;g=F@F.transpose(0,2,1)
    a=h0-w0.sum(axis=1)
    B=inverse_stack(g+mu*(a[:,:,None]*a[:,None,:]),reg)
    H=inverse_stack(F.reshape(-1,2926)@F.reshape(-1,2926).T,reg*3+.0002)
    total=theta.size;wsize=w0.size
    def precond(j):
        jw=j[:,:wsize].reshape(-1,*w0.shape)
        jh=j[:,wsize:].reshape(-1,*h0.shape)
        jw=jw+jh[:,:,None,:]
        pw=(P@jw)@B
        pa=(jh.reshape(len(jh),-1)@H*.15).reshape(jh.shape)
        ph=pa+pw.sum(axis=2)
        return np.concatenate((pw.reshape(-1,wsize),ph.reshape(-1,h0.size)),axis=1)
    initial=engine.eval_state(theta,need_grad=False)["metrics"]
    scale=np.array([max(4e-7,abs(initial["e2_sq"]-tg[0])),max(1e-6,abs(initial["e1_sq"]-tg[1])),max(.0003,abs(initial["E_gap"]-tg[2]))])
    best=None;geo=None
    for i in range(nit):
        st=engine.eval_state(theta);m=st["metrics"];res=target_res(m,tg)
        z=np.linalg.norm(res/scale)
        if i<3 or i%12==0:print("[measured] natural",reg,mu,i,m["error_1"]*1e3,m["error_2"]*1e3,m["E_gap"],m["lambda_eff"],z,flush=True)
        if ok(m):
            if best is None or m["lambda_eff"]<best[0]:best=m["lambda_eff"],theta.copy()
            if m["lambda_eff"]<bank or z<1e-7:break
        jac=st["jac"][:3];pj=precond(jac);g=pj@jac.T
        sc=np.sqrt(np.diag(g));step=-pj.T@(np.linalg.solve(g/sc[:,None]/sc,res/sc)/sc)
        accepted=False
        for k in range(16):
            ntheta=theta+step*(.5**k)
            nm=engine.eval_state(ntheta,need_grad=False)["metrics"];v=np.linalg.norm(target_res(nm,tg)/scale)
            if ok(nm) and (best is None or nm["lambda_eff"]<best[0]):best=nm["lambda_eff"],ntheta.copy()
            if v<z*(1-1e-8):
                theta=ntheta;accepted=True;break
        if not accepted or (best and best[0]<bank):break
    return best,theta
def main():
    safe_job();ap=argparse.ArgumentParser();ap.add_argument("tag");ap.add_argument("--nit",type=int,default=85);ap.add_argument("--name",default="natural");ap.add_argument("--from-file",default=None)
    a=ap.parse_args();root=output(DIR/"compiled"/a.tag);comp=json.loads(own(root/"compiled.json").read_text())
    words=arrays(HERE/(a.tag+".npz"))["words"].astype(np.int64);base=arrays(SAFE/"package40/submission.npz")
    ed=base["tree_edges"];w0=base["W"];h0=base["H2_I"]
    if a.from_file:
        z=arrays(root/(a.from_file+".npz"));w0=z["W"];h0=z["H2_I"]
    inp=load_inputs(SAFE/"package40/submission.npz");t=np.load(verify(TARGET),mmap_mode="r")
    e=s.SchurActiveFaceEngine(words,ed,w0,h0,inp.ref,t,inp.S,inp.beta_1);e.q_null=e.q_null[:,:0]
    tg=np.array([.01999993**2,.01999993**2,3.914898055])
    tn=6662+2*(4029-259+comp["toffolis"]);bank=bank_cost()/(427*tn)
    best=None;th0=e.pack_vec(w0,h0)
    for rg,mu in [(.00005,.4),(.000003,2.),(.0008,.2),(.0000005,.6)]:
        ans,last=natural(e,th0,tg,rg,mu,bank,a.nit)
        if ans and (best is None or ans[0]<best[0]):best=ans
        if best and best[0]<bank:break
        if ok(e.eval_state(last,need_grad=False)["metrics"]):break
    if best is None:return
    le,th=best;w,h=e.unpack_vec(th);m=metric(words,w,h,ed,inp);assert ok(m) and abs(le-m["lambda_eff"])<5e-9
    dst=output(root/(a.name+".npz"));assert not dst.exists()
    uu=decoder(words[76:],ed,8).reshape(8,143,76)
    np.savez_compressed(dst,**dict(base,angle_words=words,W=w,H2_I=h,U=uu))
    save_json(root/(a.name+"_physics.json"),dict(label="[measured] full physical metrics at one fixed set of weights. Price awaits complete verification.",
                metrics=m,physical_caps=ok(m),T=tn,Q=427,score_at_measured_TQ=le*tn*427,candidate_sha=sha(dst),source_npz_sha=sha(SAFE/"package40/submission.npz")))
    print("[measured] fixed complete physics",m,"[modelled] score",le*tn*427,flush=True)
if __name__=="__main__":main()
