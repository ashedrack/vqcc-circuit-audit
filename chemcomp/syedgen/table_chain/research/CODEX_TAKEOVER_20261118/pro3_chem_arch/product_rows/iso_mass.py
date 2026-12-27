# Copyright 2026 Syed Asad Ali. Licensed under Apache-2.0. Credits: Syed Asad Ali, working with a team of AI agents (GPT-6 Astra Pro, Gemini 4 Argon, Fable 5.2, Mythos 5.2 and Opus 5.5), with Claude Science supporting the research.
"""Restore both errors on the fixed signed copy masses of the known sparse physical source."""
from natural import *
from scipy.sparse.linalg import LinearOperator,cg

class CopyMassMetric:
    def __init__(self,E,w,h,threshold,reg,mu):
        self.e=E;self.shape=w.shape;self.n=w.size;self.mu=mu;self.reg=reg
        self.masks=[w>threshold,w< -threshold];self.counts=[np.maximum(m.sum(axis=1),1) for m in self.masks]
        p=E.p_pair;g=p@p.swapaxes(1,2);pf=p.reshape(-1,2926)
        self.G=pf@pf.T;self.local=g
        F=w.transpose(0,2,1)@p;self.C=F@F.swapaxes(1,2)
        self.a=h-w.sum(axis=1)
        self.invg=inverse_stack(g,.003)
        self.invc=inverse_stack(self.C+mu*(self.a[:,:,None]*self.a[:,None,:]),reg)
    def project(self,d):
        z=np.zeros_like(d)
        for m,c in zip(self.masks,self.counts):
            x=np.where(m,d,0.);avg=x.sum(axis=1)/c
            z+=np.where(m,x-avg[:,None,:],0.)
        return z
    def apply(self,v):
        d=self.project(v.reshape(self.shape))
        z=(d*self.a[:,None,:]).sum(axis=2)
        f=(self.G@z.ravel()).reshape(z.shape)
        out=(self.local@d)@self.C+self.mu*f[:,:,None]*self.a[:,None,:]+self.reg*d
        return self.project(out).ravel()
    def solve(self,row,steps):
        b=self.project(row.reshape(self.shape)).ravel()
        A=LinearOperator((self.n,self.n),matvec=self.apply,dtype=np.float64)
        def pre(x):
            return self.project((self.invg@self.project(x.reshape(self.shape)))@self.invc).ravel()
        pc=LinearOperator((self.n,self.n),matvec=pre,dtype=np.float64)
        sol,info=cg(A,b,rtol=.003,atol=0.,maxiter=steps,M=pc)
        return self.project(sol.reshape(self.shape)).ravel(),info
def main():
    safe_job();ap=argparse.ArgumentParser();ap.add_argument("tag");ap.add_argument("--name",default="mass");ap.add_argument("--steps",type=int,default=65)
    ap.add_argument("--nit",type=int,default=27);ap.add_argument("--threshold",default=3e-6,type=float);ap.add_argument("--reg",default=.00015,type=float)
    ap.add_argument("--mu",default=.18,type=float);args=ap.parse_args()
    tag=args.tag;root=output(DIR/"compiled"/tag);comp=json.loads(own(root/"compiled.json").read_text())
    words=arrays(HERE/(tag+".npz"))["words"].astype(np.int64);base=arrays(SAFE/"package40/submission.npz")
    ed=base["tree_edges"];w0=base["W"];h0=base["H2_I"];inp=load_inputs(SAFE/"package40/submission.npz");t=np.load(verify(TARGET),mmap_mode="r")
    e=s.SchurActiveFaceEngine(words,ed,w0,h0,inp.ref,t,inp.S,inp.beta_1);e.q_null=e.q_null[:,:0]
    c=CopyMassMetric(e,w0,h0,args.threshold,args.reg,args.mu)
    th=e.pack_vec(w0,h0);tg=np.array([.01999995**2,.01999995**2,3.914898045]);scale=None
    tn=6662+2*(4029-259+comp["toffolis"]);bank=295040795.10/(427*tn)
    best=None
    for i in range(args.nit):
        st=e.eval_state(th);m=st["metrics"];r=target_res(m,tg)
        if scale is None:scale=np.maximum(abs(r),[4e-7,1e-6,.0003])
        merit=np.linalg.norm(r/scale)
        print("[measured] copy masses",i,m["error_1"]*1000,m["error_2"]*1000,m["E_gap"],m["lambda_eff"],merit,flush=True)
        if ok(m) and (best is None or m["lambda_eff"]<best[0]):best=m["lambda_eff"],th.copy()
        if best and (best[0]<bank or merit<1e-6):break
        jac=st["jac"][:3,:w0.size];sol=[c.solve(x,args.steps) for x in jac]
        pj=np.stack([p for p,info in sol]);g=jac@pj.T;sc=np.sqrt(np.diag(g))
        step=-pj.T@(np.linalg.solve(g/sc[:,None]/sc,r/sc)/sc)
        accepted=False
        for j in range(17):
            nt=th.copy();nt[:w0.size]+=(.5**j)*step
            nm=e.eval_state(nt,need_grad=False)["metrics"];v=np.linalg.norm(target_res(nm,tg)/scale)
            if ok(nm) and (best is None or nm["lambda_eff"]<best[0]):best=nm["lambda_eff"],nt.copy()
            if v<merit*(1.-1e-8):th=nt;accepted=True;break
        if not accepted or (best and best[0]<bank):break
    if best is None:return
    val,th=best;w,h=e.unpack_vec(th);m=metric(words,w,h,ed,inp)
    assert ok(m) and abs(val-m["lambda_eff"])<3e-8 and np.max(abs((w-w0).sum(axis=1)))<1e-12
    dst=output(root/(args.name+".npz"));assert not dst.exists();uu=decoder(words[76:],ed,8).reshape(8,143,76)
    np.savez_compressed(dst,**dict(base,angle_words=words,W=w,H2_I=h,U=uu))
    save_json(root/(args.name+"_physics.json"),dict(label="[measured] fixed numerical table, exact official chemistry equations. Cost awaits full official verifier",metrics=m,physical_caps=ok(m),T=tn,Q=427,score_at_measured_TQ=val*tn*427,candidate_sha=sha(dst),source_npz_sha=sha(SAFE/"package40/submission.npz")))
    print("[measured] full physical endpoint",m,"[modelled] cost",val*tn*427,"bank BE",bank,flush=True)
if __name__=="__main__":main()
