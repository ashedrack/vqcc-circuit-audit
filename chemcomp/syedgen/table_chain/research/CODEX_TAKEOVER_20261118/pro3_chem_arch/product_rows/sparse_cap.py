# Copyright 2026 Syed Asad Ali. Licensed under Apache-2.0. Credits: Syed Asad Ali, working with a team of AI agents (GPT-6 Astra Pro, Gemini 4 Argon, Fable 5.2, Mythos 5.2 and Opus 5.5), with Claude Science supporting the research.
"""Project the physical constraints in a copy-Gram metric on the source weight support, including an explicit normalization target."""
from iso_mass import *
from incumbent import current as bank_cost
class SparseMetric:
    def __init__(self,e,w,h,reg,mu,eps):
        self.shape=w.shape;self.hh=h.shape;self.n=w.size+h.size;self.nw=w.size
        p=e.p_pair;u=p.reshape(-1,2926)
        self.G=u@u.T;self.Gr=p@p.swapaxes(1,2);F=w.swapaxes(1,2)@p;ff=F.reshape(-1,2926)
        self.C=F@F.swapaxes(1,2);self.a=h-w.sum(axis=1);self.w=w;self.mask=abs(w)>eps;self.mu=mu;self.rg=reg
        self.invG=inverse_stack(self.Gr,.0001)
        self.invC=inverse_stack(self.C+mu*(self.a[:,:,None]*self.a[:,None,:]),reg)
        self.invH=inverse_stack(mu*(ff@ff.T),.003+reg)
        self.A=LinearOperator((self.n,self.n),matvec=self.mv,dtype=float)
        self.P=LinearOperator((self.n,self.n),matvec=self.pc,dtype=float)
    def unpack(self,v):return v[:self.nw].reshape(self.shape),v[self.nw:].reshape(self.hh)
    def pack(self,w,h):return np.r_[w.ravel(),h.ravel()]
    def mv(self,v):
        dw,da=self.unpack(v);dw=dw*self.mask
        dz=(dw*self.a[:,None,:]+self.w*da[:,None,:]).sum(axis=2)
        s=self.mu*(self.G@dz.ravel()).reshape(dz.shape)
        out=((self.Gr@dw)@self.C+self.rg*dw+s[:,:,None]*self.a[:,None,:])*self.mask
        oa=(self.w*s[:,:,None]).sum(axis=1)+(.003+self.rg)*da
        return self.pack(out,oa)
    def pc(self,v):
        dw,da=self.unpack(v)
        return self.pack(((self.invG@(dw*self.mask))@self.invC)*self.mask,self.invH@da.ravel())
    def solve(self,j,st):
        w,h=self.unpack(j);rhs=self.pack((w+h[:,None,:])*self.mask,h)
        x,info=cg(self.A,rhs,M=self.P,rtol=.003,atol=0.,maxiter=st)
        dw,da=self.unpack(x);return self.pack(dw,da+dw.sum(axis=1))
def main():
    safe_job();ap=argparse.ArgumentParser();ap.add_argument("tag");ap.add_argument("--name",default="sparsecap");ap.add_argument("--steps",type=int,default=85)
    ap.add_argument("--nit",type=int,default=25);ap.add_argument("--eps",type=float,default=.000002);ap.add_argument("--reg",type=float,default=.00015);ap.add_argument("--mu",type=float,default=.4)
    ap.add_argument("--target",type=float);ap.add_argument("--from-file")
    args=ap.parse_args();tag=args.tag;root=output(DIR/"compiled"/tag);comp=json.loads(own(root/"compiled.json").read_text());words=arrays(HERE/(tag+".npz"))["words"].astype(np.int64)
    base=arrays(SAFE/"package40/submission.npz");ed=base["tree_edges"];w0,h0=base["W"],base["H2_I"];inp=load_inputs(SAFE/"package40/submission.npz");t=np.load(verify(TARGET),mmap_mode="r")
    source=arrays(root/(args.from_file+".npz")) if args.from_file else base
    w,h=source["W"],source["H2_I"];e=s.SchurActiveFaceEngine(words,ed,w,h,inp.ref,t,inp.S,inp.beta_1);e.q_null=e.q_null[:,:0]
    solver=SparseMetric(e,w0,h0,args.reg,args.mu,args.eps);th=e.pack_vec(w,h)
    tn=6662+2*(4029-259+comp["toffolis"]);bank=bank_cost()/(427*tn)
    le=args.target or bank-.001
    gap=3.91489808;Lwant=.5*(le**2/gap+gap)
    tg=np.array([.01999992**2,.01999991**2,gap,Lwant])
    def res(m):return np.array([m["e2_sq"],m["e1_sq"],m["E_gap"],m["Lambda"]])-tg
    best=None;scales=None
    for i in range(args.nit):
        st=e.eval_state(th);m=st["metrics"];r=res(m)
        if scales is None:scales=np.maximum(abs(r),[4.e-7,1.e-6,.0003,.06])
        merit=np.linalg.norm(r/scales)
        print("[measured] fixed-support fit",i,1000*m["error_1"],1000*m["error_2"],m["E_gap"],m["lambda_eff"],m["Lambda"],merit,flush=True)
        if ok(m) and (best is None or m["lambda_eff"]<best[0]):best=m["lambda_eff"],th.copy()
        if best and (best[0]<bank or merit<1e-7):break
        j0=st["jac"][:3];jac=np.vstack((j0,m["lambda_eff"]/m["E_gap"]*st["grad"]+(1-m["Lambda"]/m["E_gap"])*j0[2]))
        pj=np.stack([solver.solve(row,args.steps) for row in jac]);g=jac@pj.T;norm=np.sqrt(abs(np.diag(g)))
        step=-pj.T@(np.linalg.solve(g/norm[:,None]/norm,r/norm)/norm)
        found=False
        for j in range(18):
            nt=th+step*(.5**j);mm=e.eval_state(nt,need_grad=False)["metrics"];v=np.linalg.norm(res(mm)/scales)
            if ok(mm) and (best is None or mm["lambda_eff"]<best[0]):best=mm["lambda_eff"],nt.copy()
            if v<merit*(1-1e-8):th=nt;found=True;break
        if not found or (best and best[0]<bank):break
    if not best:return
    lv,th=best;w,h=e.unpack_vec(th);m=metric(words,w,h,ed,inp);assert ok(m) and abs(m["lambda_eff"]-lv)<3e-8
    dst=output(root/(args.name+".npz"));assert not dst.exists()
    np.savez_compressed(dst,**dict(base,angle_words=words,W=w,H2_I=h,U=decoder(words[76:],ed,8).reshape(8,143,76)))
    save_json(root/(args.name+"_physics.json"),dict(label="[measured] complete physical equations on one fixed file. Cost awaits full official verification.",metrics=m,physical_caps=ok(m),T=tn,Q=427,score_at_measured_TQ=lv*tn*427,candidate_sha=sha(dst),source_npz_sha=sha(SAFE/"package40/submission.npz")))
    print("[measured] full physical endpoint",m,"[modelled] cost",lv*tn*427,flush=True)
if __name__=="__main__":main()
