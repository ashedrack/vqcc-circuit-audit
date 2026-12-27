# Copyright 2026 Syed Asad Ali. Licensed under Apache-2.0. Credits: Syed Asad Ali, working with a team of AI agents (GPT-6 Astra Pro, Gemini 4 Argon, Fable 5.2, Mythos 5.2 and Opus 5.5), with Claude Science supporting the research.
"""At fixed two-body weights, minimize total slack or the positive-eigenvalue sum at the physical caps."""
from local import own
import argparse
import json
import time
import numpy as np
from scipy.optimize import minimize, linear_sum_assignment
from dfthcsos.scoreinfra import dfthc_math as M
from numerics import reference, two_vectors, pack_vectors, metric, cap_ok, save_stage

class OffsetProblem:
    def __init__(self,z,inp):
        self.w=z["W"]
        self.h0=z["H2_I"].ravel().copy()
        self.s=self.w.sum(axis=1).ravel()
        self.l=np.abs(self.w).sum(axis=1).ravel()
        p=pack_vectors(two_vectors(z["angle_words"],z["tree_edges"]))
        self.xc=np.ascontiguousarray((self.w.transpose(0,2,1)@p).reshape(len(self.s),-1))
        self.v=M.reconstruct_u_vectors(z["angle_words"][:76]/128.,z["tree_edges"])
        self.v/=np.linalg.norm(self.v,axis=1,keepdims=True)
        self.i,self.j=np.triu_indices(76)
        self.sc=np.where(self.i==self.j,1.,np.sqrt(2.))
        self.hc=inp.ref["h1_thc"]-.5*inp.ref["electrons"]*inp.S+inp.beta_1*np.eye(76)
        self.K=inp.energy_upper-inp.ref["ecore"]+inp.ref["electrons"]*inp.beta_1
        self.cap=0.019999985
        self.gap_goal=3.914898006
        self.x_last=None
        self.best=None
        self.n=0
        self.mode="slack"
    def state(self,h):
        if self.x_last is not None and np.array_equal(self.x_last,h):
            return self.cache
        self.n+=1
        a=h-self.s
        val=(self.xc.T@a)/self.sc
        hp=np.empty((76,76))
        hp[self.i,self.j]=hp[self.j,self.i]=val
        hp=self.hc-hp
        ev,phi=np.linalg.eigh(hp)
        _,idx=linear_sum_assignment(-np.abs(self.v@phi))
        res=(self.v.T*ev[idx])@self.v - hp
        nu=-np.minimum(ev,0.).sum()
        pos=np.maximum(ev,0.).sum()
        # Algebraically identical to lambda_h2 - ||a||^2/4; continuous across h=0.
        mix=.25*np.sum((self.l+np.abs(h))**2-a**2)
        eg=self.K+2*nu+.5*(a@a)
        e1sq=np.sum(res**2)
        diag=(self.v@res*self.v).sum(axis=1)
        columns=[(phi*(ev>0))@phi.T,(phi*(ev<0))@phi.T,(phi[:,idx]*diag)@phi[:,idx].T-res]
        ops=(np.array(columns)[:,self.i,self.j]*self.sc).T
        dpos,dneg,de=self.xc@ops[:,0],self.xc@ops[:,1],self.xc@ops[:,2]
        dgap=2*dneg+a
        dpos=-dpos
        de1sq=-2*de
        dmix=.5*(self.l*np.sign(h)+self.s)
        st=dict(pos=pos,mix=mix,slack=pos+mix,gap=eg,e1sq=e1sq,
                dpos=dpos,dslack=dpos+dmix,dgap=dgap,de1sq=de1sq)
        self.x_last=h.copy()
        self.cache=st
        if e1sq<=(.0199999898)**2 and eg>3.9148980001:
            le=np.sqrt(eg*(-self.K+2*(pos+mix)))
            if self.mode=="pos":
                key=pos
            else:
                key=le
            if self.best is None or key<self.best[0]:
                self.best=(key,h.copy(),st)
        return st

def main():
    p=argparse.ArgumentParser()
    p.add_argument("source")
    p.add_argument("out")
    p.add_argument("mode",choices=("pos","slack"))
    p.add_argument("--iterations",type=int,default=270)
    args=p.parse_args()
    with np.load(own(args.source),allow_pickle=False) as zz:
        z={k:zz[k] for k in zz.files}
    inp,_=reference()
    op=OffsetProblem(z,inp)
    op.mode=args.mode
    start=time.monotonic()
    z0=op.state(op.h0)
    g=metric("offset_start",inp,z["angle_words"],z["tree_edges"],op.w,z["H2_I"])
    assert abs(z0["pos"]-g["pos_eig_Ha"])<1e-7 and abs(z0["e1sq"]-(g["error_1_mHa"]/1000)**2)<1e-10
    assert abs(z0["mix"]-g["sign_mixing_Ha"])<1e-7 and abs(z0["gap"]-g["E_gap"])<1e-8
    fun=lambda x:(op.state(x)[args.mode],op.state(x)["d"+args.mode])
    constraints=[
      {"type":"eq","fun":lambda x:op.state(x)["gap"]-op.gap_goal,"jac":lambda x:op.state(x)["dgap"]},
      {"type":"ineq","fun":lambda x:1-op.state(x)["e1sq"]/op.cap**2,"jac":lambda x:-op.state(x)["de1sq"]/op.cap**2}]
    bounds=None
    if args.mode=="slack":
        # Use the current side at nonzero H2 and the side opposing the net two-body
        # weight at zero. One-sided derivatives avoid an arbitrary zero subgradient.
        signs=np.sign(op.h0)
        signs[signs==0]=-np.sign(op.s[signs==0])
        def fun(x):
            st=op.state(x)
            grad=st["dpos"]+.5*(op.l*signs+op.s)
            return st["slack"],grad
        bounds=[((0,None) if s>0 else (None,0) if s<0 else (None,None)) for s in signs]
    niter=0
    def cb(x):
        nonlocal niter
        niter+=1
        if niter%20==0:
            st=op.state(x)
            print("[measured] offset_iter",niter,"pos",st["pos"],"mix",st["mix"],
                  "e1_mHa",1000*np.sqrt(st["e1sq"]),"gap",st["gap"],flush=True)
    out=minimize(fun,op.h0,method="SLSQP",jac=True,bounds=bounds,constraints=constraints,
                 callback=cb,options={"ftol":2e-12,"maxiter":args.iterations})
    op.state(out.x)
    assert op.best is not None
    _,best,st=op.best
    h=best.reshape(z["H2_I"].shape)
    m=metric("offset_result",inp,z["angle_words"],z["tree_edges"],op.w,h)
    assert cap_ok(m)
    print("[measured] offset_fit",json.dumps(dict(mode=args.mode,iterations=out.nit,nfun=op.n,
          solver=str(out.message),seconds=time.monotonic()-start,
          changed_offsets=int(np.sum(h!=z["H2_I"])),pos_change=m["pos_eig_Ha"]-g["pos_eig_Ha"],
          mixing_change=m["sign_mixing_Ha"]-g["sign_mixing_Ha"])),flush=True)
    save_stage(args.out,z,z["angle_words"],op.w,h)
if __name__=="__main__":
    main()
