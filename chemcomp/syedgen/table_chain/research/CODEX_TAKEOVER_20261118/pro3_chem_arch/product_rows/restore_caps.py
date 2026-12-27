# Copyright 2026 Syed Asad Ali. Licensed under Apache-2.0. Credits: Syed Asad Ali, working with a team of AI agents (GPT-6 Astra Pro, Gemini 4 Argon, Fable 5.2, Mythos 5.2 and Opus 5.5), with Claude Science supporting the research.
"""Restore the three physical conditions simultaneously in the original sparse weight coordinates."""
from physics import *

def target_res(m,targets):
    return np.array([m["e2_sq"],m["e1_sq"],m["E_gap"]])-targets

def gradient_direction(engine,theta,jac,res,weights,keep_h):
    w,h=engine.unpack_vec(theta)
    jw=jac[:,:w.size].reshape(-1,*w.shape)
    jh=jac[:,w.size:].reshape(-1,*h.shape)
    if keep_h:
        j=jw
    else:
        j=jw+jh[:,:,None,:]
    # In the sum-preserving mode, every copy keeps both its offset and its h2 entry.
    scale_w,scale_h=weights
    scalesq=scale_w**2
    pre=j*scalesq
    if keep_h:
        den=np.maximum(scalesq.sum(axis=1),1e-28)
        pre-=scalesq[None,:,:,:]*(pre.sum(axis=2)/den)[:,:,None,:]
    ph=jh*scale_h**2
    flat=lambda a:a.reshape(a.shape[0],-1)
    g=flat(pre)@flat(j).T+flat(ph)@flat(jh).T
    sc=np.sqrt(np.maximum(1e-26,np.diag(g)));normal=g/sc[:,None]/sc
    mult=-np.linalg.lstsq(normal,res/sc,rcond=1e-12)[0]/sc
    dw=np.tensordot(mult,pre,axes=1)
    dh=np.tensordot(mult,ph,axes=1)
    if not keep_h:dh+=dw.sum(axis=1)
    return engine.pack_vec(dw,dh)

def solve(engine,theta0,target,scale,mode,its,bank):
    theta=theta0.copy()
    fixed=np.array([3e-6,2.3e-5,.002])
    w0,h0=engine.unpack_vec(theta0)
    free=np.abs(w0)>1e-8
    if mode in ["relative","weighted"]:
        sw=np.where(free,np.sqrt(np.abs(w0)+.0004),0.0)
    else:sw=free.astype(float)
    sh=np.where(abs(h0)>1e-8,np.sqrt(abs(h0)+.001),0.0)*scale
    for i in range(its):
        st=engine.eval_state(theta,need_grad=True);m=st["metrics"]
        res=target_res(m,target);z=np.linalg.norm(res/fixed)
        if i<4 or i%5==0:print("[measured] Newton",mode,i,m["error_1"]*1000,m["error_2"]*1000,m["E_gap"],m["lambda_eff"],z,flush=True)
        if ok(m) and m["lambda_eff"]<bank:return theta,m
        if z<1e-7:return theta,m
        step=gradient_direction(engine,theta,st["jac"][:3],res,(sw,sh),mode!="weighted")
        best=None
        for j in range(15):
            tryth=theta+step*(.5**j)
            met=engine.eval_state(tryth,need_grad=False)["metrics"]
            val=np.linalg.norm(target_res(met,target)/fixed)
            if ok(met) and met["lambda_eff"]<bank:return tryth,met
            if val<z*(1-1e-7):
                best=tryth;break
        if best is None:break
        theta=best
    return theta,engine.eval_state(theta,need_grad=False)["metrics"]

def main():
    safe_job()
    p=argparse.ArgumentParser()
    p.add_argument("tag");p.add_argument("--name",default="caps");p.add_argument("--iterations",default=65,type=int)
    args=p.parse_args()
    tag=args.tag;root=output(DIR/"compiled"/tag);comp=json.loads(own(root/"compiled.json").read_text())
    words=arrays(HERE/(tag+".npz"))["words"].astype(np.int64);base=arrays(SAFE/"package40/submission.npz")
    ed=base["tree_edges"];w0=base["W"];h0=base["H2_I"]
    inp=load_inputs(SAFE/"package40/submission.npz");t=np.load(verify(TARGET),mmap_mode="r")
    E=s.SchurActiveFaceEngine(words,ed,w0,h0,inp.ref,t,inp.S,inp.beta_1)
    # This search only enforces the owner's actual physical constraints. The historical refit
    # used extra Schur equalities to minimize lambda at eigenvalue cusps; they are not verifier gates.
    E.q_null=E.q_null[:,:0]
    th0=E.pack_vec(w0,h0)
    tn=6662+2*(4029-259+comp["toffolis"]);bank=295040795.10/(tn*427)
    tg=np.array([.01999996**2,.01999996**2,3.914898021])
    old=metric(words,w0,h0,ed,inp)
    best=None;tries=[]
    for mode,hs in [("relative",1.),("weighted",.5),("uniform",.15),("weighted",2.)]:
        th,m=solve(E,th0,tg,hs,mode,args.iterations,bank)
        w,h=E.unpack_vec(th);exact=metric(words,w,h,ed,inp)
        assert all(abs(exact[k]-m[k])<3e-8 for k in ("error_1","error_2","E_gap","lambda_eff"))
        print("[measured] exact endpoint",mode,exact,flush=True)
        tries.append(dict(mode=mode,offset_scale=hs,metrics=exact))
        if ok(exact) and (best is None or exact["lambda_eff"]<best[0]):best=(exact["lambda_eff"],w.copy(),h.copy(),exact)
        if best and best[0]<bank:break
    if best:
        le,w,h,m=best;dst=output(root/(args.name+".npz"));assert not dst.exists()
        uu=decoder(words[76:],ed,8).reshape(8,143,76)
        np.savez_compressed(dst,**dict(base,angle_words=words,W=w,H2_I=h,U=uu))
        save_json(root/(args.name+"_physics.json"),dict(label="[measured] physical equations at one fixed weight and word file; price awaits executable official verification",physical_caps=ok(m),metrics=m,T=tn,Q=427,
              score_at_measured_TQ=le*tn*427,candidate_sha=sha(dst),source_npz_sha=sha(SAFE/"package40/submission.npz"),tries=tries))
        print("[measured] physical caps",m,"[modelled] score",le*tn*427,"bank BE",bank,flush=True)
    else:save_json(root/(args.name+"_attempts.json"),dict(label="[measured] Newton restoration attempts",tries=tries))
if __name__=="__main__":main()
