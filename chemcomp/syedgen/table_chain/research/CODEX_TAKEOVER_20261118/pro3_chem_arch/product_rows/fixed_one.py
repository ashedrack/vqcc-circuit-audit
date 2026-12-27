# Copyright 2026 Syed Asad Ali. Licensed under Apache-2.0. Credits: Syed Asad Ali, working with a team of AI agents (GPT-6 Astra Pro, Gemini 4 Argon, Fable 5.2, Mythos 5.2 and Opus 5.5), with Claude Science supporting the research.
"""Pin the gap by reciprocal weight/offset scaling, then lower E2 while preserving every one-body contraction exactly."""
from ray_bank import *
from incumbent import current as bank_cost
def constrained_ray(w,a,d,support):
    x=d*support
    ma=a[:,None,:]*support
    den=np.sum(ma**2,axis=2)
    coeff=np.divide(np.sum(x*a[:,None,:],axis=2),den,out=np.zeros_like(den),where=den>1e-24)
    x-=coeff[:,:,None]*ma
    assert np.max(np.abs(np.sum(x*a[:,None,:],axis=2)))<2e-12
    return x
def main():
    safe_job();ap=argparse.ArgumentParser();ap.add_argument("tag");ap.add_argument("--name",default="fixed_one");args=ap.parse_args()
    tag=args.tag;root=output(DIR/"compiled"/tag);comp=json.loads(own(root/"compiled.json").read_text());k=comp["k"]
    man=json.loads(own(PKG/"manifest.json").read_text());tn=6662+2*(4029-man["loaders"][k]["toffoli_per_call"]+comp["toffolis"])
    bank=bank_cost()/(427*tn);words=arrays(HERE/(tag+".npz"))["words"].astype(np.int64);base=arrays(SAFE/"package40/submission.npz")
    w0=base["W"];h0=base["H2_I"];ed=base["tree_edges"];a0=h0-w0.sum(axis=1)
    inp=load_inputs(SAFE/"package40/submission.npz");t=np.load(verify(TARGET),mmap_mode="r")
    m0=metric(words,w0,h0,ed,inp);print("[measured] physical entry",m0,flush=True)
    if m0["error_1"]>.01999999:return
    a_norm=np.sum(a0*a0)
    factor=np.sqrt(1+2*(3.914898055-m0["E_gap"])/a_norm);a=a0*factor;w=w0/factor
    wf=arrays(HERE/(tag+"_fit.npz"))["w"]
    for j in range(8):
        O,_=orthogonal_procrustes(wf[j],w[j]);wf[j]=wf[j]@O
    p=pack(words_to_u(words[76:],ed)).reshape(8,143,2926)
    f=(w.transpose(0,2,1)@p).reshape(352,-1);R=f.T@f-t;g=(p@R)@f.reshape(8,44,-1).transpose(0,2,1)
    cov=p@p.transpose(0,2,1);copy=f.reshape(8,44,-1)@f.reshape(8,44,-1).transpose(0,2,1)
    inv=lambda mat,reg:np.linalg.inv(mat+reg*np.eye(mat.shape[-1]))
    descent=-(inv(cov,.00002)@g)@inv(copy,.00004)
    best=None
    for label,step,support in [("sparse floorray",wf-w,abs(w0)>1e-8),("full floorray",wf-w,np.ones_like(w0)),
                                ("sparse descent",descent,abs(w0)>1e-8),("full descent",descent,np.ones_like(w0))]:
        d=constrained_ray(w,a,step,support)
        wc,alpha=first_cross(w,d,p,t)
        if wc is None:
            print("[measured] no quartic crossing",label,flush=True);continue
        hc=a+wc.sum(axis=1);m=metric(words,wc,hc,ed,inp)
        print("[measured]",label,"ray",alpha,"direct endpoint",m,flush=True)
        assert abs(m["error_1"]-m0["error_1"])<2e-10 and abs(m["E_gap"]-3.914898055)<4e-9
        if ok(m) and (best is None or m["lambda_eff"]<best[0]):best=m["lambda_eff"],wc,hc,m
        if best and best[0]<bank:break
    if best is None:return
    lv,w,h,m=best;dst=output(root/(args.name+".npz"));assert not dst.exists()
    np.savez_compressed(dst,**dict(base,angle_words=words,W=w,H2_I=h,U=decoder(words[76:],ed,8).reshape(8,143,76)))
    save_json(root/(args.name+"_physics.json"),dict(label="[measured] same NPZ on all physical equations. Whole-package cost awaits official executable verifier.",metrics=m,physical_caps=ok(m),T=tn,Q=427,score_at_measured_TQ=lv*tn*427,candidate_sha=sha(dst),source_npz_sha=sha(SAFE/"package40/submission.npz")))
    print("[measured] joint endpoint",m,"[modelled] cost",lv*tn*427,"bank BE",bank,flush=True)
if __name__=="__main__":main()
