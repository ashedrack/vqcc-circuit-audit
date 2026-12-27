# Copyright 2026 Syed Asad Ali. Licensed under Apache-2.0. Credits: Syed Asad Ali, working with a team of AI agents (GPT-6 Astra Pro, Gemini 4 Argon, Fable 5.2, Mythos 5.2 and Opus 5.5), with Claude Science supporting the research.
"""Search every discrete two-copy sign boundary on a banked or compiled architecture."""
from physics import *
def best_rot(x,y):
    th=np.remainder(np.arctan2(y,x),np.pi/2)
    th=np.unique(np.r_[0.,th[(np.abs(x)+np.abs(y))>1e-14]])
    cs=np.cos(th);sn=np.sin(th)
    l=np.sum(abs(cs[:,None]*x+sn[:,None]*y),axis=1)
    r=np.sum(abs(-sn[:,None]*x+cs[:,None]*y),axis=1)
    obj=l*l+r*r;j=int(np.argmin(obj));return obj[0]-obj[j],cs[j],sn[j]
def main():
    safe_job();ap=argparse.ArgumentParser();ap.add_argument("tag");ap.add_argument("point");ap.add_argument("name");ap.add_argument("--sweeps",type=int,default=3);args=ap.parse_args()
    assert (DIR/"copy_rotation_prices.json").is_file()
    root=output(DIR/"compiled"/args.tag);src=own(root/(args.point+".npz"));receipt=json.loads(own(root/(args.point+"_physics.json")).read_text());assert receipt["candidate_sha"]==sha(src) and receipt["physical_caps"]
    z=arrays(src);w=z["W"].copy();h=z["H2_I"].copy();aug=np.concatenate((w,h[:,None,:]),axis=1)
    inp=load_inputs(SAFE/"package40/submission.npz");m0=metric(z["angle_words"],w,h,z["tree_edges"],inp)
    v0=.25*np.sum(abs(aug).sum(axis=1)**2);rng=np.random.default_rng(83771);nchange=0
    for t in range(args.sweeps):
        start=.25*np.sum(abs(aug).sum(axis=1)**2);changes=0
        for row in aug:
            choices=[(i,j) for i in range(row.shape[1]) for j in range(i+1,row.shape[1])]
            rng.shuffle(choices)
            for i,j in choices:
                x=row[:,i].copy();y=row[:,j].copy();d,c,sn=best_rot(x,y)
                if d>1.e-14*max(1.,abs(x).sum()**2+abs(y).sum()**2):
                    row[:,i]=c*x+sn*y;row[:,j]=-sn*x+c*y;changes+=1
        val=.25*np.sum(abs(aug).sum(axis=1)**2);print("[measured] complete two-copy pass",t,changes,"Lambda decrease",start-val,"cumulative",v0-val,flush=True);nchange+=changes
        if changes==0:break
        predicted=np.sqrt(m0["E_gap"]*(2*(m0["Lambda"]+val-v0)-m0["E_gap"]))*receipt["T"]*receipt["Q"]
        if predicted<bank_cost()-1e-6:break
    if nchange==0:return
    wf=aug[:,:-1,:];hf=aug[:,-1,:];m=metric(z["angle_words"],wf,hf,z["tree_edges"],inp)
    assert ok(m) and max(abs(m[x]-m0[x]) for x in ("error_1","error_2","E_gap"))<3e-10 and abs(m["Lambda"]-m0["Lambda"]-(val-v0))<2e-9
    dst=output(root/(args.name+".npz"));assert not dst.exists();np.savez_compressed(dst,**dict(z,W=wf,H2_I=hf))
    score=m["lambda_eff"]*receipt["T"]*receipt["Q"];save_json(root/(args.name+"_physics.json"),dict(label="[measured] exact official equations on the new copy basis. Resource product model pending official verification.",metrics=m,physical_caps=ok(m),T=receipt["T"],Q=receipt["Q"],score_at_measured_TQ=score,candidate_sha=sha(dst),source_npz_sha=sha(src)))
    print("[measured] physical metrics after copy rotations",m,"[modelled] score",score,flush=True)
if __name__=="__main__":main()
