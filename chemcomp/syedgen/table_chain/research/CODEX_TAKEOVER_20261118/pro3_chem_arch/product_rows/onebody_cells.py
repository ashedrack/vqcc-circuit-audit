# Copyright 2026 Syed Asad Ali. Licensed under Apache-2.0. Credits: Syed Asad Ali, working with a team of AI agents (GPT-6 Astra Pro, Gemini 4 Argon, Fable 5.2, Mythos 5.2 and Opus 5.5), with Claude Science supporting the research.
"""Allocate the learned terminal code's one-body degrees of freedom to restore the physical one-body error."""
from multi_site_train import *
from scipy.optimize import linear_sum_assignment
from joint_prices import unit,coeff,physical
from train import packv,unpackv
def eigen_metric(words,ed,hp,e,phi):
    v=decoder(words[:76],ed,8);_,idx=linear_sum_assignment(-np.abs(v@phi));r=(v.T*e[idx])@v-hp
    return float(np.vdot(r,r)*1e6),v,idx,r
def prices(words,ed,e,idx,r,t):
    i,j=np.triu_indices(76);a=r[i,j]*np.where(i==j,1.,np.sqrt(2.));p=np.zeros((80,5,1<<t))
    ne=e[idx,None]
    for lane in range(5):
        C=coeff(words[:76],t,70+lane);op=unit(words[:76],ed,70+lane)
        p[:76,lane]=1e6*(2*ne*np.einsum("imk,ik->im",C,op@a)+ne**2*np.einsum("imk,ikl,iml->im",C,op@op.transpose(0,2,1),C))
    return p.reshape(5,16,5,1<<t)
def ker_tail(g,t):
    m=(1<<(60*t))-1;piv={};out=[]
    for x,c in g:
        k=x&~m
        while k:
            j=k.bit_length()-1
            if j not in piv:piv[j]=(k,x,c);break
            s,z,d=piv[j];k^=s;x^=z;c^=d
        if not k:out.append((x,c))
    return out
def main():
    safe_job();ap=argparse.ArgumentParser();ap.add_argument("tag");ap.add_argument("--run",type=int,default=1);ap.add_argument("--sweeps",type=int,default=2);ap.add_argument("--trials",type=int,default=2);a=ap.parse_args()
    tag=a.tag;root=DIR/"compiled"/tag;src=arrays(HERE/(tag+".npz"));z=arrays(SAFE/"package40/submission.npz");base=z["angle_words"].astype(np.uint8)
    model=json.loads(own(DIR/(tag+"_model.json")).read_text());law=json.loads(own(DIR/model["law"]).read_text());ed=z["tree_edges"]
    initial=src["words"].astype(np.uint8);new=initial.copy();st=json.loads(own(PKG/"plans/angle_k_14.json").read_text());alpha=st["high_cache_plan"]["alpha"]
    hp=physical(dict(z,angle_words=initial),load_inputs(SAFE/"package40/submission.npz"));ev,V=np.linalg.eigh(hp);e,_,_,_=eigen_metric(new,ed,hp,ev,V)
    print("[measured] onebody entry mHa2",e,flush=True)
    rng=np.random.default_rng(1922+a.run);regs=[(h,) for h in range(5) if not (alpha>>h)&1]+list(itertools.combinations([h for h in range(5) if (alpha>>h)&1],2))
    cfg={}
    for t in (3,5,7):
        gg,_,_,s=loader(14,t);ms,_=extra_constraints(s,law["B"],law["hits"][model["hit"]]["added"]);ker,_=restrictions(gg,ms)
        cfg[t]=(ker,ker_tail(ker,t))
    changes=0
    for sweep in range(a.sweeps):
        start=e
        for sub in regs:
            ix=np.arange(16);best=None
            for t in (3,5,7):
                err,P,ind,R=eigen_metric(new,ed,hp,ev,V);p0=prices(new,ed,ev,ind,R,t);pp=p0[list(sub)].sum(axis=0);ker=cfg[t][int(4 in sub)]
                if not ker:continue
                gens=unpackv([x for x,c in ker],t);per=pp.reshape(80,-1)[np.arange(80),gens].sum(axis=1);ii=np.argsort(per)[:6]
                cand=[ker[j] for j in ii];cand+= [refine((0,0),ker,None,pp,t,rng,a.trials)[1:]]
                for x,c in cand:
                    if not x:continue
                    dm=unpackv([x],t)[0].reshape(16,5)
                    if t==7:dm|=(dm&64)<<1
                    short=new[:76].copy()
                    for h in sub:
                        sl=slice(16*h,min(16*h+16,76));short[sl,70:]^=dm[:len(short[sl])]
                    v,*_=eigen_metric(short,ed,hp,ev,V)
                    if v<e-1e-8 and (best is None or v<best[0]):best=(v,short.copy(),dm.copy(),c)
            if best:
                e,short,dm,c=best;new[:76]=short;changes+=1
                for h in sub:
                    truth=packv((dm&127).ravel(),7);model["masks"][h]=str(int(model["masks"][h])^truth);model["source_coeff"][h]=str(int(model["source_coeff"][h])^c)
                print("[measured] onebody change",sweep,sub,e,flush=True)
        if e>=start-1e-8:break
    if not changes:return
    assert np.array_equal(new[76:],initial[76:]) and np.array_equal(new[:,:70],base[:,:70])
    pp=arrays(HERE/(tag+"_fit.npz"));assert pp["mHa2"]<=19.99999**2
    name=f"onefix_{tag}_s{a.run}";dst=output(HERE/(name+".npz"));assert not dst.exists()
    np.savez_compressed(dst,words=new,w=src["w"],bits=8)
    save_json(HERE/(name+"_freeze.json"),dict(label="[measured] one-body cells refitted; all physical body rows and their independent cap certificate remain identical",designs={name:dict(sha256=sha(dst))},sample=list(range(17,2926,61)),source=tag,prior=sha(HERE/(tag+".npz"))))
    model.pop("copyright",None);model.update(source=tag,onebody_mHa2=e,changed_words=int((new!=base).sum()))
    save_json(DIR/(name+"_model.json"),model);print("[measured] frozen",name,"onebody mHa2",e,"actual body unchanged",flush=True)
if __name__=="__main__":main()
