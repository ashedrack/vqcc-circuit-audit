# Copyright 2026 Syed Asad Ali. Licensed under Apache-2.0. Credits: Syed Asad Ali, working with a team of AI agents (GPT-6 Astra Pro, Gemini 4 Argon, Fable 5.2, Mythos 5.2 and Opus 5.5), with Claude Science supporting the research.
"""Train a finite common angle-word mask and a rank-two high/low Boolean selector for a coded batch."""
from exception_seed import *
from relative_learn import words_to_u,solve_transport,refit_factors,measure
def choose(scores,seed):
    # Each high block chooses either, both, or neither of two arbitrary low patterns.
    D=np.zeros(1232);D[76:1220]=scores;D[:76]=max(1e4,abs(scores).max()*17+1);D=D.reshape(77,16)
    rng=np.random.default_rng(seed);best=(0.,None,None)
    good=np.argsort(np.minimum(D,0).sum(axis=1))
    for start in range(12):
        if start<4:low=D[good[[start,(start+1)%4]]]<0
        elif start<8:low=np.eye(16,dtype=bool)[np.argsort(np.minimum(D,0).sum(axis=0))[[start-4,(start-3)%4]]]
        else:low=rng.integers(0,2,(2,16)).astype(bool)
        for it in range(8):
            word=np.vstack([np.zeros(16,bool),low[0],low[1],low[0]^low[1]])
            high=np.argmin(D@word.T,axis=1)
            H=((high[:,None]>>np.arange(2))&1).astype(bool)
            patt=np.stack((np.zeros(77,bool),H[:,0],H[:,1],H[:,0]^H[:,1]),axis=1)
            ix=np.argmin(D.T@patt,axis=1);upd=((ix[None,:]>>np.arange(2)[:,None])&1).astype(bool)
            if np.array_equal(low,upd):break
            low=upd
        word=np.vstack([np.zeros(16,bool),low[0],low[1],low[0]^low[1]]);high=np.argmin(D@word.T,axis=1);support=word[high];price=float(D[support].sum())
        if price<best[0]:best=(price,low.copy(),high.copy())
    return best
def calc_grad(p,w,t):
    G=p@p.transpose(0,2,1);inv=np.linalg.inv(G);f=w.transpose(0,2,1)@p;ff=f.reshape(-1,2926);D=ff.T@ff-t
    z=w@f;grad=w@(f@D);grad-=((grad@p.transpose(0,2,1))@inv)@p
    return inv,D,grad,np.sum(z*z,axis=-1),np.sum(w*w,axis=-1)
def main():
    safe_job();ap=argparse.ArgumentParser();ap.add_argument("--run",type=int,default=1);ap.add_argument("--batch",type=int,nargs="+",default=[1,2]);ap.add_argument("--mix",action="store_true");a=ap.parse_args()
    assert (DIR/"exception_prices.json").is_file()
    cert=json.loads(own(HERE/"rankpatchs1_bound.json").read_text());assert cert["frozen_sha"]==sha(HERE/"rankpatchs1.npz") and cert["full"]["ranks"]["352"]["lower"]<=.015
    ownsrc=arrays(HERE/"relative44.npz");raw=ownsrc["words"].astype(np.uint8);ed=ownsrc["edges"];body=raw[76:];u=words_to_u(body,ed).reshape(8,143,76);p=pack(u)
    t=np.load(verify(TARGET),mmap_mode="r");w=refit_factors(p,ownsrc["w"],t,35);inv,D,g,z2,s=calc_grad(p,w,t);dn=float(np.linalg.norm(D))
    print("[measured] fixed-grid entry",1e6*dn**2,"batches",a.batch,flush=True)
    sem=[];nb=0;negative=0;kbest=0.;rng=np.random.default_rng(70531+a.run)
    for k in a.batch:
        moves=[[(m>>i)&1 for i in range(5)] for m in range(1,32)]
        moves+=[[3*((m>>i)&1) for i in range(5)] for m in (1,2,4,8,16,3,5,6,9,10,12,17,18,20,24,31)]
        if a.mix:moves.extend(rng.choice([0,1,3,7],size=(44,5),p=[.38,.38,.18,.06]).tolist())
        for mi,mask in enumerate(moves):
            if not any(mask):continue
            new=body.copy();new[:,5*k:5*k+5]^=np.array(mask,np.uint8)
            un=words_to_u(new,ed).reshape(8,143,76);ov=(un@u.transpose(0,2,1))**2;co=ov@inv;ci=np.diagonal(co,axis1=1,axis2=2);ok=abs(ci)>.66
            ci=np.where(ok,ci,1.);n2=np.maximum(0.,1-np.sum(co*ov,axis=-1));pg=pack(un)
            sr=s/(ci*ci);lo=(4*np.sum(pg*g,axis=-1)/ci+2*z2*n2/(ci*ci)+(sr*n2)**2-2*sr*dn*n2)*1e6;lo=np.where(ok,lo,1e16)
            sc=np.maximum(0.,lo);nb+=1
            # All lower-priced negative moves are evaluated exactly by the finite projected residual.
            for r in range(8):
                ix=np.flatnonzero(lo[r]<1e-7)
                if not len(ix):continue
                rem=pg[r,ix]-co[r,ix]@p[r];nr=np.sum(rem*rem,axis=1);d=ci[r,ix];s0=sr[r,ix]
                sc[r,ix]=1e6*(4*np.sum(rem*g[r,ix],axis=1)/d+2*z2[r,ix]*nr/(d*d)+(s0*nr)**2+2*s0*np.sum((rem@D)*rem,axis=1))
            negative+=int((sc<-1e-8).sum());kbest=min(kbest,float(sc.min()))
            if sc.min()>=-1e-8:continue
            val,ll,hh=choose(sc.ravel(),mi+31*k)
            if ll is None:continue
            sup=np.vstack((np.zeros(16,bool),ll,ll[0]^ll[1]))[hh].ravel()[:1220]
            assert not np.any(sup[:76]);out=raw.copy();out[sup,5*k:5*k+5]^=np.asarray(mask,np.uint8)
            z=pack(words_to_u(out[76:],ed)).reshape(p.shape);ww=solve_transport(p,inv,w,z,sup[76:].reshape(8,143));achieved=measure(z,ww,t)
            sem.append((achieved,k,mask,sup,ll,hh,out,ww,val))
        print("[measured] complete batch",k,"moves",nb,"negative row/masks",negative,"best exact singleton",kbest,"best whole candidate",min((x[0] for x in sem),default=None),flush=True)
    sem.sort(key=lambda x:x[0]);record=[]
    for j,(v,k,m,sup,ll,hh,out,ww,tangent) in enumerate(sem[:3]):
        name=f"rpatch{a.run}k{k}j{j}";store(name,out,ww,ed,dict(source_sha=sha(HERE/"relative44.npz"),trained_on_tensor=True,batch=k,mask=m,low=ll.astype(int).tolist(),high=hh.astype(int).tolist(),transported_mHa2=v,changed_rows=int(sup.sum())))
        record.append([name,v,k,m,int(sup.sum()),tangent])
    save_json(DIR/f"rpatch{a.run}_results.json",dict(label="[measured] exact independent transport for each viable correction; projected rank-two fit for shared selectors; attained dense residual for each selected grid. Positive singleton estimates can underestimate cost at other support positions.",entry=1e6*dn**2,ranked=record,priced=nb,negative=negative,best_single=kbest))
if __name__=="__main__":main()
