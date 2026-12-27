# Copyright 2026 Syed Asad Ali. Licensed under Apache-2.0. Credits: Syed Asad Ali, working with a team of AI agents (GPT-6 Astra Pro, Gemini 4 Argon, Fable 5.2, Mythos 5.2 and Opus 5.5), with Claude Science supporting the research.
"""Train a single physical five-angle block against both adjacent loader laws and rank its direct physical error at fixed weights."""
from unit_train import *
from joint_prices import unit,coeff
import itertools,random
def intersection(g1,g2,nc):
    piv={};ker=[]
    for x,meta,word in [*[(x,c,0) for x,c in g1],*[(x,c<<nc,x) for x,c in g2]]:
        while x:
            j=x.bit_length()-1
            if j not in piv:piv[j]=x,meta,word;break
            q,m,w=piv[j];x^=q;meta^=m;word^=w
        if not x:ker.append((word,meta))
    assert len(basis(x for x,c in ker))==len(ker)
    return ker
def angular(sc,raw,rows,k,t):
    ri,b,Y,yR,gg=sc.prep(rows);w2=np.diag(gg)[:,None];coeff1=sc.z[ri,None]
    ev,V=np.linalg.eigh(sc.hp);_,ii=linear_sum_assignment(-abs(sc.v@V))
    hp=(sc.v.T*ev[ii])@sc.v-sc.hp
    e1=hp[sc.ij]*sc.sc;pv=pack(V[:,ii].T);pq=pack(sc.v)
    nc=len(rows);c1=np.zeros((16,5,1<<t));c2=np.zeros_like(c1)
    for l in range(5):
        co=5*k+l;C=coeff(raw[rows],t,co);ops=unit(raw[rows],sc.edges,co);flat=ops.reshape(-1,2926)
        dl=(flat-(flat@pv.T)@pq).reshape(nc,5,-1)
        c1[:nc,l]=1e6*(2*coeff1*np.einsum("ink,ik->in",C,dl@e1)+coeff1**2*np.einsum("ink,ikl,inl->in",C,dl@dl.transpose(0,2,1),C))
        nr=np.einsum("ink,ikl,inl->in",C,ops@ops.transpose(0,2,1),C)
        qr=np.einsum("ink,ikl,inl->in",C,(flat@sc.R).reshape(nc,5,-1)@ops.transpose(0,2,1),C)
        dz=np.einsum("ink,ikd,id->in",C,ops,Y);rz=np.einsum("ink,ikd,id->in",C,ops,yR)
        c2[:nc,l]=1e6*(4*rz+2*w2*qr+2*(Y*Y).sum(axis=1)[:,None]*nr+2*dz**2+4*w2*dz*nr+(w2*nr)**2)
    return c1,c2
from scipy.optimize import linear_sum_assignment
def main():
    safe_job();ap=argparse.ArgumentParser();ap.add_argument("board");ap.add_argument("--run",type=int,default=1);ap.add_argument("--package",type=int,default=45)
    ap.add_argument("--trials",default=4,type=int);ap.add_argument("--keep",default=3,type=int);ap.add_argument("--sites",default=8,type=int);ap.add_argument("--t",type=int,nargs="+",default=[3,5,7])
    ap.add_argument("--both",action="store_true");a=ap.parse_args();board=own(DIR/(a.board+".json"));bd=json.loads(board.read_text());k=bd["k"]
    root=own(PKG.parent/f"package{a.package}");rr=json.loads(own(root/"verification_summary.json").read_text());assert rr["conditions"]==list(range(1,8))
    assert 1<=k<=12 and (DIR/"cache_prices.json").is_file()
    base=arrays(root/"submission.npz");raw=base["angle_words"].astype(np.uint8);orig=arrays(PKG/"submission.npz")["angle_words"].astype(np.uint8)
    assert np.array_equal(raw[:,5*k-5:5*k+10],orig[:,5*k-5:5*k+10])
    sc=SourceScore(raw,base,load_inputs(root/"submission.npz"));base_met=check(sc,base,load_inputs(root/"submission.npz"))
    print("[measured] fixed source",a.package,base_met,flush=True)
    ranks={1:[],2:[]};rng=np.random.default_rng(34747+a.run+k);seen=set();ccount=0
    sites=bd["options"][:a.sites]
    for t in a.t:
        g1,_,_,st1=loader(k,t);g2,_,_,st2=loader(k+1,t);states=[st1,st2]
        nc=len(st1["explicit_high_coefficients"]);common=intersection(g1,g2,nc)
        print("[measured] k,t,dimension of common physical moves",k,t,len(common),flush=True)
        for item in sites:
            h=item["h"];rows=np.arange(16*h,min(1220,16*h+16));pr=sc.prep(rows);c1,c2=angular(sc,raw,rows,k,t)
            opts=[item["l"]+[None],item["r"]+[None]]
            for ll,rr in itertools.product(*opts):
                cc=int(bool(ll))+int(bool(rr))
                if cc==0 or a.both and cc!=2:continue
                cuts=[];sy=0
                for side,key in enumerate((ll,rr)):
                    if key is None:continue
                    law=json.loads(own(DIR/key).read_text());masks,hs=extra_constraints(states[side],law["B"],law["hits"][0]["added"])
                    sy|=sum(((m&hs[h]).bit_count()%2)<<(i+len(cuts)) for i,m in enumerate(masks))
                    cuts.extend(m<<(nc if side else 0) for m in masks)
                ker,pick=restrictions(common,cuts);part=pick(sy)
                if part is None:continue
                for om in [0.,.025,.12,.48]:
                    px=c2+om*c1
                    _,x,coords=refine(part,ker,None,px,t,rng,a.trials)
                    key=(ll,rr,h,t,x)
                    if key in seen:continue
                    seen.add(key);dm=(uint_matrix([x],80*t).reshape(16,5,t)@(1<<np.arange(t))).astype(np.uint8)
                    if t==7:dm|=(dm&64)<<1
                    ny=raw[rows].copy();ny[:,5*k:5*k+5]^=dm[:len(rows)]
                    m=sc.try_block(rows,ny,pr);ccount+=1
                    e1=m["e1sq"]-19.99999**2;e2=m["e2sq"]-19.99999**2
                    v=20*max(e2,0)+.8*max(e1,0)+.05*(e1+4*e2)
                    if e1<=-.02:v-=.3
                    ranks[cc].append((v,dict(h=h,t=t,x=x,ny=ny.copy(),m=m,l=ll,r=rr,dm=dm.copy())))
    summary=[]
    for ct,rs in ranks.items():
        rs.sort(key=lambda x:x[0]);unique=set();n=0
        for val,d in rs:
            sig=(d["h"],d["ny"].tobytes())
            if sig in unique:continue
            unique.add(sig);h=d["h"];y=raw.copy();rows=np.arange(16*h,min(1220,16*h+16));y[rows]=d["ny"]
            name=f"adj{k}p{a.package}s{a.run}c{ct}i{n}h{h}t{d['t']}"
            out=output(HERE/(name+".npz"));assert not out.exists()
            np.savez_compressed(out,words=y,w=arrays(SAFE/"a0_floor_weights.npz")["floor_w"],bits=8)
            save_json(HERE/(name+"_freeze.json"),dict(label="[measured] coupled adjacent-loader dictionary frozen before unconditional rank certificate",designs={name:dict(sha256=sha(out))},sample=list(range(17,2926,61)),source_sha=sha(root/"submission.npz"),board_sha=sha(board)))
            dsts=[dict(k=ix,law=lawname,law_sha=sha(DIR/lawname) if lawname else None,hit=0,save=int(bool(lawname))) for ix,lawname in [(k,d["l"]),(k+1,d["r"])]]
            save_json(DIR/(name+"_model.json"),dict(label="[measured] one actual physical angle-block change, with a known subspace for both adjacent differential maps",k=k,reference_package=a.package,components=dsts,save=ct,keep_cache=True,
                  changed_words=int(np.sum(y!=raw)),h=h,t=d["t"],raw_metrics=d["m"],tail=(d["dm"][4:] if h==76 else np.zeros((12,5),np.uint8)).tolist(),source_sha=sha(root/"submission.npz"),board=board.name,board_sha=sha(board)))
            summary.append(dict(tag=name,saved=ct,score_model=val,raw=d["m"]));n+=1
            if n>=a.keep:break
    save_json(DIR/f"adj{k}p{a.package}s{a.run}_screen.json",dict(label="[measured] all finite squared error changes; structural count remains modelled until executable compile",tested=ccount,chosen=summary))
    print("[measured] tested",ccount,"top candidate metrics",summary,flush=True)
if __name__=="__main__":main()
