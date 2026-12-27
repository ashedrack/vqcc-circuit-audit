# Copyright 2026 Syed Asad Ali. Licensed under Apache-2.0. Credits: Syed Asad Ali, working with a team of AI agents (GPT-6 Astra Pro, Gemini 4 Argon, Fable 5.2, Mythos 5.2 and Opus 5.5), with Claude Science supporting the research.
"""Jointly train a cheaper terminal table and interior packet offsets that lie in both native product spaces."""
from paired_train import *
from relative_learn import words_to_u
from train import packv,unpackv
from onebody_cells import eigen_metric
def equations(k):
    hs=[json.loads(own(PKG/"plans"/f"angle_k_{j}.json").read_text())["high_cache_plan"]["alpha"] for j in (k,k+1)]
    return int(hs[0])|int(hs[1])
def spaces(k,t):
    g,_,_,sa=loader(k,t);gg,_,_,sb=loader(k+1,t)
    return intersection(g,gg,len(sa["explicit_high_coefficients"]))
def export(tag,src,source,dstwords,masks,parent,record):
    path=output(HERE/(tag+".npz"));assert not path.exists();np.savez_compressed(path,words=dstwords,w=src["w"],bits=8)
    save_json(HERE/(tag+"_freeze.json"),dict(label="[measured] fixed mixed terminal-and-interior numerical dictionary, independent sample and full certificate follow",source_sha=sha(HERE/(source+".npz")),terminal=parent,designs={tag:dict(sha256=sha(path))},sample=list(range(17,2926,61))))
    save_json(DIR/(tag+"_compound.json"),dict(label="[measured] numerical offsets in both adjacent product spaces and in both high caches, in the cited physical source table",source=source,terminal=parent,masks=masks,record=record))
def seed(a):
    k=8;t=3;src=arrays(HERE/(a.source+".npz"));raw=src["words"].astype(np.uint8);base=arrays(PKG/"submission.npz");ed=base["tree_edges"];w=src["w"]
    old=json.loads(own(HERE/(a.source+"_bound.json")).read_text());assert old["frozen_sha"]==sha(HERE/(a.source+".npz")) and old["full"]["ranks"]["352"]["lower"]<.015
    u=decoder(raw[76:],ed,8).reshape(8,143,76);cur=curvature(raw[76:]*np.pi/128,u,w,ed);loss=np.zeros((1232,75));loss[76:1220]=cur.reshape(1144,75)
    elig=[h for h in range(5,76) if not equations(k)>>h&1];h=min(elig,key=lambda x:loss[16*x:16*(x+1),5*k:5*k+5].sum());ker=spaces(k,t)
    m=unpackv([x for x,c in ker],t).reshape(-1,16,5).astype(np.uint8);rows=np.arange(16*h,16*(h+1));wo=raw[rows,5*k:5*k+5];d=(wo^m).astype(int)-wo.astype(int)[None]
    cost=np.sum(d*d*loss[rows,5*k:5*k+5][None],axis=(1,2));j=int(np.argmin(cost));new=raw.copy();new[rows,5*k:5*k+5]^=m[j]
    assert np.any(new!=raw);tag=f"controlmix{a.run}";export(tag,src,a.source,new,{f"{k}/{h}":str(packv(m[j].ravel(),7))},a.source,dict(trained_on_target=False,k=k,h=h,dimension=len(ker),own_proxy=float(cost[j])))
    print("[measured] source-only compensation",tag,k,h,len(ker),"changed",np.sum(new!=raw),flush=True)
def useful(m,mode):
    e1=m["e1sq"]-399.90;e2=m["e2sq"]-399.90
    if mode=="both":return 3*max(0.,e2)+.40*max(0.,e1)+.18*e2+.004*e1
    if mode=="tax":return 12*max(0.,e2)+.35*max(0.,e1)+.55*e2+.012*e1
    return 1.2*max(0.,e2)+1.4*max(0.,e1)+.21*e2+.08*e1
def one_prices(sc,h,k):
    ev,V=np.linalg.eigh(sc.hp);_,ix=linear_sum_assignment(-abs(sc.v@V));r=(sc.v.T*ev[ix])@sc.v-sc.hp
    r1=r[sc.ij]*sc.sc;part=slice(16*h,16*h+16);ww=sc.raw[part];v=ev[ix[part],None];p=np.empty((16,5,128))
    for lane in range(5):
        col=5*k+lane;C=coeff(ww,7,col);ops=unit(ww,sc.edges,col)
        p[:,lane]=1e6*(2*v*np.einsum("imk,ik->im",C,ops@r1)+v*v*np.einsum("imk,ikl,iml->im",C,ops@ops.swapaxes(1,2),C))
    return p,ev,V
def train(a):
    gate=json.loads(own(HERE/(a.pilot+"_bound.json")).read_text());assert gate["frozen_sha"]==sha(HERE/(a.pilot+".npz")) and gate["full"]["ranks"]["352"]["lower"]<.015
    f=own(HERE/(a.source+".npz"));cert=json.loads(own(HERE/(a.source+"_bound.json")).read_text());assert sha(f)==cert["frozen_sha"] and cert["full"]["ranks"]["352"]["lower"]<.015
    src=arrays(f);raw=src["words"].astype(np.uint8);root=SAFE/"package40/submission.npz";z=arrays(root);sc=SourceScore(raw,z,load_inputs(root));check(sc,z,load_inputs(root))
    prev=DIR/(a.source+"_compound.json");md=json.loads(own(prev).read_text()) if prev.is_file() else {};parent=md.get("terminal",a.source);masks=md.get("masks",{}).copy();hist=[];rng=np.random.default_rng(91037+a.run)
    common={};init=sc.exact.copy();print("[measured] physical entry",init,flush=True)
    for k in a.k:
        cc={t:spaces(k,t) for t in (2,4,7)};common[k]=cc;print("[measured] interior batch",k,"common low-bit dimensions",[len(x) for x in cc.values()],flush=True)
    for it in range(a.sweeps):
        jobs=[]
        for k in a.k:
            al=equations(k);body=np.array([h for h in range(5,76) if not al>>h&1],int);oo=[h for h in range(4) if not al>>h&1]
            jobs.extend((k,h) for h in [*oo,*rng.choice(body,min(a.sites,len(body)),replace=False).tolist()])
        rng.shuffle(jobs)
        for k,h in jobs:
            rs=np.arange(16*h,16*h+16);start=useful(sc.exact,a.mode);best=None
            if h<4:
                c1,ev,V=one_prices(sc,h,k);c2=np.zeros_like(c1);prep=None
            else:
                prep=sc.prep(rs);c1,c2=angular(sc,sc.raw,rs,k,7)
            for t,ker in common[k].items():
                if not ker:continue
                mset=set()
                for om in ([1.] if h<4 else [0.,.015,.08,.32,1.6,7.,65.]):
                    px=(c2+om*c1)[...,:1<<t];v,x,c=refine((0,0),ker,None,px,t,rng,a.trials)
                    if x:mset.add(x)
                for x in mset:
                    dm=unpackv([x],t)[0].reshape(16,5).astype(np.uint8)
                    if t==7:dm|=(dm&64)<<1
                    nw=sc.raw[rs].copy();nw[:,5*k:5*k+5]^=dm
                    if h<4:
                        vv=sc.v.copy();vv[rs]=words_to_u(nw,sc.edges);_,ix=linear_sum_assignment(-abs(vv@V));res=(vv.T*ev[ix])@vv-sc.hp
                        m=dict(sc.exact,e1sq=float(np.vdot(res,res))*1e6)
                    else:m=sc.try_block(rs,nw,prep)
                    val=useful(m,a.mode)
                    if val<start-1e-9 and (best is None or val<best[0]):best=(val,m,dm,nw)
            if best:
                val,m,dm,nw=best
                if h<4:
                    sc.v[rs]=words_to_u(nw,sc.edges);sc.raw[rs]=nw;sc.exact=sc.eval_h(sc.hp,sc.e2)
                else:sc.try_block(rs,nw,prep,True)
                key=f"{k}/{h}";masks[key]=str(int(masks.get(key,0))^packv((dm&127).ravel(),7))
                hist.append([it,k,h,sc.exact.copy()]);print("[measured] accepted interior cells",it,k,h,sc.exact,flush=True)
        if not hist or hist[-1][0]!=it:break
    if not hist:print("[measured] no improving whole-block update",flush=True);return
    check(sc,z,load_inputs(root));tag=f"intcomp{a.run}_{parent.split('_')[0]}"
    export(tag,src,a.source,sc.raw,{k:v for k,v in masks.items() if int(v)},parent,dict(mode=a.mode,source_weights=sha(root),entry=init,physical=sc.exact,history=hist))
    print("[measured] frozen",tag,sc.exact,flush=True)
def main():
    safe_job();ap=argparse.ArgumentParser();ap.add_argument("source");ap.add_argument("--seed-only",action="store_true");ap.add_argument("--pilot",default="controlmix1");ap.add_argument("--run",type=int,default=1);ap.add_argument("--k",nargs="+",type=int,default=[2,4,6,8,10,12]);ap.add_argument("--sites",type=int,default=5);ap.add_argument("--trials",type=int,default=3);ap.add_argument("--sweeps",type=int,default=1);ap.add_argument("--mode",choices=["both","tax","one"],default="both");a=ap.parse_args();assert (DIR/"interior_compensation_prices.json").is_file()
    assert all(1<=k<=12 for k in a.k) and len(set(a.k))==len(a.k)
    if a.seed_only:seed(a)
    else:train(a)
if __name__=="__main__":main()
