# Copyright 2026 Syed Asad Ali. Licensed under Apache-2.0. Credits: Syed Asad Ali, working with a team of AI agents (GPT-6 Astra Pro, Gemini 4 Argon, Fable 5.2, Mythos 5.2 and Opus 5.5), with Claude Science supporting the research.
"""Evaluate low-coordinate ranks, kernel-plane availability and native-plan reuse on all legal transitions."""
from sector_search import *
import functools
from compile_one import coordinate_ranks,classify
from gauge_plan_fit import cross_tensor
sys.path.insert(0,str(own(PKG.parent/"scripts")))
from cachelib import batch_lowanf4,base_constraints,cross_vectors,alpha_space
def main():
    safe_job()
    f=json.loads(own(DIR/"commuting_schedule_frontier.json").read_text())
    assert f["unchanged_vector_certified_rank_floor_mHa"]<15
    source=SAFE/"package40/submission.npz";z=arrays(source);ww=z["angle_words"].astype(np.uint8);deps=f["deps"]
    counts=[x["toffoli_per_call"] for x in json.loads(own(PKG/"manifest.json").read_text())["loaders"]]
    old=[]
    for k in range(1,15):
        st=json.loads(own(PKG/"plans"/f"angle_k_{k}.json").read_text())
        old.append(basis(outer(p[u],p["out"]) for p in st["explicit_products"] for u in ("l1","l2") if p[u]))
    sides=[batch_lowanf4(ww,i) for i in range(15)]
    tmp=np.zeros_like(ww)
    out=[];prices={}
    for i,j in f["fresh_edges"]:
        tmp[:,:5]=ww[:,5*i:5*i+5];tmp[:,5:10]=ww[:,5*j:5*j+5]
        ts=cross_tensor(tmp,1);v,ranks=coordinate_ranks(ts);mode,prod,listed=classify(ranks)
        a,b=alpha_space(base_constraints(ww)+cross_vectors(sides[i]^sides[j]))
        # Existing cut sets can be reused only if EVERY complete high slice is in their span.
        reused=[sum(not reduce(h,cb) for h in ts[1:76]) for cb in old]
        fixed=68 if a is not None else 69
        prices[i,j]=prod+6+fixed
        out.append(dict(edge=[i,j],ranks=ranks,mode=mode,target=prod,listed=listed,plane=a,plane_kernel=len(b),
                        full_reuse=max(reused),reuse_loader=1+int(np.argmax(reused)),class_price=prices[i,j]))
    allmask=(1<<15)-1
    @functools.cache
    def best(mask,last):
        if mask==allmask:return [(0,())]
        vv=[]
        for i,d in enumerate(deps):
            if mask>>i&1 or d&~mask:continue
            e=tuple(sorted((i,last)));val=counts[max(e)] if abs(i-last)==1 else prices[e]
            for h,s in best(mask|1<<i,i):vv.append((val+h,(i,*s)))
        return sorted(vv)[:16]
    p=[dict(L=k+counts[0],order=[0,*s],T=6662+2*(k+counts[0]),Q=427,public_BE=294636928.59/(427*(6662+2*(k+counts[0])))) for k,s in best(1,0)]
    save_json(DIR/"commuting_edge_models.json",dict(label="[measured] coordinate ranks, whole known columns and high cache existence; class product estimates and dynamic-program cost are modelled",edges=out,schedules=p,source=sha(source)))
    print("[measured] edge mode/plane/native slices",[(r["edge"],r["mode"],r["plane"] is not None,r["full_reuse"]) for r in out],flush=True)
    print("[modelled] structure-priced schedules",p[:4],flush=True)
if __name__=="__main__":main()
