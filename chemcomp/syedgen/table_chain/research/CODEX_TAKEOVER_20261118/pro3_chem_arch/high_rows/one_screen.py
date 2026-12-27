# Copyright 2026 Syed Asad Ali. Licensed under Apache-2.0. Credits: Syed Asad Ali, working with a team of AI agents (GPT-6 Astra Pro, Gemini 4 Argon, Fable 5.2, Mythos 5.2 and Opus 5.5), with Claude Science supporting the research.
"""Exact endpoint H1 reconstruction and one-to-one matching at fixed certified own two-body geometry."""
from project import *
from scipy.optimize import linear_sum_assignment
sys.path[:0]=[str(own(QK/"local_team/dqi_arch/mac_runtime")),str(own(QK/"data/competition/verifiers"))]
from dfthcsos.verify import load_inputs
from dfthcsos.scoreinfra import dfthc_math as M
P40=own(SAFE/"package40/submission.npz")
def physical(z,inp):
    words=z["angle_words"].astype(np.uint8);edge=z["tree_edges"]
    v=M.reconstruct_u_vectors(words.astype(float)/128.,edge)
    v/=np.linalg.norm(v,axis=1,keepdims=True)
    xx=M.reconstruct_x(v[76:].reshape(8,143,76),z["W"])
    xx=np.tril(xx)+np.tril(xx,k=-1).swapaxes(-1,-2)
    hh=inp.ref["oei"]-.5*np.einsum("prrq->pq",inp.ref["tei"])
    return M.build_h1_prime(hh,inp.S,inp.beta_1,inp.ref["electrons"],z["H2_I"]-z["W"].sum(axis=1),xx)
def score(v,e,V,hp):
    _,ix=linear_sum_assignment(-np.abs(v@V))
    return 1000*float(np.linalg.norm((v.T*e[ix])@v-hp))
def continue_tree(raw,prefix,e,sin,cos):
    ans=prefix.copy()
    for i,(p,q) in enumerate(e):
        a=ans[...,p].copy();b=ans[...,q].copy()
        co=cos[raw[...,i]];si=sin[raw[...,i]]
        ans[...,p]=co*a-si*b;ans[...,q]=si*a+co*b
    return ans
def init():
    safe_job();z=arrays(P40);inp=load_inputs(P40)
    words=z["angle_words"].astype(np.uint8)
    fc=arrays(HERE/"control.npz")
    cb=json.loads(own(HERE/"control_bound.json").read_text())
    assert np.array_equal(fc["words"][76:],words[76:]) and cb["frozen_sha"]==sha(HERE/"control.npz")
    print("[measured] shared body exact, rank lower mHa",cb["full"]["ranks"]["352"]["lower"]*1000,flush=True)
    h=physical(z,inp); ev,V=np.linalg.eigh(h);edges=z["tree_edges"]
    baseline=decoder(words[:76],edges,8);_,ix=linear_sum_assignment(-np.abs(baseline@V))
    print("[measured] baseline E1 mHa",score(baseline,ev,V,h),"assigned eigenvalue magnitude by one-body block (Ha)",
        [(float(np.min(abs(ev[ix][s:s+16]))),float(np.max(abs(ev[ix][s:s+16])))) for s in range(0,76,16)],flush=True)
    sin=np.sin(np.pi*np.arange(256)/128);cos=np.cos(np.pi*np.arange(256)/128)
    return words,edges,h,ev,V,baseline,sin,cos
def main():
    w,edges,h,e,V,base,si,co=init()
    ledger=json.loads(own(STAGE/"one_frozen.json").read_text());results={}
    prices=json.loads(own(STAGE/"prices.json").read_text())
    assert prices["cases"][0]["score_at_floor"]<294636928.59
    baseline=score(base,e,V,h);assert abs(baseline-19.999989342629)<1e-6
    for k in reversed(range(1,15)):
        z=ledger["cases"][str(k)];p=STAGE/f"one_candidates_{k}.npz";assert sha(p)==z["mask_sha"]
        masks=arrays(p)["masks"];n=len(masks)
        if n==0:continue
        initial=np.zeros((64,76));initial[:,0]=1.
        initial=continue_tree(w[:64,:k*5],initial,edges[:k*5],si,co)
        v=np.broadcast_to(base,(24,76,76)).copy()
        ref=w[:64,k*5:].reshape(64,15-k,5)
        nm=[]
        for lo in range(0,n,len(v)):
            dm=masks[lo:lo+len(v)];nb=len(dm)
            xx=(ref[None]^dm[:,:,None,:]).reshape(nb,64,-1)
            pr=np.broadcast_to(initial,(nb,64,76))
            out=continue_tree(xx,pr,edges[k*5:],si,co)
            out/=np.linalg.norm(out,axis=2,keepdims=True)
            v[:nb,:64,:]=out
            nm.extend(score(u,e,V,h) for u in v[:nb])
        val=np.array(nm);ii=np.argsort(val,kind="stable")[:20]
        results[str(k)]=[dict(id=int(i),mHa=float(val[i]),rule=z["choices"][i]) for i in ii]
        print("[measured]",k,n,"best E1 mHa",val[ii[0]],"near 20",np.count_nonzero(val<20.1),"pass",np.count_nonzero(val<=19.99999),flush=True)
    save_json(STAGE/"one_scores.json",dict(label="[measured] exact finite fixed-weight one-body residuals, rank-certified common two-body geometry",baseline_mHa=baseline,top=results,p40_sha=sha(P40)))
if __name__=="__main__":main()
