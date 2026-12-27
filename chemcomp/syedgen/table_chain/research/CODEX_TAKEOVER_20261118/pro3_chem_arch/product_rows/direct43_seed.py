# Copyright 2026 Syed Asad Ali. Licensed under Apache-2.0. Credits: Syed Asad Ali, working with a team of AI agents (GPT-6 Astra Pro, Gemini 4 Argon, Fable 5.2, Mythos 5.2 and Opus 5.5), with Claude Science supporting the research.
"""Freeze independent integer projections of the direct rank-43 geometry in a low-address enriched code."""
from design import *
from itertools import combinations
SOURCE=own(QK/"research/shinka/colab_lowvec/final_chem5/ours_R8C43a.npz")
def inverse_angles(u,ed,hy):
    v=u.copy();Y=np.empty(hy.shape);rad=np.empty_like(Y)
    for t,(i,j) in reversed(list(enumerate(ed))):
        x=v[:,i].copy();y=v[:,j].copy();r=np.hypot(x,y);q=np.arctan2(y,x)*128/np.pi
        wz=np.rint(q).astype(int)%256;neg=(((wz>>7)^(wz>>6))&1)!=hy[:,t]
        Y[:,t]=(q+128*neg)%256;rad[:,t]=r*r;v[:,i]=np.where(neg,-r,r);v[:,j]=0.
    return Y,rad
def helper(x):return ((x>>6)^(x>>7))&1
def nb(y,q,b,hy):
    # Flip bit b while preserving all previously fitted lower bits and the slot helper.
    step=1<<b
    choices=(q[...,None].astype(int)+np.array([-3,-1,1,3])*step)%256
    ds=((choices-y[...,None]+128)%256-128)**2
    ds=np.where(helper(choices)==hy[...,None],ds,np.inf)
    i=ds.argmin(axis=-1,keepdims=True);dist=np.take_along_axis(ds,i,axis=-1)[...,0]
    assert np.all(np.isfinite(dist))
    return np.take_along_axis(choices,i,axis=-1)[...,0].astype(np.uint8),dist-((q-y+128)%256-128)**2
def rm(deg):
    l=np.arange(16);vv=[np.ones(16,np.uint8)]+[((l>>j)&1).astype(np.uint8) for j in range(4)]
    if deg==2:vv.extend(vv[i+1]*vv[j+1] for i,j in combinations(range(4),2))
    a=np.stack(vv);return (((np.arange(1<<len(a))[:,None]>>np.arange(len(a)))&1)@a%2).astype(np.uint8)
def fit_grid(y,rad,raw,hy,mode):
    q=raw.copy();a1=rm(1);a2=rm(2)
    # The equal-cost XOR mask is learned on the first two partially coded packets.
    # Every remaining absolute packet uses ordinary coset parity planes.
    mask=((np.arange(16)&7)==3).astype(np.uint8)
    aext=np.vstack((a1,a1^mask))
    alt,pr=nb(y,q,0,hy);wt=np.maximum(rad,1e-18)*pr
    for col in range(5 if mode=="enriched" else 15,75):
        for j in range(77):
            sl=slice(16*j,min(16*(j+1),1220));n=min(16,1220-16*j)
            cb=(aext if col<15 and mode=="enriched" else a1)[:,:n]
            error=cb^(q[sl,col]&1);v=error@wt[sl,col]
            flip=error[np.argmin(v)].astype(bool);q[sl,col]=np.where(flip,alt[sl,col],q[sl,col])
    for b,cc in [(1,a1),(2,a2)]:
        alt,pr=nb(y,q,b,hy);wt=rad*pr
        for k in range(3,15):
            ix=slice(5*k,5*k+5);par=np.bitwise_xor.reduce((q[:,ix]>>b)&1,axis=1)
            costs=wt[:,ix].min(axis=1);lane=wt[:,ix].argmin(axis=1)
            for j in range(77):
                rows=np.arange(16*j,min(16*j+16,1220));diff=cc[:,:len(rows)]^par[rows]
                flip=rows[diff[np.argmin(diff@costs[rows])].astype(bool)]
                q[flip,5*k+lane[flip]]=alt[flip,5*k+lane[flip]]
    assert np.array_equal(helper(q),hy)
    return q
def main():
    safe_job();assert (DIR/"direct43_prices.json").is_file()
    src=arrays(SOURCE);u=src["U"].reshape(-1,76);u/=np.linalg.norm(u,axis=1,keepdims=True);w=src["W"];o=arrays(PKG/"submission.npz");ed=o["tree_edges"]
    initial=o["angle_words"].astype(np.uint8);ref=decoder(initial[:76],ed,8);hy=helper(initial);assert np.array_equal(hy,np.tile(hy[:,:5],15))
    y,rad=inverse_angles(np.vstack((ref,u)),ed,hy);raw=(np.rint(y).astype(int)%256).astype(np.uint8);assert np.array_equal(helper(raw),hy)
    fl=decoder(y,ed,8);assert np.max(abs(abs((fl*np.vstack((ref,u))).sum(axis=1))-1))<2e-12
    rad[76:]*=np.sum(w*w,axis=2).ravel()[:,None];rad[:76]*=.08
    for typ in ["free","suffix","enriched"]:
        q=raw.copy() if typ=="free" else fit_grid(y,rad,raw,hy,typ)
        nm="direct43_"+typ;dst=output(HERE/(nm+".npz"));assert not dst.exists()
        np.savez_compressed(dst,words=q,w=w,bits=8,edges=ed)
        save_json(HERE/(nm+"_freeze.json"),dict(label="[measured] target-blind numerical dictionary. Unrestricted nearest is a diagnostic. Lower-plane price is conditional on separately synthesizing a high cache and actual products. One-body prefix is provisional.",source=sha(SOURCE),designs={nm:dict(sha256=sha(dst))},sample=list(range(17,2926,61)),changed_from_nearest=int(np.sum(q!=raw)),full_physical_fit=False))
        print("[measured]",nm,"changed from nearest",np.count_nonzero(q!=raw),"rounding max angle error in words",np.max(abs((q-y+128)%256-128)),flush=True)
if __name__=="__main__":main()
