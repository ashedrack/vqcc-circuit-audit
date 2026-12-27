# Copyright 2026 Syed Asad Ali. Licensed under Apache-2.0. Credits: Syed Asad Ali, working with a team of AI agents (GPT-6 Astra Pro, Gemini 4 Argon, Fable 5.2, Mythos 5.2 and Opus 5.5), with Claude Science supporting the research.
"""Construct the target-independent row-precision designs and their slot-matched controls."""
from common import *
import math

def invert(v,edges):
    v=v.copy()
    theta=np.empty((len(v),len(edges)))
    for k in reversed(range(len(edges))):
        a,b=edges[k]
        theta[:,k]=np.arctan2(v[:,b],v[:,a])
        v[:,a]=np.hypot(v[:,a],v[:,b])
        v[:,b]=0
    return theta

def curvature(theta,u,w,edges):
    """Summed angular Jacobian norms, evaluating all edges in one reverse pass."""
    r,b,c=w.shape
    proj=pack(u)
    # Form Zu without a dense tensor derivative.
    zcoef=w @ w.transpose(0,2,1)
    _,n,m=proj.shape
    zz=zcoef @ proj
    zn=np.sum(zz*zz,axis=2).ravel()
    dp=(u @ u.transpose(0,2,1))
    zu=((zcoef*dp) @ u).reshape(r*b,-1)
    co,si=np.cos(theta),np.sin(theta)
    a=np.zeros((r*b,76)); a[:,0]=1
    parent=np.empty_like(theta)
    for t,(p,q) in enumerate(edges):
        assert np.all(a[:,q]==0)
        v=parent[:,t]=a[:,p]
        a[:,q]=v*si[:,t]
        a[:,p]=v*co[:,t]
    orientation=np.sum(a*u.reshape(-1,76),axis=1)
    assert np.allclose(np.abs(orientation),1.,rtol=0,atol=3e-12)
    zu*=np.sign(orientation)[:,None]
    g=np.empty_like(theta)
    for t in reversed(range(len(edges))):
        p,q=edges[t]
        z0,z1=zu[:,p].copy(),zu[:,q].copy()
        dot=parent[:,t]*(co[:,t]*z1-si[:,t]*z0)
        g[:,t]=4*(parent[:,t]**2)*zn+8*dot**2
        zu[:,p]=co[:,t]*z0+si[:,t]*z1
        zu[:,q]=0.
    return g.reshape(r,b,-1)

def quantize(words,selected,nb):
    stride=1<<nb
    x=words.astype(int)
    h=((x>>7)^(x>>6))&1
    low=(x//stride)*stride
    options=np.stack(((low-stride)%256,low,(low+stride)%256,(low+2*stride)%256))
    dist=np.abs((options-x+128)%256-128)
    dist+=256*((((options>>7)^(options>>6))&1)!=h)
    best=np.take_along_axis(options,np.argmin(dist,axis=0)[None],axis=0)[0]
    y=np.where(selected[:,None],best,x).astype(np.uint8)
    assert np.all((y[selected]%stride)==0)
    return y

def bitcode(words,sel,curv):
    rows=np.arange(16)
    affine=np.array([[(int(m&a).bit_count()&1)^v for a in rows] for m in range(16) for v in (0,1)],dtype=np.uint8)
    y=words.copy()
    for s in range(0,len(y),16):
        tile=y[s:s+16,5:15]
        mask=sel[s:s+16]
        if not mask.any():continue
        mismatch=(affine[:,:len(tile),None]!=(tile[None]&1))
        cost=(mismatch*(mask[:,None]*curv[s:s+16,5:15])[None]).sum(axis=1)
        # Lexicographic minimum on selected cost, then other mismatches, then affine ID.
        secondary=mismatch[:,~mask,:].sum(axis=1)
        i=np.lexsort((np.broadcast_to(np.arange(32)[:,None],cost.shape),secondary,cost),axis=0)[0]
        bits=affine[i,:len(tile)].T
        tile[mask]=(tile[mask]&254)|bits[mask]
    return y

def freeze(tag,words,w,ib,sel,extra=None):
    path=output(HERE/(tag+".npz"))
    assert not path.exists()
    np.savez_compressed(path,words=words.astype(np.uint8),w=w,bits=ib,selected=sel,
                        **(extra or {}))
    return dict(sha256=sha(path),selected_rows=int(np.sum(sel)))

def main():
    safe_job()
    base=arrays(PKG/"submission.npz"); refit=arrays(SAFE/"a2_offset_pos.npz")
    floor=arrays(SAFE/"a0_floor_weights.npz")
    words=base["angle_words"].astype(np.uint8); edges=base["tree_edges"]
    assert np.array_equal(words,refit["angle_words"])
    theta=words[76:].astype(float)*(np.pi/128)
    u=decoder(words[76:],edges,8).reshape(8,143,76)
    g=curvature(theta,u,refit["W"],edges)
    order=np.argsort(g.sum(axis=2),axis=1,kind="stable")
    gc=np.zeros((len(words),75));gc[76:]=g.reshape(-1,75)
    ret={}
    ret["control"]=freeze("control",words,floor["floor_w"],8,np.zeros(len(words),bool))
    for frac in (25,50,75):
        count=int(math.floor(143*frac/100+.5))
        mask=np.zeros((8,143),bool);np.put_along_axis(mask,order[:,:count],True,axis=1)
        sel=np.r_[np.zeros(76,bool),mask.ravel()]
        for kind in ("affine","low2","low3"):
            y=bitcode(words,sel,gc) if kind=="affine" else quantize(words,sel,int(kind[-1]))
            assert np.array_equal(y[~sel],words[~sel])
            tag=f"{kind}{frac}"
            ret[tag]=freeze(tag,y,floor["floor_w"],8,sel)
            ret[tag].update(cells_changed=int(np.count_nonzero(y!=words)),curvature_fraction=float(g[mask].sum()/g.sum()))
    source=arrays(SHAPE/"M8x127x44_8000its_19.93mHa.npz")
    uc=source["U"]; uc=uc/np.linalg.norm(uc,axis=2,keepdims=True)
    wc=source["W"]; tb=invert(uc.reshape(-1,76),edges)
    importance=curvature(tb,uc,wc,edges).sum(axis=2)
    order=np.argsort(importance,axis=1,kind="stable")
    step=tb.reshape(8,127,75)*64/np.pi
    near=np.rint(step).astype(int)
    one=(np.rint(words[:76].astype(float)/2)%128).astype(np.uint8)
    def full(x):return np.concatenate((one,(x.reshape(-1,75)%128).astype(np.uint8)))
    mask=np.zeros((8,127),bool);np.put_along_axis(mask,order[:,:15],True,axis=1)
    ret["seven_control"]=freeze("seven_control",full(near),wc,7,np.r_[np.zeros(76,bool),mask.ravel()])
    second=near.copy();w=wc.copy()
    for r in range(8):
        h=order[r,-15:][::-1]; light=order[r,:15]
        delta=step[r,h]-near[r,h]
        second[r,light]=near[r,h]+np.where(np.abs(delta)>1/6,np.sign(delta),0).astype(int)
        w[r,light]=wc[r,h]*.5;w[r,h]=wc[r,h]*.5
    ret["partners120"]=freeze("partners120",full(second),w,7,np.r_[np.zeros(76,bool),mask.ravel()],{"order":order})
    for tag,v in ret.items(): print("[measured]",tag,v,flush=True)
    public,own_cost=294636928.59,295040795.10
    price={"eight_max_L_public_at_46.9404":math.ceil((public/427/46.9404-6662)/2)-1,
           "eight_max_L_own_at_46.9404":math.ceil((own_cost/427/46.9404-6662)/2)-1,
           "B_break_even_public":public/(13553*404),"B_break_even_own":own_cost/(13553*404),
           "B_cost_lower_at_rounded_lambda_floor":46.7862*13553*404,
           "B_error_variance_budget_if_continuous_15":19.99999**2-15**2,
           "B_error_variance_budget_if_continuous_16_6":19.99999**2-16.6**2}
    print("[modelled]",price,flush=True)
    save_json(HERE/"freeze.json",dict(label="[measured] grids, source hashes and selected counts. [modelled] cost thresholds",
              sources={str(k):h for k,h in PINS.items() if k!=TARGET},designs=ret,price=price,
              sample=list(range(17,2926,61)),edges_sha=hashlib.sha256(edges.tobytes()).hexdigest()))
if __name__=="__main__":main()
