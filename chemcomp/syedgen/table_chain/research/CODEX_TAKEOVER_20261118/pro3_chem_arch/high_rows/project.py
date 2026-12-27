# Copyright 2026 Syed Asad Ali. Licensed under Apache-2.0. Credits: Syed Asad Ali, working with a team of AI agents (GPT-6 Astra Pro, Gemini 4 Argon, Fable 5.2, Mythos 5.2 and Opus 5.5), with Claude Science supporting the research.
"""Reversible two-plane high-address interpolation, changing no vector weights and retaining every vector."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"row_importance"))
from common import *
from freeze import curvature
import itertools
import math
from collections import defaultdict,Counter
STAGE=output(WORK/"high_rows")
sys.path.insert(0,str(own(PKG.parent/"scripts_rc")))
from cachelib import HIGH_BITS,FULL,HIGH_MON
sys.path.insert(0,str(own(PKG/"compiler")))
from transport_cuts import coordinate_basis,coordinates
def truth_anf(n):
    x=0
    while n:
        b=n&-n;n^=b;x^=HIGH_MON[b.bit_length()-1]
    return x

def asbool(values,m):
    return np.array([[(int(v)>>i)&1 for v in values] for i in range(m)],bool)
def take_xor(vals,mask):
    if not np.any(mask):return np.uint64(0)
    return np.bitwise_xor.reduce(vals[mask])
def ff(bits):
    return [i for i in range(bits.bit_length()) if bits>>i&1]
def dual(cols):
    # Extend the full rank-76 source by one independent truth. Evaluation on
    # the 77 coordinate vectors yields every dual functional in a single pass.
    from parity_recover import basis,reduce
    span=basis(cols); extra=next(1<<j for j in range(77) if reduce(1<<j,span))
    co=coordinate_basis(cols+[extra])
    vals=[coordinates(1<<i,co) for i in range(77)]
    return [sum(((v>>j)&1)<<h for h,v in enumerate(vals)) for j in range(len(cols))]
def data(k,raw):
    st=json.loads(own(PKG/"plans"/f"angle_k_{k}.json").read_text())
    cache=st["high_cache_plan"]; op=cache["operations"]
    hs=list(map(int,st["explicit_high_coefficients"]))
    h1=[];h2=[];l1=[];l2=[];out=[];pos=0
    for p in st["explicit_products"]:
        h2.append(truth_anf(hs[pos]));pos+=1
        h1.append(truth_anf(hs[pos]) if p["l2"] else 0);pos+=int(bool(p["l2"]))
        l1.append(p["l1"]);l2.append(p["l2"]);out.append(p["out"])
    assert pos==len(hs)
    h1=asbool(h1,77);h2=asbool(h2,77);out=np.asarray(out,dtype=np.uint64)
    # The 15 low coordinates represent nonconstant physical monomials 1..15.
    l1=np.array([[sum(int((l&(j+1))==j+1) for j in ff(f))%2 for f in l1] for l in range(16)],bool)
    l2=np.array([[sum(int((l&(j+1))==j+1) for j in ff(f))%2 for f in l2] for l in range(16)],bool)
    head=raw[:1220:16,5*k:5*k+5]^raw[:1220:16,5*k-5:5*k]
    onzero=np.sum((head.astype(np.uint64)&127)<<(7*np.arange(5,dtype=np.uint64)),axis=1,dtype=np.uint64)
    ch=onzero^np.array([take_xor(out,x&y) for x,y in zip(h1,h2)])
    high=[FULL,*HIGH_BITS,*[x["truth"] for x in op]]
    ds=dual(high)
    for column in [*h1.T,*h2.T,*[((ch>>i)&1) for i in range(35)]]:
        assert (sum(int(b)<<i for i,b in enumerate(column))&cache["alpha"]).bit_count()%2==0
    used=0
    for o in op:used|=o["left_form"]|o["right_form"]
    terminals=[i for i in range(len(op)) if not (used>>(7+i))&1]
    return st,ds,h1,h2,l1,l2,out,ch,terminals

def cuts(st,terminals):
    yield from ((i,) for i in terminals)
    groups=defaultdict(list)
    for i in terminals:
        o=st["high_cache_plan"]["operations"][i]
        for q in (o["left_form"],o["right_form"]):groups[q].append(i)
    done=set()
    for idx in groups.values():
        for n in range(2,min(len(idx),9)+1):
            for cut in itertools.combinations(idx,n):
                if cut not in done:
                    yield cut;done.add(cut)
def perturb(ell,h1,h2,l1,l2,out,ch):
    ih=ff(ell)
    z1=np.logical_xor.reduce(h1[ih],axis=0)
    z2=np.logical_xor.reduce(h2[ih],axis=0)
    zc=np.bitwise_xor.reduce(ch[ih])
    offset=np.array([take_xor(out,(z1&y)^(z2&x)^(z1&z2)) for x,y in zip(h1,h2)])^zc
    low=np.array([take_xor(out,(z1&y)^(z2&x)) for x,y in zip(l1,l2)])
    packed=offset[:,None]^low
    w=((packed[:,:,None]>>(7*np.arange(5,dtype=np.uint64)))&127).astype(np.uint8)
    return w|((w&64)<<1)

def best(k,raw,g):
    st,ds,h1,h2,l1,l2,out,ch,terminals=data(k,raw)
    a=st["high_cache_plan"]["alpha"]; outrec=[]
    cc=(75//5)-k
    old=np.zeros((1232,cc,5),np.uint8);old[:1220]=raw[:,5*k:].reshape(1220,cc,5)
    importance=np.zeros((1232,cc,5));importance[76:1220]=g.reshape(-1,75)[:,5*k:].reshape(-1,cc,5)
    bycut=list(cuts(st,terminals))
    if len(bycut)>1200:
        rng=np.random.default_rng(419+k);ix=np.r_[np.arange(len(terminals)),rng.choice(np.arange(len(terminals),len(bycut)),1200-len(terminals),replace=False)]
        bycut=[bycut[i] for i in ix]
    for cut in bycut:
        ell=0
        for i in cut:ell^=ds[8+i]
        change=perturb(ell,h1,h2,l1,l2,out,ch)
        wnew=change.reshape(1232,1,5)^old
        d=(wnew.astype(int)-old.astype(int)+128)%256-128
        loss=((d*np.pi/128)**2*importance).reshape(77,-1).sum(axis=1)
        # u is a unit or two-unit high truth satisfying alpha(u)=0 and ell(u)=1.
        # Excluding all one-body blocks preserves their actual words.
        options=[]
        ix=[j for j in range(5,77) if (ell>>j)&1 and not (a>>j)&1]
        if ix:
            j=min(ix,key=lambda i:loss[i]);options.append((loss[j],(j,)))
        for sign in (0,1):
            aa=[j for j in range(5,77) if (ell>>j)&1 and (a>>j)&1==sign]
            bb=[j for j in range(5,77) if not (ell>>j)&1 and (a>>j)&1==sign]
            if aa and bb:
                j=min(aa,key=lambda i:loss[i]);l=min(bb,key=lambda i:loss[i])
                options.append((loss[j]+loss[l],(j,l)))
        if not options:continue
        val,sites=min(options)
        item=dict(k=k,drop=list(cut),ell=ell,sites=list(sites),proxy=float(val)*1e6)
        outrec.append(item)
    outrec.sort(key=lambda x:x["proxy"])
    print("[measured]",k,"terminal factors",len(terminals),"feasible cuts",len(outrec),"best angular proxy mHa2",outrec[0],flush=True)
    return outrec[:4]
def regrid(raw,chosen):
    y=raw.copy()
    for row in chosen:
        k=row["k"]; st,ds,h1,h2,l1,l2,outs,ch,terms=data(k,raw)
        e=row["ell"];u=sum(1<<h for h in row["sites"])
        assert (e&u).bit_count()%2==1 and (st["high_cache_plan"]["alpha"]&u).bit_count()%2==0
        masks=perturb(e,h1,h2,l1,l2,outs,ch)
        for h in row["sites"]:
            start=16*h;end=min(start+16,len(raw))
            for j in range(k,15):y[start:end,5*j:5*j+5]^=masks[h,:end-start]
    assert np.array_equal(y[:76],raw[:76]) and np.array_equal(((y>>7)^(y>>6))&1,((raw>>7)^(raw>>6))&1)
    return y
def freeze(name,raw,weights,chosen):
    y=regrid(raw,chosen);p=output(HERE/(name+".npz"))
    assert not p.exists() and np.any(y!=raw)
    np.savez_compressed(p,words=y,w=weights,bits=8)
    save_json(HERE/(name+"_freeze.json"),dict(designs={name:dict(sha256=sha(p))},sample=list(range(17,2926,61)),
         choices=chosen,source_sha=PINS[PKG/"submission.npz"],changed_body_rows=int(np.any(y[76:]!=raw[76:],axis=1).sum())))
def main():
    safe_job()
    assert (STAGE/"prices.json").is_file()
    z=arrays(PKG/"submission.npz");raw=z["angle_words"].astype(np.uint8);ed=z["tree_edges"]
    z0=arrays(SAFE/"a0_floor_weights.npz")
    u=decoder(raw[76:],ed,8).reshape(8,143,76)
    g=curvature(raw[76:].astype(float)*np.pi/128,u,z0["floor_w"],ed)
    scores=[]
    for k in reversed(range(1,15)):scores+=best(k,raw,g)
    scores.sort(key=lambda x:x["proxy"])
    save_json(STAGE/"routes.json",dict(label="[measured] curvature-weighted source ranking, not a physical error certificate",choices=scores))
    ranked=[]
    for row in scores:
        if all(x["k"]!=row["k"] for x in ranked):ranked.append(row)
    for i,row in enumerate(ranked[:4]):freeze("high67single"+str(i),raw,z0["floor_w"],[row])
    for n in (3,7,11):freeze("high67mix"+str(n),raw,z0["floor_w"],ranked[:n])
if __name__=="__main__":main()
