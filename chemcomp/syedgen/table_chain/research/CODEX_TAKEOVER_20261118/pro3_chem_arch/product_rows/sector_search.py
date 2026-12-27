# Copyright 2026 Syed Asad Ali. Licensed under Apache-2.0. Credits: Syed Asad Ali, working with a team of AI agents (GPT-6 Astra Pro, Gemini 4 Argon, Fable 5.2, Mythos 5.2 and Opus 5.5), with Claude Science supporting the research.
"""Seek a smaller, pairable numerical function space that preserves the highest-sensitivity address blocks exactly."""
from design import *
from functools import reduce as comb
from operator import xor
import random
TC=own(PKG.parent/"loader/tc")
sys.path.insert(0,str(TC))
from lowbasis import inverse15,to_physical
from parity_recover import candidates,reduce
from transport_cuts import coordinate_basis,coordinates
from packed_rank import rank_pairs
def local_factors(k):
    st=json.loads(own(PKG/"plans"/f"angle_k_{k}.json").read_text());rows=st["explicit_certificate"]["low_basis_dual_rows"]
    B=inverse15(rows);basis15=coordinate_basis(B)
    fs=[[] for i in range(5)];oldcoeff=[[] for i in range(5)]
    loc=[];hs=list(map(int,st["explicit_high_coefficients"]));pidx=0
    for j,o in enumerate(st["explicit_products"]):
        original=[coordinates(o[key],basis15) for key in ("l1","l2") if o[key]]
        cand=list(original) if len(original)==1 else [*original,original[0]^original[1]]
        count=lambda l:sum(bool((l>>(3*i))&7) for i in range(5))
        chosen=[l for l in cand if count(l)==1][:len(original)]
        assert len(chosen)==len(original)
        inv=coordinate_basis(chosen)
        matrix=[coordinates(l,inv) for l in original]
        old=hs[pidx:pidx+len(original)];pidx+=len(original)
        for v,l in enumerate(chosen):
            pa=next(i for i in range(5) if (l>>(3*i))&7)
            fs[pa].append(outer((l>>(3*pa))&7,o["out"]));loc.append((pa,len(fs[pa])-1))
            f=comb(xor,(b for b,m in zip(old,matrix) if m&(1<<v)),0)
            oldcoeff[pa].append(sum(sum(int((h&m)==m) for m in bits(f))%2<<h for h in range(77)))
    assert all(len(basis(x))==len(x) for x in fs) and len(loc)==pidx
    return st,B,fs,oldcoeff,loc
def observe(k,raw):
    ed=arrays(PKG/"submission.npz")["tree_edges"];w=arrays(SAFE/"a0_floor_weights.npz")["floor_w"]
    g=np.zeros((1232,75));u=decoder(raw[76:],ed,8).reshape(8,143,76)
    g[76:1220]=curvature(raw[76:].astype(float)*np.pi/128,u,w,ed).reshape(-1,75)
    # Preserve the entire one-body region and rank complete body blocks by angular sensitivity in the changed suffix.
    weights=np.sum(g[:,5*k:].reshape(77,16,-1),axis=(1,2))
    return [*range(5),*[int(h) for h in 5+np.argsort(-weights[5:],kind="stable")]]
def extend_basis(base,full):
    piv=basis(base);xs=[]
    for v in full:
        z=reduce(v,piv)
        if z:
            piv[z.bit_length()-1]=z;xs.append(z)
    return xs
def potential(cuts):
    q=[]
    for l in range(1,8):
        equations=[comb(xor,((v>>(35*j))&((1<<35)-1) for j in bits(l)),0) for v in cuts]
        vv=nullspace(equations,35)
        q.extend(outer(l,m) for m in vv)
    return len(basis(q))==105-len(cuts)
def best_cuts(base,full,rng,limit):
    ext=extend_basis(base,full)
    total=1<<len(ext);rng_order=list(range(1,min(total,limit+1)))
    if total>limit+1:rng_order=[1<<i for i in range(len(ext))]+[rng.randrange(1,total) for _ in range(limit)]
    else:rng.shuffle(rng_order)
    kept=[]
    for mask in rng_order:
        x=xorcols(ext,mask)
        if potential(base+[x]):kept.append(x)
        if len(kept)>=16:break
    return len(ext),kept
def main():
    safe_job();ap=argparse.ArgumentParser();ap.add_argument("k",type=int);ap.add_argument("heavy",type=int)
    ap.add_argument("--samples",type=int,default=190);ap.add_argument("--combos",type=int,default=60);ap.add_argument("--save",type=int,default=2)
    a=ap.parse_args();assert (DIR/"prices.json").is_file()
    k=a.k;raw=arrays(PKG/"submission.npz")["angle_words"].astype(np.uint8);hb=observe(k,raw)[:a.heavy]
    st,B,fs,fn,loc=local_factors(k);rng=random.Random(313680+a.heavy)
    base=[nullspace(vec,105) for vec in fs];extra=[]
    for i,vec in enumerate(fs):
        truth=uint_matrix(fn[i],77).T
        tt=[comb(xor,(x for b,x in zip(truth[h],vec) if b),0) for h in hb]
        dim,keep=best_cuts(base[i],nullspace(tt,105),rng,a.samples)
        extra.append(keep)
        print("[measured] sector",i,"dimension",len(vec),"extra heavy-only cuts",dim,"locally realizable in this search",len(keep),flush=True)
    active=[i for i,v in enumerate(extra) if v]
    root=dict(k=k,parts=[list(range(3*i,3*i+3)) for i in range(5)])
    best=[];maxrank=0;mx=0;model_dim=2*(len(st["explicit_products"])-a.save)
    for att in range(a.combos):
        if not active:break
        cuts=[row[:] for row in base];added=[[] for i in base]
        for ci in range(2*a.save):
            options=active.copy();rng.shuffle(options);hit=False
            for l in options:
                proposals=extra[l][:];rng.shuffle(proposals)
                for q in proposals[:6]:
                    if not reduce(q,basis(cuts[l])) or not potential(cuts[l]+[q]):continue
                    cuts[l].append(q);added[l].append(q);hit=True;break
                if hit:break
            if not hit:break
        if sum(map(len,added))!=2*a.save:continue
        ps,_=candidates(root,cuts)
        d=len(basis(x for p in ps for x in p[:2]));mx=max(d,mx)
        if d<model_dim:continue
        r=rank_pairs(ps,rng);maxrank=max(r,maxrank)
        if r!=model_dim:continue
        best.append(dict(cuts=cuts,added=added,attempt=att))
        if len(best)>=2:break
    print("[measured] paired search target dimension",model_dim,"maximum attainable candidate span",mx,"largest sampled alternating rank",maxrank,"hits",len(best),flush=True)
    dest=DIR/f"sector{k}h{a.heavy}s{a.samples}c{a.combos}d{a.save}.json"
    save_json(dest,dict(label="[measured] source-only product-subspace math before any physical grid or executable loader",k=k,save=a.save,heavy=hb,B=B,parts=root["parts"],dim=model_dim,base=base,extras=extra,hits=best,max_span=mx,probe_rank=maxrank))
if __name__=="__main__":main()
