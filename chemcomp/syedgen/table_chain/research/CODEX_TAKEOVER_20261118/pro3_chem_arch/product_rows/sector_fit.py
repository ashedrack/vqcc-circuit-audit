# Copyright 2026 Syed Asad Ali. Licensed under Apache-2.0. Credits: Syed Asad Ali, working with a team of AI agents (GPT-6 Astra Pro, Gemini 4 Argon, Fable 5.2, Mythos 5.2 and Opus 5.5), with Claude Science supporting the research.
"""Fit only the unprotected high blocks to the smaller pairable space and freeze a numerical dictionary."""
from sector_search import *
from train import refine
def restrictions(gen,masks):
    piv={};ker=[]
    for a,c in gen:
        r=sum(((m&c).bit_count()%2)<<i for i,m in enumerate(masks))
        while r:
            j=r.bit_length()-1
            if j not in piv:
                piv[j]=r,a,c;break
            s,x,cc=piv[j];r^=s;a^=x;c^=cc
        if not r:ker.append((a,c))
    def particular(r):
        a=c=0
        while r:
            side=piv.get(r.bit_length()-1)
            if side is None:return None
            s,x,y=side;r^=s;a^=x;c^=y
        return a,c
    return ker,particular
def extra_constraints(st,B,added):
    co=coordinate_basis(B);cs=[]
    for p in st["explicit_products"]:
        for key in ("l1","l2"):
            if p[key]:cs.append((coordinates(p[key],co),p["out"]))
    masks=[sum(((q&outer((l>>(3*i))&7,o)).bit_count()%2)<<j for j,(l,o) in enumerate(cs))
           for i,row in enumerate(added) for q in row]
    assert len(basis(masks))==len(masks)
    af=list(map(int,st["explicit_high_coefficients"]))
    truth=uint_matrix([sum(sum(int((h&m)==m) for m in bits(f))%2<<h for h in range(77)) for f in af],77)
    hs=[int.from_bytes(np.packbits(truth[:,h],bitorder="little").tobytes(),"little") for h in range(77)]
    return masks,hs
def main():
    safe_job();ap=argparse.ArgumentParser();ap.add_argument("law");ap.add_argument("t",type=int);ap.add_argument("--trials",default=5,type=int)
    args=ap.parse_args();path=own(DIR/(args.law+".json"))
    law=json.loads(path.read_text());k=law["k"];assert k==14
    t=args.t;gen,coord,vals,st=loader(k,t);ed=arrays(PKG/"submission.npz")["tree_edges"]
    raw=arrays(PKG/"submission.npz")["angle_words"].astype(np.uint8);w=arrays(SAFE/"a0_floor_weights.npz")["floor_w"]
    px=arrays(DIR/"true_prices_t7.npz")["prices"][:,:,:,:1<<t]
    for idx,hit in enumerate(law["hits"]):
        masks,hs=extra_constraints(st,law["B"],hit["added"]);ker,pick=restrictions(gen,masks)
        rng=np.random.default_rng(980*args.trials+k+idx);mm=[];score=0.;heavy=set(law["heavy"]);repaired=[]
        for h,old in enumerate(hs):
            sy=sum(((old&m).bit_count()%2)<<j for j,m in enumerate(masks))
            if h in heavy:assert sy==0
            if sy==0:
                mm.append((0,0));continue
            p=pick(sy);assert p is not None
            val,x,c=refine(p,ker,None,px[h],t,rng,args.trials)
            assert all(((c^old)&m).bit_count()%2==0 for m in masks)
            mm.append((x,c));score+=val;repaired.append(h)
        dm=uint_matrix([x for x,c in mm],80*t).reshape(77,16,5,t)@(1<<np.arange(t))
        dm=dm.reshape(1232,5).astype(np.uint8)
        if t==7:dm|=(dm&64)<<1
        y=raw.copy();y[:,70:]^=dm[:1220]
        assert np.array_equal(y[:76],raw[:76]) and np.array_equal(y[:,:70],raw[:,:70])
        assert np.array_equal(((y>>7)^(y>>6))&1,((raw>>7)^(raw>>6))&1)
        assert all(np.array_equal(y[16*h:min(16*h+16,1220)],raw[16*h:min(16*h+16,1220)]) for h in heavy)
        name=f"sec{k}h{len(heavy)}d{law['save']}f{sha(path)[:5]}i{idx}t{t}r{args.trials}"
        npz=output(HERE/(name+".npz"));assert not npz.exists()
        np.savez_compressed(npz,words=y,w=w,bits=8)
        save_json(HERE/(name+"_freeze.json"),dict(designs={name:dict(sha256=sha(npz))},sample=list(range(17,2926,61)),
            label="[measured] final numerical angles from the repriced, reduced product space. Physical training used the tensor; frozen before separate certificate.",
            source_sha=PINS[PKG/"submission.npz"],law=path.name,law_sha=sha(path),hit=idx))
        save_json(DIR/(name+"_model.json"),dict(label="[measured] legal numeric completions and pre-priced function subspace",law=path.name,law_sha=sha(path),
            hit=idx,proxy_mHa2=score,repaired=repaired,t=t,masks=[str(x) for x,c in mm],source_coeff=[str(c) for x,c in mm],k=k,save=law["save"],
            tail=dm[1220:].astype(int).tolist(),changed_words=int(np.count_nonzero(raw!=y))))
        print("[measured]",name,"repaired high blocks",repaired,"changed words",np.count_nonzero(raw!=y),"per-cell mHa2 sum",score,flush=True)
if __name__=="__main__":main()
