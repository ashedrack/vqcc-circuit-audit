# Copyright 2026 Syed Asad Ali. Licensed under Apache-2.0. Credits: Syed Asad Ali, working with a team of AI agents (GPT-6 Astra Pro, Gemini 4 Argon, Fable 5.2, Mythos 5.2 and Opus 5.5), with Claude Science supporting the research.
"""Keep all 1,144 genuine seven-bit primary rows and add complementary directions from independent own fits."""
from design import *
from freeze import invert
TR=own(QK/"research/chem_brot7_20261112/agents/truncate/runs")
def getdata():
    s=TR/"hybC2_rounded.npz";alt=TR/"hybP_rounded.npz";start=arrays(s);more=arrays(alt)
    sec=arrays(TR/"seqA_submission_like.npz");ed=start["edges"]
    assert np.array_equal(ed,more["edges"]) and np.array_equal(ed,sec["tree_edges"])
    src=arrays(SAFE/"package40/submission.npz")
    src_u=decoder(src["angle_words"][76:],src["tree_edges"],8).reshape(8,143,76)
    th=invert(src_u.reshape(-1,76),ed)*64/np.pi
    even=th-np.floor(th)
    rand=np.random.default_rng(35197).uniform(size=th.shape)
    one=np.where(rand<even,np.ceil(th),np.floor(th)).astype(int)%128
    two=np.where(rand>=1-even,np.ceil(th),np.floor(th)).astype(int)%128
    md=more["W7_two"].reshape(8,166,75).astype(np.uint8)
    bank=np.concatenate([md,one.reshape(8,143,75),two.reshape(8,143,75)],axis=1)
    mass=np.concatenate([np.sum(more["w"]**2,axis=2),*((np.sum(src["W"]**2,axis=2),)*2)],axis=1)
    return start,sec,s,alt,bank,mass
def main():
    safe_job();assert (DIR/"extra_partner_prices.json").is_file()
    start,prior,s,alt,bank,mass=getdata();ed=start["edges"];W=start["W7_two"].reshape(8,143,75).astype(np.uint8)
    w=start["w"];p=pack(decoder(W.reshape(-1,75),ed,7)).reshape(8,143,-1);t=pack(decoder(bank.reshape(-1,75),ed,7)).reshape(8,bank.shape[1],-1)
    out=[]
    for mode in ("mass","novel"):
        picks=[]
        for r in range(8):
            u=np.linalg.qr(p[r].T,mode="reduced")[0];d=t[r]-(t[r]@u)@u.T;sel=[]
            for j in range(7):
                var=np.einsum('ij,ij->i',d,d);val=var*(mass[r]**(.5 if mode=="novel" else 1.))
                i=int(np.argmax(val));assert var[i]>1e-11
                v=d[i]/np.sqrt(var[i]);d-=(d@v[:,None])*v;sel.append(i)
            picks.append(sel)
        for b in [145,148,150]:
            n=b-143;ex=np.stack([bank[r,idx[:n]] for r,idx in enumerate(picks)])
            tb=np.concatenate([W,ex],axis=1);wt=np.pad(w,((0,0),(0,n),(0,0)))
            y=np.vstack([prior["angle_words"][:76],tb.reshape(-1,75)]).astype(np.uint8)
            tag=f"extr7b{b}{mode}";dst=output(HERE/(tag+".npz"));assert not dst.exists()
            np.savez_compressed(dst,words=y,w=wt,bits=7,edges=ed)
            save_json(HERE/(tag+"_freeze.json"),dict(label="[measured] source-only new extra rows, all original primary words and all original copy weights kept",
                designs={tag:dict(sha256=sha(dst))},sample=list(range(17,2926,61)),picks=[x[:n] for x in picks],seed_sha=sha(s),other_seed_sha=sha(alt),
                physical_source_sha=sha(SAFE/"package40/submission.npz"),onebody_source_sha=sha(TR/"seqA_submission_like.npz")))
            print("[measured] frozen",tag,y.shape,"source-only selectors",picks[0][:n],flush=True)
if __name__=="__main__":main()
