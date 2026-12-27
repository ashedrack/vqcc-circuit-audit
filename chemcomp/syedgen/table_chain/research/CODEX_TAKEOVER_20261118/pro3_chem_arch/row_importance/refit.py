# Copyright 2026 Syed Asad Ali. Licensed under Apache-2.0. Credits: Syed Asad Ali, working with a team of AI agents (GPT-6 Astra Pro, Gemini 4 Argon, Fable 5.2, Mythos 5.2 and Opus 5.5), with Claude Science supporting the research.
"""Attained fixed-grid error-only fits, with direct residuals and bounded resumable segments."""
from screens import frozen
from common import *
import argparse
from scipy.linalg import solve_triangular

def measure(p,w,t):
    f=(w.transpose(0,2,1)@p).reshape(-1,p.shape[-1])
    d=f.T@f-t
    return float(np.vdot(d,d)*1e6)

def fit(tag,total,step,t):
    a,w,ledger=frozen(tag)
    R,B,C=w.shape
    p=a.reshape(R,B,-1)
    prefix=sha(HERE/(tag+".npz"))
    ch=output(HERE/(tag+"_fit.npz"))
    start=0
    if ch.exists():
        s=arrays(ch);assert str(s["source_sha"])==prefix
        start=int(s["sweep"]); w=s["w"]
    if start>=total:return
    # QR with column pivoting handles strongly scaled rows without squaring condition numbers.
    from scipy.linalg import qr
    qr_decomp=[qr(a.T,pivoting=True,mode="economic",check_finite=False) for a in p]
    q=np.stack([q.T for q,r,i in qr_decomp])
    c=np.stack([r@wr[i] for wr,(_,r,i) in zip(w,qr_decomp)])
    for _,r,_i in qr_decomp:
        if np.min(np.abs(np.diag(r)))<2e-12:
            raise ArithmeticError(f"{tag}: a pivoted group basis requires exact rank handling")
    gram=(q.reshape(R*B,-1) @ q.reshape(R*B,-1).T).reshape(R,B,R,B).transpose(0,2,1,3).copy()
    self_target=(q@t)@q.transpose(0,2,1)
    print("[measured]",tag,"start",start,"mHa2",measure(p,w,t),flush=True)
    for it in range(start+1,total+1):
        for r in range(R):
            idx=[s for s in range(R) if s!=r]
            v=(gram[r,idx]@c[idx]).transpose(1,0,2).reshape(B,-1)
            h=self_target[r]-v@v.T
            val,vec=np.linalg.eigh(.5*(h+h.T))
            c[r]=vec[:,-C:]*np.sqrt(np.maximum(0,val[-C:]))
        if it%step==0 or it==total:
            for wr,cr,(_,qrmat,idx) in zip(w,c,qr_decomp):
                wr[idx]=solve_triangular(qrmat,cr,check_finite=False)
            value=measure(p,w,t)
            tmp=output(ch.with_suffix(".tmp.npz"))
            np.savez_compressed(tmp,w=w,sweep=it,source_sha=prefix,mHa2=value)
            os.replace(tmp,ch)
            print("[measured]",tag,"sweep",it,"pure_attained_mHa2",value,"delta_to_393.952996326",value-393.952996326,flush=True)

def main():
    safe_job()
    p=argparse.ArgumentParser();p.add_argument("total",type=int);p.add_argument("tags",nargs="+")
    a=p.parse_args()
    target=np.load(verify(TARGET),mmap_mode="r",allow_pickle=False)
    for tag in a.tags:fit(tag,a.total,20,target)
if __name__=="__main__":main()
