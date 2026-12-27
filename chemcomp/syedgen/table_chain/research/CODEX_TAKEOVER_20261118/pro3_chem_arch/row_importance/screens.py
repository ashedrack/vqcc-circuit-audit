# Copyright 2026 Syed Asad Ali. Licensed under Apache-2.0. Credits: Syed Asad Ali, working with a team of AI agents (GPT-6 Astra Pro, Gemini 4 Argon, Fable 5.2, Mythos 5.2 and Opus 5.5), with Claude Science supporting the research.
"""Certify a small column sample and then the full rank-relaxed union for a frozen geometry."""
from common import *
import argparse
from scipy.linalg import qr,solve_triangular

sys.path.insert(0,str(own(WORK/"lab")))
from chem_arch.package37_bounds import bounds as b

def frozen(tag):
    path=own(HERE/(tag+".npz"))
    ledger=json.loads(verify(HERE/"freeze.json").read_text())
    if tag not in ledger["designs"]:
        ledger=json.loads(verify(HERE/(tag+"_freeze.json")).read_text())
    assert sha(path)==ledger["designs"][tag]["sha256"]
    z=arrays(path)
    edges=z["edges"] if "edges" in z else arrays(PKG/"submission.npz")["tree_edges"]
    u=decoder(z["words"][76:],edges,int(z["bits"]))
    u/=np.linalg.norm(u,axis=1,keepdims=True)
    a=pack(u).reshape(len(u),-1)
    return a,z["w"],ledger

def sample(A,T,idx):
    q,r=qr(A.T,mode="economic",check_finite=False)
    Q=np.ascontiguousarray(q.T)
    Hi=solve_triangular(r.T,np.eye(len(A)),lower=True,check_finite=False)
    # Hi need not be the exact inverse: a full row rank Hi*A spans A.
    B,eb=b.mm(Hi,A)
    d,ed=b.add(B,Q,eb,0.,-1.)
    delta=b.up(b.norm(d)+ed)
    qq,e=b.mm(Q,Q.T)
    o,e=b.add(qq,np.eye(len(Q)),e,0.,-1.)
    orth=b.up(b.norm(o)+e)
    gap=np.sqrt(1-orth)-delta
    assert orth<1 and gap>0
    # Polar(Q) is orthonormal; the exact span projector differs from Q.T Q
    # by <= orth + twice the norm of the between-spaces sine.
    rho=b.up(orth+2*delta/gap)
    ts=np.ascontiguousarray(T[:,idx])
    qt,et=b.mm(Q,ts)
    pt,ep=b.mm(Q.T,qt,ey=et,ox=np.sqrt(1+orth))
    ev,ee=b.add(ts,pt,0.,ep,-1.)
    n=float(np.linalg.norm(ev))
    margin=b.up(ee+rho*b.norm(ts)+b.gamma(2*ev.size+32)*max(1.,n))
    return {"lower":max(0.,b.down(n-margin)), "raw":n,"allowance":margin,
            "columns":list(idx),"orth":orth,"span_perturbation":rho}

def main():
    safe_job()
    p=argparse.ArgumentParser();p.add_argument("tags",nargs="+");args=p.parse_args()
    target=np.load(verify(TARGET),mmap_mode="r",allow_pickle=False)
    for tag in args.tags:
        a,w,ledger=frozen(tag)
        dest=output(HERE/(tag+"_bound.json"))
        if dest.exists():
            d=json.loads(dest.read_text());assert d["frozen_sha"]==ledger["designs"][tag]["sha256"]
            print("already measured",tag,flush=True);continue
        samp=sample(a,target,ledger["sample"])
        print("[measured]",tag,"sample lower mHa",1000*samp["lower"],flush=True)
        full=b.span_report(a,target)
        rk=full["ranks"][str(w.shape[0]*w.shape[2])]
        print("[measured]",tag,"span lower",1000*full["span"]["lower"],"rank lower",1000*rk["lower"],
              "rank upper relaxation",1000*rk["upper"],flush=True)
        save_json(dest,dict(frozen_sha=ledger["designs"][tag]["sha256"],target_sha=PINS[TARGET],
                  label="[measured] conditional binary64 certified bounds on this fixed grid, in Ha",
                  sample=samp,full=full,physical_gate_mHa=19.99999))
if __name__=="__main__": main()
