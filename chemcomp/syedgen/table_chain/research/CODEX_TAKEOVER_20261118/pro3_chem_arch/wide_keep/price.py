# Copyright 2026 Syed Asad Ali. Licensed under Apache-2.0. Credits: Syed Asad Ali, working with a team of AI agents (GPT-6 Astra Pro, Gemini 4 Argon, Fable 5.2, Mythos 5.2 and Opus 5.5), with Claude Science supporting the research.
"""Official heuristic prices and an explicit, width-limited reversible table architecture. No fit data opened."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"row_importance"))
from common import *
import math
from itertools import product
sys.path[:0]=[str(own(QK/"local_team/dqi_arch/mac_runtime")),str(own(QK/"data/competition/verifiers"))]
from dfthcsos.verify import heuristic_costs
OUT=output(WORK/"wide_keep")
PUBLIC=294636928.59; BEST=295040795.10; LF=46.7862
def terms(R,B,C,beta,J):
    h=heuristic_costs(76,R,B,C,beta)
    A=76+R*B;s=(A-1).bit_length()
    q=h["persistent_qubits"]+J*beta+max(h["temporary_qubits"],128-s-J*beta)
    return A,s,h["toffoli"],q
def candidate(R,B,C,beta,J,p,ell,fine):
    A,sel,heur,q=terms(R,B,C,beta,J)
    s=(p-1).bit_length(); L=1<<ell
    H=math.ceil(A/(p*L)); hh=(H-1).bit_length()
    if hh+ell+s!=sel:return None
    # Special high cells cover ALL protected one-body addresses, including a last partial cell.
    special=math.ceil(76/(p*L)) if p>1 else 0
    dataH=H-1-hh
    selectors=p-1-s if p>1 else 0
    high_share=special*(p-1)
    low=L-1-ell
    joint_extra=((p-1)*L-s-selectors) if fine else 0
    caches=dataH+selectors+high_share+low+joint_extra
    nq=sel+J*beta+caches
    if nq>128:return None
    # Helper zero leaves beta-1 arbitrary payload bits per lane. The angle loader is a pure XOR.
    # Base high/low products are paired per output. Independent residual bits use a full pL-way low basis.
    bands=math.ceil(75/J)
    # Even a partially used final batch must clear the predecessor's J word registers; conservatively
    # reserve all J lanes in every batch. Counts below are constructive upper bounds.
    per=caches+J*((beta-1-fine)*(L//2)+fine*(p*L//2))
    ll=bands*per; T=heur+2*ll
    score=LF*T*q
    return dict(shape=[R,B,C],bits=beta,J=J,p=p,ell=ell,independent_lsb=fine,A=A,
                protected_prefix=special*p*L,width=nq,cache=caches,L=ll,heuristic_T=heur,T=T,Q=q,
                effective_floor_score=score,public_headroom=PUBLIC-score,own_headroom=BEST-score,
                break_even_lambda_public=PUBLIC/(T*q),max_L_public_at_floor=math.ceil((PUBLIC/(LF*q)-heur)/2)-1)
def bestmodel(shape,beta,p,fine):
    options=[candidate(*shape,beta,J,p,ell,fine) for J in (3,4,5,6,7,8,9,10,12,15) for ell in range(1,6)]
    ok=[v for v in options if v is not None]
    return min(ok,key=lambda z:z["effective_floor_score"]) if ok else None
def main():
    safe_job()
    shapes=[(8,180,90),(8,160,66),(8,180,66),(8,180,54),(8,180,48),(8,180,44),(8,180,40),
            (8,160,54),(8,160,48),(8,160,44),(8,160,40),
            (4,360,180),(4,320,132),(4,360,88),(4,320,88),(4,360,80),(4,320,80)]
    out=[]; bases=[]
    for shape in shapes:
        for beta in (6,7,8):
            A,sel,heur,q=terms(*shape,beta,5)
            bases.append(dict(shape=shape,bits=beta,A=A,heuristic_T=heur,Q_J5=q,
                         max_L_public_at_floor=math.ceil((PUBLIC/(LF*q)-heur)/2)-1,
                         log_addr=sel,optimistic_zero_loader=LF*heur*q))
            for p in (1,2,4,8):
                for f in ((0,) if p==1 else (0,1,2)):
                    rec=bestmodel(shape,beta,p,f)
                    if rec:out.append(rec)
    for shape in shapes:
        a=[x for x in out if x["shape"]==list(shape)]
        keep=[min((x for x in a if x["p"]==p),key=lambda v:v["effective_floor_score"],default=None) for p in (1,2,4,8)]
        print("[modelled]",shape,"best (bits,J,ell,p,fine,L,T,Q,score,gap)",[
            (x["bits"],x["J"],x["ell"],x["p"],x["independent_lsb"],x["L"],x["T"],x["Q"],round(x["effective_floor_score"]),round(x["effective_floor_score"]-PUBLIC)) if x else None for x in keep],flush=True)
    save_json(OUT/"prices.json",dict(label="[modelled] fixed official heuristic + explicit constructive gate upper at conservative floor lambda; no verified score",
              public=PUBLIC,own_cost=BEST,lambda_price=LF,bases=bases,designs=out))
if __name__=="__main__":main()
