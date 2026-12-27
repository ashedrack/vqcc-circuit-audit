# Copyright 2026 Syed Asad Ali. Licensed under Apache-2.0. Credits: Syed Asad Ali, working with a team of AI agents (GPT-6 Astra Pro, Gemini 4 Argon, Fable 5.2, Mythos 5.2 and Opus 5.5), with Claude Science supporting the research.
"""Price early differential coding, inherited-buffer blocks and subsequent shape/bus variants before opening physical fits."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"wide_keep"))
from price import *
def main():
    safe_job();data=[]
    for C in (43,44,45,48):
        A,s,heur,q=terms(8,143,C,8,5)
        for k2 in (286,287,289,294):
            for k3 in (258,263,269,273,278,283):
                l=4029-572+k2+k3;t=heur+2*l
                data.append(dict(C=C,k2=k2,k3=k3,L=l,T=t,Q=q,at_floor=LF*t*q,at_own_lambda=46.9403566183*t*q,public_BE=PUBLIC/(t*q),bank45_BE=295007593.8600237/(t*q)))
    flags=[]
    for J in (4,5,6,7):
        a,s,heu,q=terms(8,143,44,8,J);flags.append(dict(J=J,Q=q,heur=heu,max_L_at_floor=int((PUBLIC/LF/q-heu)/2),max_L_at_baseline=int((PUBLIC/46.9403566183/q-heu)/2)))
    save_json(WORK/"product_rows/channel_prices.json",dict(label="[modelled] official heuristic per shape and prospective nonlinear gate counts. Fully affine five-lane deltas use own LSB MinRank target 194 +6 low +69 high. Partial codes require an independently verified factorization.",prices=data,changing_batch_size=flags))
    print("[modelled] affine all lanes full high",next(v for v in data if v["C"]==44 and v["k2"]==287 and v["k3"]==269),"batch limits",flags,flush=True)
if __name__=="__main__":main()
