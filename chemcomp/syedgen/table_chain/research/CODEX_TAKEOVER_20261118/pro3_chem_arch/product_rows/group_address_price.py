# Copyright 2026 Syed Asad Ali. Licensed under Apache-2.0. Credits: Syed Asad Ali, working with a team of AI agents (GPT-6 Astra Pro, Gemini 4 Argon, Fable 5.2, Mythos 5.2 and Opus 5.5), with Claude Science supporting the research.
"""Price group reassignment by invertible affine low-address conjugations and bounded whole-block permutations."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"wide_keep"))
from price import *
def main():
    safe_job();cases=[]
    for c in (43,44,45):
        a,s,h,q=terms(8,143,c,8,5)
        for l in (3995,4007,4022,4028,4029,4043):
            t=h+2*l
            cases.append(dict(C=c,L=l,T=t,Q=q,floor_price=LF*t*q,own_physics_price=46.9404*t*q,public_BE=PUBLIC/(q*t)))
    save_json(WORK/"product_rows/group_address_prices.json",dict(label="[modelled] exact shape heuristic. An involution low' = low XOR t(high), with t affine in the upper seven address bits, costs only CNOT and X before and after the original loader. Source count transfers exactly subject to formal proof. Other block permutations model up to one extra high AND per loader.",cases=cases))
    for z in cases:
        if (z["C"],z["L"]) in [(43,4028),(44,4007),(43,4043)]:print("[modelled]",z,flush=True)
if __name__=="__main__":main()
