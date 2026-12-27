# Copyright 2026 Syed Asad Ali. Licensed under Apache-2.0. Credits: Syed Asad Ali, working with a team of AI agents (GPT-6 Astra Pro, Gemini 4 Argon, Fable 5.2, Mythos 5.2 and Opus 5.5), with Claude Science supporting the research.
"""Price independent numerical codes on an interior batch of a genuinely reduced terminal table."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"wide_keep"))
from price import *
def main():
    safe_job();rows=[];_,_,b,q=terms(8,143,44,8,5)
    for l in [4025,4026,4027,4028,4029,4030]:
        t=b+2*l;rows.append(dict(L=l,T=t,Q=q,lambda_floor_price=LF*t*q,public_BE=PUBLIC/(t*q),bank46_BE=295006778.3929941/(t*q)))
    save_json(WORK/"product_rows/interior_compensation_prices.json",dict(label="[modelled] a new reduced matched-product terminal dictionary is fitted jointly with independent interior batches. For each protected high-coset indicator, the five-lane move lies in BOTH adjacent packed-product spaces. If the high indicator already belongs to both caches, the mixed counts and both polar closure constraints are unchanged. All changed circuits need native emission and separate proofs.",rows=rows))
    print("[modelled]",rows[2:4],flush=True)
if __name__=="__main__":main()
