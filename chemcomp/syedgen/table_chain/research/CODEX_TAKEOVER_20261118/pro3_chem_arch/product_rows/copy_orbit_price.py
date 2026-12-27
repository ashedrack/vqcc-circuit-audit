# Copyright 2026 Syed Asad Ali. Licensed under Apache-2.0. Credits: Syed Asad Ali, working with a team of AI agents (GPT-6 Astra Pro, Gemini 4 Argon, Fable 5.2, Mythos 5.2 and Opus 5.5), with Claude Science supporting the research.
"""Exact cost threshold for orthogonal-copy gauges on the two newly constructed code laws."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"wide_keep"))
from price import *
def main():
    safe_job();_,_,h,q=terms(8,143,44,8,5);m=[]
    for l in (4027,4028):
        t=h+2*l;m.append(dict(L=l,T=t,Q=q,lambda_public=PUBLIC/(q*t),lambda_bank=295006518.9893942/(q*t),floor_cost=q*t*LF))
    save_json(WORK/"product_rows/copy_rotation_prices.json",dict(label="[modelled] a within-group orthogonal transformation of both physical weight arrays leaves both reconstruction errors and the gap invariant. It changes sign mixing and therefore Lambda. Counts are from the independently proven new terminal architecture.",models=m))
    print("[modelled]",m,flush=True)
if __name__=="__main__":main()
