# Copyright 2026 Syed Asad Ali. Licensed under Apache-2.0. Credits: Syed Asad Ali, working with a team of AI agents (GPT-6 Astra Pro, Gemini 4 Argon, Fable 5.2, Mythos 5.2 and Opus 5.5), with Claude Science supporting the research.
"""Reprice a row-trained terminal table with independent, time-commuting same-lane Givens swaps."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"wide_keep"))
from price import *
def main():
    safe_job()
    A,s,h,q=terms(8,143,44,8,5);out=[]
    for d in (-18,-12,-10,-8,-5,-2,-1,0,1,3,6,12):
        l=4028+d;t=h+2*l;out.append(dict(change=d,L=l,T=t,Q=q,floor=LF*t*q,public_BE=PUBLIC/(q*t),at_solved_lambda=46.94128125375231*q*t))
    save_json(WORK/"product_rows/lane_order_prices.json",dict(label="[modelled] measured new terminal code reference. A same-lane swap of a commuting subset across a packet boundary leaves its middle differential literally unchanged, and changes up to two exterior edges. Each new edge requires its own structural, cache, and branch proofs. Gain estimates are conditional on the actual number of paired products on those changed exterior edges.",cases=out))
    print("[modelled] price cases",out[1:5],flush=True)
if __name__=="__main__":main()
