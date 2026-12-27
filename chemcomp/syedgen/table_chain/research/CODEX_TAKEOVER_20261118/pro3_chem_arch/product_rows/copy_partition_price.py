# Copyright 2026 Syed Asad Ali. Licensed under Apache-2.0. Credits: Syed Asad Ali, working with a team of AI agents (GPT-6 Astra Pro, Gemini 4 Argon, Fable 5.2, Mythos 5.2 and Opus 5.5), with Claude Science supporting the research.
"""Price physical copy-space partitioning with duplicate and exclusive vector rows before constructing any table."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"wide_keep"))
from price import *
DIR=output(WORK/"product_rows")
def main():
    safe_job();r=[]
    for R in [2,4,8,16,24,32, 12, 11, 10, 9]:
        for B in [64,72,79,95,111,119,126,127,128,136,143,144,152,158,159,160, 180,256, 286,320,572]:
            for C in sorted(set([352//R,(352+R-1)//R,(352+R-1)//R+1,(352+R-1)//R+2])):
                A,bit,h,q=terms(R,B,C,8,5)
                limit=int(np.ceil((PUBLIC/(LF*q)-h)/2)-1)
                L0=4029
                r.append(dict(shape=[R,B,C],addresses=A,selection_bits=bit,heur=h,Q=q,L_at_lambda_floor=limit,
                   L_at_owner_lambda=int(np.ceil((PUBLIC/(46.9404*q)-h)/2)-1),T_at_L4029=h+2*L0,
                   price_at_L4029_owner_lambda=(h+2*L0)*q*46.9404,public_break_even_at_L4029=PUBLIC/((h+2*L0)*q)))
    save_json(DIR/"copy_partition_prices.json",dict(label="[modelled] official heuristic shape terms and maximum loader budget; no promise of an address encoder or physical feasibility",cases=r))
    for x in r:
        if tuple(x["shape"]) in {(16,127,22),(16,128,22),(16,143,22),(16,119,22),(16,111,22),(4,286,88),(2,572,176),(32,127,11),(32,95,11),(24,127,15),(8,143,45)}:print("[modelled]",x,flush=True)
if __name__=="__main__":main()
