# Copyright 2026 Syed Asad Ali. Licensed under Apache-2.0. Credits: Syed Asad Ali, working with a team of AI agents (GPT-6 Astra Pro, Gemini 4 Argon, Fable 5.2, Mythos 5.2 and Opus 5.5), with Claude Science supporting the research.
"""Price word-delta patches for two inter-group addresses under an exchange of the actual factorization."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"wide_keep"))
from price import *
def main():
    safe_job();out=[]
    for base,c in [(4028,43),(4029,43),(4007,43),(3995,44),(4007,44)]:
        _,_,h,q=terms(8,143,c,8,5)
        for add in (15,24,30,45):
            l=base+add;t=h+2*l;out.append(dict(C=c,source_L=base,added_per_pass=add,L=l,T=t,Q=q,at_floor=t*q*LF,public_BE=PUBLIC/(t*q)))
    save_json(WORK/"product_rows/global_exchange_prices.json",dict(label="[modelled] numeric row exchange across groups; each changed differential is old delta XOR the changed pair's common 35-bit word mask. Opposite high/low cells can be selected by one mixed product (H_A XOR L_B)(H_B XOR L_A), where the two high and two low indicators are disjoint. Coincident high or low uses one unpaired selector. A full high cache may cost one extra AND for each existing reduced loader. Separate address-helper consistency and width required for actual construction.",cases=out))
    print("[modelled]",[x for x in out if x["source_L"]==4028 and x["added_per_pass"] in (15,30)],flush=True)
if __name__=="__main__":main()
