# Copyright 2026 Syed Asad Ali. Licensed under Apache-2.0. Credits: Syed Asad Ali, working with a team of AI agents (GPT-6 Astra Pro, Gemini 4 Argon, Fable 5.2, Mythos 5.2 and Opus 5.5), with Claude Science supporting the research.
"""Price variable addressing in the directly fitted C43 model before reading its fit."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"wide_keep"))
from price import *
def main():
    safe_job();rows=[]
    for c in (42,43,44):
        _,_,h,q=terms(8,143,c,8,5)
        for old in (3995,4007,4029):
            for ext in (0,5,12,20,28,40,50):
                l=old+ext;t=h+2*l;rows.append(dict(C=c,L=l,prototype_L=old,extra=ext,T=t,Q=q,price_floor=LF*t*q,public_BE=PUBLIC/(t*q),own_BE=295006518.9893942/(t*q)))
    save_json(WORK/"product_rows/direct43_prices.json",dict(label="[modelled] direct C43 starting subspace. A learned partition of high addresses and shared low-bit mask permits an additional set of packet truth tables per boundary. Component cost and numerical cells must be justified on the new shape before a release.",prices=rows))
    print("[modelled] independent rank-43, baseline 4029",[(x["extra"],x["T"],x["Q"],x["public_BE"]) for x in rows if x["C"]==43 and x["prototype_L"]==4029],flush=True)
if __name__=="__main__":main()
