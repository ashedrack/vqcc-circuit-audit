# Copyright 2026 Syed Asad Ali. Licensed under Apache-2.0. Credits: Syed Asad Ali, working with a team of AI agents (GPT-6 Astra Pro, Gemini 4 Argon, Fable 5.2, Mythos 5.2 and Opus 5.5), with Claude Science supporting the research.
"""Price low-rank Boolean exceptions to a coded table before learning their support."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"wide_keep"))
from price import *
def main():
    safe_job();rows=[]
    for c in (43,44,45):
        _,_,h,q=terms(8,143,c,8,5)
        for base in (3995,4007):
            for extra in (2,4,8,12,16,24):
                t=h+2*(base+extra)
                rows.append(dict(C=c,base_L=base,extra_L=extra,T=t,Q=q,
                    floor_price=LF*t*q,public_BE=PUBLIC/(q*t)))
    save_json(WORK/"product_rows/exception_prices.json",dict(label="[modelled] one high selector AND one four-bit low truth per elementary rank-one component on a changed five-angle batch; rank two costs up to four mixed AND across two boundary loaders. Additional cache space charged separately in upper scenarios. Local nonzero common output word mask uses Clifford fanout. Whole construction and prices conditional on actual base circuits, cache availability, and width.",cases=rows))
    print("[modelled]",[z for z in rows if z["C"]==44 and z["base_L"]==4007 and z["extra_L"] in (2,8,16)],flush=True)
if __name__=="__main__":main()
