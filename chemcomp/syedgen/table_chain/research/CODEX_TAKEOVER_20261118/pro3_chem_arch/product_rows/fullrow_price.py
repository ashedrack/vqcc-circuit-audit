# Copyright 2026 Syed Asad Ali. Licensed under Apache-2.0. Credits: Syed Asad Ali, working with a team of AI agents (GPT-6 Astra Pro, Gemini 4 Argon, Fable 5.2, Mythos 5.2 and Opus 5.5), with Claude Science supporting the research.
"""Price movable whole-projector rows with one address selector per changed differential."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"wide_keep"))
from price import *
def main():
    safe_job();rows=[]
    for c,base in [(43,4029),(44,3995),(44,4007),(44,4027)]:
        _,_,h,q=terms(8,143,c,8,5)
        for a in (4,8,12,15,18,24,30):
            l=base+a;t=h+2*l;rows.append(dict(C=c,source_L=base,extra=a,L=l,T=t,Q=q,floor=LF*t*q,public_BE=PUBLIC/(t*q)))
    save_json(WORK/"product_rows/fullrow_prices.json",dict(label="[modelled] one whole-orbital dictionary row receives any 75-word correction. A changed differential uses one high-address and low-address indicator product with arbitrary output mask fanout. If the old high cache lacks the selected high indicator, allow one further AND within the width bound or choose a closing high completion. The actual changed boundaries, helpers and even the initial-loader window require separate compilation.",cases=rows))
    print("[modelled]",[x for x in rows if x["extra"]==15],flush=True)
if __name__=="__main__":main()
