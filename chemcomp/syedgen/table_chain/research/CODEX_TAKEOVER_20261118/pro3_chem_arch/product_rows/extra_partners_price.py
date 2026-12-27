# Copyright 2026 Syed Asad Ali. Licensed under Apache-2.0. Credits: Syed Asad Ali, working with a team of AI agents (GPT-6 Astra Pro, Gemini 4 Argon, Fable 5.2, Mythos 5.2 and Opus 5.5), with Claude Science supporting the research.
"""Price antithetic extra rows while keeping every original primary vector, using the measured native seven-bit census."""
from pathlib import Path
import sys,math
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"wide_keep"))
from price import *
def main():
    safe_job();cases=[]
    for b in range(143,159):
        for c in [42,43,44,45,46,47,48,50]:
            a,l,h,q=terms(8,b,c,7,5);H=math.ceil(a/16);pa=186 if a<=1220 else max(186,math.ceil(2.5*(H-2)-2))
            high=H-8;L=15*(pa+high+6)+5;T=h+2*L
            cases.append(dict(B=b,C=c,primaries=1144,partners=8*(b-143),H=H,model_products=pa,high=high,L=L,T=T,Q=q,public_BE=PUBLIC/(T*q),
               at_floor=LF*T*q,at_lambda47=47*T*q,regular_width=46+high+6,k0_window_needed=46+high+11>128))
    save_json(WORK/"product_rows/extra_partner_prices.json",dict(label="[modelled] official shape heuristic plus November twelve native loader model. Window overhead for first loader beyond 1264 addresses requires an actual schedule.",
       source=sha(own(QK/"research/chem_brot7_20261112/agents/loader7/NOTES.md")),cases=cases))
    print("[modelled] C44 front",[(v["B"],v["T"],v["Q"],round(v["public_BE"],5),v["k0_window_needed"]) for v in cases if v["C"]==44],flush=True)
if __name__=="__main__":main()
