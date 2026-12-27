# Copyright 2026 Syed Asad Ali. Licensed under Apache-2.0. Credits: Syed Asad Ali, working with a team of AI agents (GPT-6 Astra Pro, Gemini 4 Argon, Fable 5.2, Mythos 5.2 and Opus 5.5), with Claude Science supporting the research.
"""Price retained high-cache designs and commuting schedules before inspecting their geometry."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"wide_keep"))
from price import *
def main():
    safe_job();h=terms(8,143,44,8,5);src=json.loads(own(PKG/"manifest.json").read_text())
    data=[]
    for s in [1,2,3,4,6,8,10,11,12,14,22,30,45,60]:
        for c in [44,45]:
            A,b,heu,q=terms(8,143,c,8,5);L=4029-s;t=heu+2*L
            data.append(dict(total_saved=s,copies=c,L=L,T=t,Q=q,paid_high=68,bank_BE=BEST/(q*t),public_BE=PUBLIC/(q*t),price_at_floor=LF*q*t))
    draft=dict(label="[modelled] known 68-AND high space, 6 low ANDs, one Toffoli per matched product, at the quoted original heuristic. Acceptance requires independent exact high operands, combined polarization correction, explicit width <=128 and physical caps.",
          cases=data,commuting_order=dict(shape=[8,143,44],original_counts=[x["toffoli_per_call"] for x in src["loaders"]],
             schedule_candidate="Reuse all old adjacent transitions, including when traversed backwards. Fresh transitions model 185-189 matched pairs plus 69 high and 6 low. Measured table and compiled native plans must validate each new transition."))
    save_json(WORK/"product_rows/cache_prices.json",draft)
    for z in data:
        if z["copies"]==44 and z["total_saved"] in (1,2,11):print("[modelled]",z,flush=True)
if __name__=="__main__":main()
