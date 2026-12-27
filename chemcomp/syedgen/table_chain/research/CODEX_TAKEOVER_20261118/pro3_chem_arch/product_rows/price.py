# Copyright 2026 Syed Asad Ali. Licensed under Apache-2.0. Credits: Syed Asad Ali, working with a team of AI agents (GPT-6 Astra Pro, Gemini 4 Argon, Fable 5.2, Mythos 5.2 and Opus 5.5), with Claude Science supporting the research.
"""Price an explicit matched-product deletion plus arbitrary complete high corrections, before geometry training."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"wide_keep"))
from price import *
DIR=output(WORK/"product_rows")
def main():
    safe_job();a,ab,heur,Q=terms(8,143,44,8,5)
    base=json.loads(own(PKG/"manifest.json").read_text())["loaders"]
    results=[]
    for k in (2,3,11,12,13,14):
        src=json.loads(own(PKG/"plans"/f"angle_k_{k}.json").read_text())
        n=len(src["explicit_products"]);hc=src["high_cache_plan"]["AND_count"]
        assert base[k]["toffoli_per_call"]==n+hc+6 and hc==68
        for s in (2,3,5,8,12,16):
            # Full high cache supports every polar correction. Preserve the five input helpers
            # and the six low ANDs. The other fourteen differential maps keep their gate counts.
            new=n-s+69+6;L=4029-base[k]["toffoli_per_call"]+new;T=heur+2*L
            results.append(dict(k=k,dropped=s,changed_loader_upper=new,pass_upper=L,T=T,Q=Q,width=126,
                upper_topology_cost_at_floor=LF*T*Q,public_BE=PUBLIC/(T*Q),own_BE=BEST/(T*Q)))
    save_json(DIR/"prices.json",dict(label="[modelled] constructive static ceiling for any table in the retained product subspace",cases=results))
    for r in results[-6:]:print("[modelled]",r,flush=True)
if __name__=="__main__":main()
