# Copyright 2026 Syed Asad Ali. Licensed under Apache-2.0. Credits: Syed Asad Ali, working with a team of AI agents (GPT-6 Astra Pro, Gemini 4 Argon, Fable 5.2, Mythos 5.2 and Opus 5.5), with Claude Science supporting the research.
"""Measure physical high syndromes and unsampled kernel freedoms on the proposed packet pairs."""
from pair_laws import *
def main():
    safe_job()
    for k in range(1,15):
        st,B,base,F,T,rr=blocks_info(k);al=st["high_cache_plan"]["alpha"]
        s=[]
        for h in range(5,77):
            ls=[]
            for i in range(5):
                if (al>>h)&1:continue
                try:coordinates(1<<h,F[i]);ls.append(i)
                except ValueError:pass
            if ls:s.append([h,ls])
        print("[measured]",k,"dimensions/ranks/kernels",[(105-len(base[i]),len(F[i]),len(rr[i])) for i in range(5)],
              "singletons with at least one candidate",len(s),"at least two",sum(len(z)>1 for h,z in s),"first examples",s[:6],flush=True)
    print("[measured] finished",flush=True)
if __name__=="__main__":main()
