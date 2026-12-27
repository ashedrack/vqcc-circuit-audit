# Copyright 2026 Syed Asad Ali. Licensed under Apache-2.0. Credits: Syed Asad Ali, working with a team of AI agents (GPT-6 Astra Pro, Gemini 4 Argon, Fable 5.2, Mythos 5.2 and Opus 5.5), with Claude Science supporting the research.
"""Trace why a certified source decomposition loses pairability under a localized output constraint."""
from pair_laws import *
def main():
    safe_job();rng=random.Random(431)
    for k,h in [(4,11),(8,11),(12,5),(13,15),(14,11)]:
        st,B,base,F,T,rr=blocks_info(k);root=dict(k=k,parts=[list(range(3*i,3*i+3)) for i in range(5)]);P,_=candidates(root,base)
        ds=2*len(st["explicit_products"]);pr=rank_pairs(P,rng)
        print("[measured] source",k,"target",ds,"span",len(basis(x for pair in P for x in pair[:2])),"pair rank",pr,flush=True)
        opts=[]
        for j in range(5):
            try:c=coordinates(1<<h,F[j])
            except ValueError:continue
            for m in range(1<<len(rr[j])):
                q=reduce(coordinates(c^xorcols(rr[j],m),T[j]),basis(base[j]))
                if q and potential(base[j]+[q]):opts.append((j,q))
        spans=[];ranks=[]
        for (i,v),(j,q) in itertools.combinations(opts,2):
            add=[[] for _ in base];add[i].append(v);add[j].append(q)
            cuts=[b+e for b,e in zip(base,add)]
            if i==j and len(basis(cuts[i]))!=len(cuts[i]):continue
            p,_=candidates(root,cuts);z=len(basis(x for a in p for x in a[:2]));spans.append(z)
            if z==ds-2:ranks.append(rank_pairs(p,rng))
        print("[measured] site",h,"eligible directions",len(opts),"complete spans",spans.count(ds-2),"largest span",max(spans,default=0),"largest pair rank",max(ranks,default=0),"good",ranks.count(ds-2),flush=True)
if __name__=="__main__":main()
