# Copyright 2026 Syed Asad Ali. Licensed under Apache-2.0. Credits: Syed Asad Ali, working with a team of AI agents (GPT-6 Astra Pro, Gemini 4 Argon, Fable 5.2, Mythos 5.2 and Opus 5.5), with Claude Science supporting the research.
"""Select two individually light source cells on different address halves as a rank-two seed."""
from exception_seed import *
def main():
    safe_job();assert (DIR/"exception_prices.json").is_file()
    src=arrays(HERE/"relative44.npz");raw=src["words"].astype(np.uint8);ed=src["edges"];w=src["w"]
    u=decoder(raw[76:],ed,8);vt=raw[76:].copy();vt[:,[5,7]]^=1;v=decoder(vt,ed,8)
    wt=(w*w).sum(axis=2).ravel();loss=wt*np.maximum(0,1-np.sum(v*u,axis=1)**2)
    choice=np.flatnonzero((loss>1e-12)&(np.arange(1144)>=4));ix=choice[np.argsort(loss[choice])]
    a=int(ix[0])+76;b=next(int(j)+76 for j in ix if (j+76)//16!=a//16 and (j+76)%16!=a%16)
    out=raw.copy();out[np.ix_([a,b],[5,7])]^=1
    store("rankpatchs1",out,w,ed,dict(source_sha=sha(HERE/"relative44.npz"),trained_on_tensor=False,changed_rows=[a,b],columns=[5,7]))
    print("[measured] two ranked independent source cells",a,b,loss[[a-76,b-76]],flush=True)
if __name__=="__main__":main()
