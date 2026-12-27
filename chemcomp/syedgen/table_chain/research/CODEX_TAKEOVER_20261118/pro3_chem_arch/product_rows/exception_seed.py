# Copyright 2026 Syed Asad Ali. Licensed under Apache-2.0. Credits: Syed Asad Ali, working with a team of AI agents (GPT-6 Astra Pro, Gemini 4 Argon, Fable 5.2, Mythos 5.2 and Opus 5.5), with Claude Science supporting the research.
"""Freeze a seeded rank-two Boolean correction using only a predecessor's captured integer geometry."""
from design import *
def store(name,words,weights,edges,meta):
    dst=output(HERE/(name+".npz"));assert not dst.exists()
    np.savez_compressed(dst,words=words,w=weights,bits=8,edges=edges)
    save_json(HERE/(name+"_freeze.json"),dict(label="[measured] separately frozen rank-two selection correction on own coded backbone",designs={name:dict(sha256=sha(dst))},sample=list(range(17,2926,61)),**meta))
def main():
    safe_job(); assert (DIR/"exception_prices.json").is_file()
    src=arrays(HERE/"relative44.npz");raw=src["words"].astype(np.uint8);w=src["w"];ed=src["edges"]
    row=np.arange(len(raw));hh,lo=np.divmod(row,16)
    unit=np.sum(w*w,axis=2).ravel();importance=np.r_[np.zeros(76)+np.max(unit),unit,np.zeros(12)].reshape(77,16)
    sec=np.argsort(np.sum(importance[:,[3,9,11,15]],axis=1))[0:8];sec=sec[sec>=5]
    support=np.isin(hh,sec)&np.isin(lo,[3,9,11,15])
    support^=np.isin(hh,sec[::2])&np.isin(lo,[1,7,8])
    assert not support[:76].any();out=raw.copy();out[np.ix_(support,[5,7])]^=1
    store("rankpatch0",out,w,ed,dict(source_sha=sha(HERE/"relative44.npz"),trained_on_tensor=False,changed_rows=int(support.sum()),columns=[5,7],blocks=sec.astype(int).tolist()))
    print("[measured] source-only two-selector seed",np.sum(support),sec,flush=True)
if __name__=="__main__":main()
