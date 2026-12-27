# Copyright 2026 Syed Asad Ali. Licensed under Apache-2.0. Credits: Syed Asad Ali, working with a team of AI agents (GPT-6 Astra Pro, Gemini 4 Argon, Fable 5.2, Mythos 5.2 and Opus 5.5), with Claude Science supporting the research.
"""Measure one-body eigenvalue allocation and exact assignment under single protected-block changes."""
from block_score import *
def main():
    safe_job();assert (DIR/"cache_prices.json").is_file()
    p=PKG.parent/"package45/submission.npz";z=arrays(p);inp=load_inputs(p);hp=physical(z,inp)
    e,V=np.linalg.eigh(hp);raw=z["angle_words"].astype(np.uint8);u=decoder(raw[:76],z["tree_edges"],8)
    _,idx=linear_sum_assignment(-abs(u@V));m=e[idx];sort=np.argsort(abs(m))
    print("[measured] smallest absolute eigenvalues mHa",[(int(j),round(1000*m[j],3)) for j in sort[:18]],flush=True)
    print("[measured] 16-row block sorted absolute-eigenvalue ranges mHa",[(i,round(1000*min(abs(m[i:i+16])),3),round(1000*max(abs(m[i:i+16])),3)) for i in range(0,76,16)],flush=True)
    def exact(x):
        _,ii=linear_sum_assignment(-abs(x@V));return np.linalg.norm((x.T*e[ii])@x-hp)*1000
    m0=exact(u);assert m0<20
    print("[measured] control E1",m0,"minimum four-eigen root-sum-square",1000*np.linalg.norm(m[sort[:4]]),"16 lowest",1000*np.linalg.norm(m[sort[:16]]),flush=True)
    save_json(DIR/"one_block_eigen.json",dict(label="[measured] source-only onebody spectrum and Hungarian assignment; magnitude norms are sensitivity indicators",eigenvalues_Ha=m.tolist(),sorted_addresses=sort.tolist(),onebody_mHa=m0,source_sha=sha(p)))
if __name__=="__main__":main()
