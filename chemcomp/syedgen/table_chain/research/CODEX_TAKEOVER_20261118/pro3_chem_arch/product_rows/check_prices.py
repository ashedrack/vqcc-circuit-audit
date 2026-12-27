# Copyright 2026 Syed Asad Ali. Licensed under Apache-2.0. Credits: Syed Asad Ali, working with a team of AI agents (GPT-6 Astra Pro, Gemini 4 Argon, Fable 5.2, Mythos 5.2 and Opus 5.5), with Claude Science supporting the research.
from single_prices import *
from relative_learn import measure,solve_transport
def main():
    safe_job()
    z=arrays(PKG/"submission.npz");raw=z["angle_words"].astype(np.uint8);ed=z["tree_edges"]
    r,b,c=8,143,44;w=arrays(SAFE/"a0_floor_weights.npz")["floor_w"]
    t=np.load(verify(TARGET),mmap_mode="r")
    p=pack(words_to_u(raw[76:],ed)).reshape(r,b,-1);inv=np.linalg.inv(p@p.transpose(0,2,1));base=measure(p,w,t)
    costs=arrays(DIR/"true_prices_t7.npz")["prices"].reshape(1232,5,128)
    for row,j,mask in [(80,3,2),(429,1,127),(1181,4,9),(762,0,52),(1099,0,5),(102,2,7)]:
        new=raw[[row]].copy()
        new[0,70+j]^=np.uint8(mask|((mask&64)<<1))
        pg=p.copy();ri,bi=divmod(row-76,b);pg[ri,bi]=pack(words_to_u(new,ed))[0]
        changed=np.zeros((r,b),bool);changed[ri,bi]=True
        ww=solve_transport(p,inv,w,pg,changed)
        actual=measure(pg,ww,t)-base;cached=costs[row,j,mask]
        assert abs(actual-cached)<3e-6*max(1.,abs(actual)),(actual,cached)
        print("[measured] row, lane, mask, direct and priced change mHa2",row,j,mask,actual,cached,flush=True)
if __name__=="__main__":main()
