# Copyright 2026 Syed Asad Ali. Licensed under Apache-2.0. Credits: Syed Asad Ali, working with a team of AI agents (GPT-6 Astra Pro, Gemini 4 Argon, Fable 5.2, Mythos 5.2 and Opus 5.5), with Claude Science supporting the research.
"""Learn shared low-address Boolean features for the early differential bits from weighted rows."""
from design import *
def charts(raw):
    # delta between physical batches 2 and 3, in blocks by high address and lane.
    a=np.zeros((1232,5),np.uint8);a[:1220]=(raw[:,10:15]^raw[:,15:20])&1
    return a.reshape(77,16,5).transpose(0,2,1).reshape(-1,16)
def code(features):
    c=np.stack([np.ones(16,np.uint8),*features])
    return (((np.arange(1<<len(c))[:,None]>>np.arange(len(c)))&1)@c%2).astype(np.uint8)
def fitcode(b,wt,axes,steps,rng):
    main=b.reshape(77,5,16)[:,axes].reshape(-1,16)
    pw=wt.reshape(77,5,16)[:,axes].reshape(-1,16)
    def loss(features):
        cc=code(features)
        # d(row,pattern) = 1/2 weight - 1/2 signed weighted agreement.
        se=(1-2*main.astype(float))*pw
        vals=se@cc.T
        ix=np.argmin(vals,axis=1)
        return float((pw*(main!=cc[ix])).sum()),ix,cc
    best=None
    for start in range(2 if steps else 1):
        ss=([((np.arange(16)>>k)&1).astype(np.uint8) for k in range(4)] if start==0 else list(rng.integers(0,2,(4,16),dtype=np.uint8)))
        bestnow,idx,cc=loss(ss)
        for it in range(steps):
            # Keep independent nonlinear functions. A single-entry change reassigns which codeword
            # reaches a given physical row; arbitrary Boolean low features have the same four-input cache.
            order=rng.permutation(64);move=None
            for v in order:
                i,j=divmod(int(v),16);ss[i][j]^=1;value,ii,cd=loss(ss)
                if len(np.unique(cd,axis=0))==32 and value<bestnow-1e-13:
                    if move is None or value<move[0]:move=(value,i,j,ii,cd)
                ss[i][j]^=1
            if move is None:break
            bestnow,i,j,idx,cc=move;ss[i][j]^=1
        if best is None or bestnow<best[0]:best=(bestnow,cc[idx].copy(),[p.tolist() for p in ss])
    return best
def main():
    safe_job();ap=argparse.ArgumentParser();ap.add_argument("--physical",action="store_true");ap.add_argument("--run",type=int,default=1);a=ap.parse_args()
    assert (DIR/"channel_prices.json").is_file()
    base=arrays(PKG/"submission.npz");raw=base["angle_words"].astype(np.uint8);ed=base["tree_edges"];w=arrays(SAFE/"a0_floor_weights.npz")["floor_w"]
    g=np.ones((1220,5));g[76:]=curvature(raw[76:]*1.*np.pi/128,decoder(raw[76:],ed,8).reshape(8,143,76),w,ed).reshape(-1,75)[:,10:15]*1e6*(np.pi/128)**2
    sign=np.where(raw[:,10:15]&1,-1,1)
    if a.physical:
        pilot=json.loads(own(HERE/"channel1m31n0_bound.json").read_text());assert pilot["sample"]["lower"]<.045
        menu=arrays(WORK/"parity_rows/menu.npz");assert str(menu["pinned_word_sha"])==PINS[PKG/"submission.npz"]
        for j in range(5):
            choices=np.flatnonzero(menu["ops"][:,0]==10+j);low=np.argmin(menu["cost"][:,choices],axis=1);ii=choices[low];rr=np.arange(1220)
            g[76:,j]=menu["cost"][rr,ii][76:];sign[76:,j]=menu["ops"][ii,1][76:]
    weight=np.zeros((1232,5));weight[:1220]=g
    wt=weight.reshape(77,16,5).transpose(0,2,1).reshape(-1,16)
    bb=charts(raw);rng=np.random.default_rng(902+a.run)
    for mask,steps in [(31,0),(31,20),(30,14),(29,14),(27,14),(15,14),(28,14)]:
        axes=list(bits(mask));cost,want,feat=fitcode(bb,wt,axes,steps,rng)
        hit=np.zeros((77,5,16),bool);hit[:,axes]=want.reshape(77,-1,16)!=bb.reshape(77,5,16)[:,axes]
        id=hit.transpose(0,2,1).reshape(-1,5)[:1220]
        y=raw.copy();y[:,10:15]=(raw[:,10:15].astype(np.int16)+sign*id).astype(np.uint8)
        assert np.array_equal(((raw^y)>>7)&1,((raw^y)>>6)&1)
        test=charts(y).reshape(77,5,16)[:,axes].transpose(0,2,1).reshape(-1,len(axes))[:1220]
        assert np.array_equal(test,want.reshape(77,-1,16).transpose(0,2,1).reshape(-1,len(axes))[:1220])
        tag=f"channel{a.run}m{mask}n{steps}";out=output(HERE/(tag+".npz"));assert not out.exists()
        np.savez_compressed(out,words=y,w=w,bits=8)
        save_json(HERE/(tag+"_freeze.json"),dict(label="[measured] source-only geometry for first scan; later tensor-trained finite menu tagged explicitly",uses_physical_menu=a.physical,
          designs={tag:dict(sha256=sha(out))},sample=list(range(17,2926,61)),features=feat,differential=3,physical_batch=2,lsb_lanes=axes,changed_cells=int(id.sum()),weighted_flips=cost,source_sha=PINS[PKG/"submission.npz"]))
        print("[measured] frozen",tag,"weighted single-cell objective",cost,"changed cells",id.sum(),flush=True)
if __name__=="__main__":main()
