# Copyright 2026 Syed Asad Ali. Licensed under Apache-2.0. Credits: Syed Asad Ali, working with a team of AI agents (GPT-6 Astra Pro, Gemini 4 Argon, Fable 5.2, Mythos 5.2 and Opus 5.5), with Claude Science supporting the research.
"""Census legal per-lane swaps, actual projector identity, high-cache syndromes and tensor ranks."""
from commuting_edges import *
from pathlib import Path
import traceback
def main():
    safe_job();assert (DIR/"lane_order_prices.json").is_file()
    root=own(PKG.parent/"package47");inp=arrays(root/"submission.npz");ww=inp["angle_words"].astype(np.uint8);ed=inp["tree_edges"]
    rec=json.loads(own(root/"verification_summary.json").read_text());assert rec["conditions"]==list(range(1,8))
    tag="one14n1i0h11t7fa3056";cert=json.loads(own(HERE/(tag+"_bound.json")).read_text())
    assert cert["frozen_sha"]==sha(HERE/(tag+".npz")) and np.array_equal(ww,arrays(HERE/(tag+".npz"))["words"])
    u=decoder(ww,ed,8);support=[set(z) for z in ed.tolist()];counts=[z["toffoli_per_call"] for z in json.loads(own(root/"manifest.json").read_text())["loaders"]]
    assert sum(counts)==4028
    spans=[];scores=[];ranges=[];planes=[];ts0=[]
    for k in range(15):
        pl=json.loads(own(root/"plans"/f"angle_k_{k}.json").read_text())
        spans.append(basis(outer(p[x],p["out"]) for p in pl["explicit_products"] for x in ("l1","l2") if p[x]))
        tar=cross_tensor(ww,k);_,rank=coordinate_ranks(tar);ranges.append(rank)
        scores.append(classify(rank)[1]);planes.append(pl.get("high_cache_plan",{}).get("alpha"))
        ts0.append(tar)
    seen=set();cases=[];cr=base_constraints(ww);memo={}
    def describe(out,k):
        d=out[:,5*k:5*k+5].copy()
        if k:d^=out[:,5*k-5:5*k]
        ky=(k,d.tobytes())
        if ky in memo:return memo[ky]
        tar=cross_tensor(out,k)
        miss=sum(bool(reduce(v,spans[k])) for v in tar[1:76])
        _,rank=coordinate_ranks(tar);mode,cp,_=classify(rank)
        low=batch_lowanf4(out,k)
        if k:low^=batch_lowanf4(out,k-1)
        al,_=alpha_space(cr+cross_vectors(low))
        ref=68 if planes[k] is not None else 69
        if not miss:
            est=counts[k]+int(al is None)-(69-ref==0)
        else:est=counts[k]+(cp-scores[k])+int(al is None)-int(planes[k] is None)
        ans=dict(k=k,affected_high_slices=miss,coordinate_ranks=rank,source_coordinate_ranks=ranges[k],mode=mode,new_plane=al is not None,source_plane=planes[k] is not None,estimated_count=int(est),native_count=counts[k],rank_sum_change=sum(rank)-sum(ranges[k]))
        memo[ky]=ans;return ans
    for k in range(14):
        for m in range(1,32):
            seq=np.arange(75)
            for j in bits(m):
                i=5*k+j;seq[i],seq[i+5]=seq[i+5],seq[i]
            if any(support[int(seq[i])]&support[int(seq[j])] for i in range(5*k,5*k+10) for j in range(i+1,5*k+10) if seq[i]>seq[j]):continue
            out=ww[:,seq];assert np.array_equal(decoder(out,ed[seq],8),u)
            assert np.array_equal(out[:,5*k:5*k+5]^out[:,5*k+5:5*k+10],ww[:,5*k:5*k+5]^ww[:,5*k+5:5*k+10])
            ids=[k]+([k+2] if k+2<15 else []);x=[describe(out,j) for j in ids]
            l=sum(counts)+sum(a["estimated_count"]-a["native_count"] for a in x)
            cases.append(dict(k=k,mask=m,edges=x,L_model=l,rank_sum=sum(a["rank_sum_change"] for a in x),miss=sum(a["affected_high_slices"] for a in x),plane_loss=sum(int(a["source_plane"])-int(a["new_plane"]) for a in x)))
    cases.sort(key=lambda r:(r["L_model"],r["rank_sum"],r["miss"]))
    exact=[z for z in cases if all(a["affected_high_slices"]==0 for a in z["edges"])]
    save_json(DIR/"lane_order_front.json",dict(label="[measured] every complete legal same-lane adjacent-swap schedule whose interior inversions are vertex-disjoint, decoded identity, coordinate ranks and native-plan span on the 75 determined nonlinear high columns; L_model assumes the empirical class transfer when a new plan is required.",source=sha(root/"submission.npz"),sample_mHa=1000*cert["sample"]["lower"],full_rank_lower_mHa=1000*cert["full"]["ranks"]["352"]["lower"],tested=len(cases),all_determined_cols_reused=len(exact),cases=cases))
    print("[measured] schedules, new deltas, entire source-column reuse",len(cases),len(memo),len(exact),"[modelled] best conditional (k,mask,L,rank sum,non-native-high)",[(v["k"],v["mask"],v["L_model"],v["rank_sum"],v["miss"]) for v in cases[:12]],flush=True)
if __name__=="__main__":main()
