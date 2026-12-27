# Copyright 2026 Syed Asad Ali. Licensed under Apache-2.0. Credits: Syed Asad Ali, working with a team of AI agents (GPT-6 Astra Pro, Gemini 4 Argon, Fable 5.2, Mythos 5.2 and Opus 5.5), with Claude Science supporting the research.
"""Emit and prove a sector-trained table only after separate numerical admission and a measured rank-44 endpoint."""
from sector_search import *
import importlib.util
def main():
    safe_job();tag=sys.argv[1]
    p=own(HERE/(tag+".npz"));small=json.loads(own(HERE/(tag+"_bound.json")).read_text());fit=arrays(HERE/(tag+"_fit.npz"))
    assert str(fit["source_sha"])==small["frozen_sha"]==sha(p) and small["full"]["ranks"]["352"]["lower"]<=.015 and float(fit["mHa2"])<=19.99999**2
    model=json.loads(own(DIR/(tag+"_model.json")).read_text());f=own(DIR/model["law"]);assert sha(f)==model["law_sha"]
    law=json.loads(f.read_text());hit=law["hits"][model["hit"]];k=model["k"]
    sys.path.insert(0,str(own(PKG/"compiler")));sys.path.insert(0,str(own(QK/"local_team/dqi_arch/mac_runtime")))
    import kickmix as km
    from extract_matching import matching
    from emit_plan import emit
    from prove_loader_branches import prove_one
    from gauge_plan_fit import cross_tensor
    pairs,cert=matching(dict(parts=law["parts"],cuts=hit["cuts"],k=k))
    B=law["B"];spec=[dict(l1=to_physical(v[2],B),l2=to_physical(v[3],B),out=v[4]) for v in pairs]
    assert len(spec)*2==law["dim"]
    cols=[outer(p[l],p["out"]) for p in spec for l in ("l1","l2")]
    assert len(basis(cols))==len(cols)
    base=json.loads(own(PKG/"plans"/f"angle_k_{k}.json").read_text());w=arrays(p)["words"].astype(np.uint8)
    tail=np.array(base["padding_completion"]["words"],np.uint8);tail[:,5*k:5*k+5]^=np.array(model["tail"],np.uint8)
    padded=np.vstack((w,tail))
    target=cross_tensor(padded,k);span=basis(cols)
    assert all(reduce(x,span)==0 for x in target[1:])
    out=output(DIR/"compiled"/tag);out.mkdir(parents=True,exist_ok=True)
    state=dict(k=k,explicit_products=spec,explicit_certificate=dict(cert,method="matched sector space trained on heavy high-address blocks with exact completion of remaining rows",low_basis_dual_rows=base["explicit_certificate"]["low_basis_dual_rows"],source_law_sha=sha(f)),
        padding_completion=dict(version=1,first_unused_address=1220,word_width=75,real_word_prefix_sha256=hashlib.sha256(w.tobytes()).hexdigest(),words=tail.astype(int).tolist()))
    save_json(out/f"angle_k_{k}.json",state)
    src=out/f"angle_k_{k}.kmx"
    rep=emit(state,padded,src)
    src.write_text(src.read_text().replace('REGISTER r0 "selection"','REGISTER r0 "selection" # '+CREDIT,1))
    side=src.with_suffix(".plan.json")
    if side.exists():side.write_text(json.dumps(dict(copyright=CREDIT,**json.loads(side.read_text())),indent=1)+"\n")
    binary=src.with_suffix(".kmb");circ=km.Circuit.from_file(str(src));circ.to_file(str(binary),format="kmb")
    used=km.Circuit.from_file(str(binary));proof=[prove_one(src,w,k,rev) for rev in (False,True)]
    counted=used.operation_statistics().num_toffoli_like
    assert all(q["all_phase_coefficients_zero"] and q["toffoli_count"]==counted for q in proof)
    assert counted==rep["toffoli_count"] and counted<=len(spec)+75 and used.num_qubits<=128
    save_json(out/"compiled.json",dict(label="[measured] real binary and symbolic forward and reverse checks at every legal address",
        k=k,toffolis=counted,width=used.num_qubits,source_sha=sha(src),binary_sha=sha(binary),plan_sha=sha(out/f"angle_k_{k}.json"),proof=proof))
    print("[measured]",tag,"products",len(spec),"actual Toffolis",counted,"width",used.num_qubits,"both branches exact",sha(binary),flush=True)
if __name__=="__main__":main()
