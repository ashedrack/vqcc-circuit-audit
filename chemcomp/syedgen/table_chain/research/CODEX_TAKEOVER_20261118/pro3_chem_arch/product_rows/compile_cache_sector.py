# Copyright 2026 Syed Asad Ali. Licensed under Apache-2.0. Credits: Syed Asad Ali, working with a team of AI agents (GPT-6 Astra Pro, Gemini 4 Argon, Fable 5.2, Mythos 5.2 and Opus 5.5), with Claude Science supporting the research.
"""Compile admitted learned words in the original high cache and prove every high and polar coefficient."""
from sector_search import *
import time
def main():
    safe_job();ap=argparse.ArgumentParser();ap.add_argument("tag");ap.add_argument("--trials",type=int,default=28);ap.add_argument("--first",type=int,default=0)
    a=ap.parse_args();tag=a.tag
    assert (DIR/"cache_prices.json").is_file()
    small=json.loads(own(HERE/(tag+"_bound.json")).read_text());fit=arrays(HERE/(tag+"_fit.npz"))
    wpfile=own(HERE/(tag+".npz")); assert sha(wpfile)==small["frozen_sha"]==str(fit["source_sha"])
    assert small["full"]["ranks"]["352"]["lower"]<=.015 and float(fit["mHa2"])<=19.99999**2
    model=json.loads(own(DIR/(tag+"_model.json")).read_text());lawpath=own(DIR/model["law"]);assert sha(lawpath)==model["law_sha"]
    law=json.loads(lawpath.read_text());k=law["k"];hit=law["hits"][model["hit"]];B=law["B"]
    sys.path[:0]=[str(own(PKG/"compiler")),str(own(PKG.parent/"scripts_rc")),str(own(QK/"local_team/dqi_arch/mac_runtime"))]
    import kickmix as km
    from emit_plan import emit
    from prove_loader_branches import prove_one
    from gauge_plan_fit import cross_tensor
    from sector_output_basis import close_correction,truth_from_anf
    from compile_cache import attached_coefficients,pure_high_syndrome,reordered_matching
    release_compiler=own(PKG/"compiler")
    sys.path.insert(0,str(release_compiler))
    import high_subspace_emitter,stream_compact
    assert all(Path(mod.__file__).resolve().parent==release_compiler for mod in (high_subspace_emitter,stream_compact))
    source=json.loads(own(PKG/"plans"/f"angle_k_{k}.json").read_text());alpha=source["high_cache_plan"]["alpha"]
    assert source["high_cache_plan"]["AND_count"]==68
    ww=arrays(wpfile)["words"].astype(np.uint8);tail=np.array(source["padding_completion"]["words"],np.uint8)
    d=np.array(model["tail"],np.uint8)
    for batch in range(k,15):tail[:,5*batch:5*batch+5]^=d
    padded=np.vstack((ww,tail));target=cross_tensor(padded,k);pure=pure_high_syndrome(padded,k,alpha)
    route=dict(k=k,parts=law["parts"],cuts=hit["cuts"])
    selected=None;seen=[]
    for tr in range(a.first,a.first+a.trials):
        pairs,cert=reordered_matching(route,773+tr,None if tr==0 else 10937+tr)
        spec=[dict(l1=to_physical(v[2],B),l2=to_physical(v[3],B),out=v[4]) for v in pairs]
        products,cols=attached_coefficients(spec,target)
        assert all(not((alpha&truth_from_anf(p[f])).bit_count()%2) for p in products for f in ("h1","h2"))
        selected,closure=close_correction(products,alpha,pure,seed=7893+tr)
        seen.append(closure["status"])
        if selected is not None:break
    if selected is None:
        print("[measured] no closing matching",tag,len(seen),seen,flush=True);return
    assert closure["status"]=="EXACT_SECTOR_OUTPUT_BASIS_CLOSURE"
    spec=[{f:int(p[f]) for f in ("l1","l2","out")} for p in selected]
    verifyproducts,cols=attached_coefficients(spec,target);assert verifyproducts==selected
    assert len(spec)==len(source["explicit_products"])-law["save"]
    out=output(DIR/"compiled"/tag);out.mkdir(parents=True,exist_ok=True)
    state=dict(k=k,explicit_products=spec,explicit_high_coefficients=[int(p[f]) for p in selected for f in ("h2","h1")],high_cache_plan=source["high_cache_plan"],
           explicit_certificate=dict(cert,method="learned high block syndrome with exact sector output correction",low_basis_dual_rows=source["explicit_certificate"]["low_basis_dual_rows"],source_law_sha=sha(lawpath),
              closure=closure["status"],matching_trial=tr,net_polar_obstruction=closure["final_obstruction"]),
           padding_completion=dict(version=1,first_unused_address=1220,word_width=75,real_word_prefix_sha256=hashlib.sha256(ww.tobytes()).hexdigest(),words=tail.astype(int).tolist()))
    plan=out/f"angle_k_{k}.json";save_json(plan,state);src=out/f"angle_k_{k}.kmx";rep=emit(state,padded,src)
    src.write_text(src.read_text().replace('REGISTER r0 "selection"','REGISTER r0 "selection" # '+CREDIT,1))
    side=src.with_suffix(".plan.json")
    if side.exists():side.write_text(json.dumps(dict(copyright=CREDIT,**json.loads(side.read_text())),indent=1)+"\n")
    binfile=src.with_suffix(".kmb");circ=km.Circuit.from_file(str(src));circ.to_file(str(binfile),format="kmb")
    actual=km.Circuit.from_file(str(binfile));tt=actual.operation_statistics().num_toffoli_like
    pf=[prove_one(src,ww,k,rev) for rev in (False,True)]
    assert tt==rep["toffoli_count"] and tt<=len(spec)+74 and actual.num_qubits<=128
    assert all(x["all_phase_coefficients_zero"] and x["toffoli_count"]==tt and x["addresses"]==1220 for x in pf)
    save_json(out/"compiled.json",dict(label="[measured] executable binary and exhaustive branch+HMR proofs at the admitted geometry",k=k,toffolis=tt,width=actual.num_qubits,binary_sha=sha(binfile),source_sha=sha(src),plan_sha=sha(plan),proof=pf,closure=closure["status"]))
    print("[measured]",tag,"actual",tt,actual.num_qubits,sha(binfile),"matched products",len(spec),"polar",closure["status"],flush=True)
if __name__=="__main__":main()
