# Copyright 2026 Syed Asad Ali. Licensed under Apache-2.0. Credits: Syed Asad Ali, working with a team of AI agents (GPT-6 Astra Pro, Gemini 4 Argon, Fable 5.2, Mythos 5.2 and Opus 5.5), with Claude Science supporting the research.
"""Re-emit and independently prove a numerical candidate with the exact pinned release compiler."""
from design import *
import shutil
def main():
    safe_job();tag=sys.argv[1];root=own(DIR/"compiled"/tag);rec=json.loads(own(root/"compiled.json").read_text());k=rec["k"]
    compiler=own(SAFE/"package40/compiler");verification=own(SAFE/"package40/verification")
    sys.path[:0]=[str(compiler),str(verification),str(own(QK/"local_team/dqi_arch/mac_runtime"))]
    import high_subspace_emitter,stream_compact,emit_plan,kickmix
    from prove_loader_branches import prove_one
    assert all(Path(mod.__file__).resolve().parent==compiler for mod in (high_subspace_emitter,stream_compact,emit_plan))
    wf=own(HERE/(tag+".npz"));bound=json.loads(own(HERE/(tag+"_bound.json")).read_text());fit=arrays(HERE/(tag+"_fit.npz"))
    assert sha(wf)==str(fit["source_sha"])==bound["frozen_sha"] and bound["full"]["ranks"]["352"]["lower"]<=.015 and float(fit["mHa2"])<=19.99999**2
    words=arrays(wf)["words"].astype(np.uint8);plan=own(root/f"angle_k_{k}.json");state=json.loads(plan.read_text())
    assert sha(plan)==rec["plan_sha"];dest=output(root/"canonical");dest.mkdir(exist_ok=False)
    shutil.copy2(plan,dest/plan.name);padded=np.vstack((words,np.array(state["padding_completion"]["words"],np.uint8)))
    src=dest/f"angle_k_{k}.kmx";built=emit_plan.emit(state,padded,src)
    src.write_text(src.read_text().replace('REGISTER r0 "selection"','REGISTER r0 "selection" # '+CREDIT,1))
    side=src.with_suffix(".plan.json");side.write_text(json.dumps(dict(copyright=CREDIT,**json.loads(side.read_text())),indent=2)+"\n")
    circ=kickmix.Circuit.from_file(src);binary=src.with_suffix(".kmb");circ.to_file(binary,format="kmb");back=kickmix.Circuit.from_file(binary)
    count=back.operation_statistics().num_toffoli_like;pf=[prove_one(src,words,k,rev) for rev in (False,True)]
    assert count==rec["toffolis"]==built["toffoli_count"] and back.num_qubits<=128 and all(p["all_phase_coefficients_zero"] and p["toffoli_count"]==count for p in pf)
    save_json(dest/"compiled.json",dict(label="[measured] independent canonical release-emitter compile and both phase proofs, gates and digest audited from the serialized binary",
               k=k,toffolis=count,width=back.num_qubits,source_sha=sha(src),binary_sha=sha(binary),plan_sha=sha(plan),proof=pf,earlier_emitter_binary=rec["binary_sha"],
               emitter_sha=sha(compiler/"high_subspace_emitter.py"),stream_sha=sha(compiler/"stream_compact.py")))
    print("[measured] canonical component",count,back.num_qubits,sha(binary),flush=True)
if __name__=="__main__":main()
