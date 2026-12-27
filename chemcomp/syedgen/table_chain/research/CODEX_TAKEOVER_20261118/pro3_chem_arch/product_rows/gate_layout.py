# Copyright 2026 Syed Asad Ali. Licensed under Apache-2.0. Credits: Syed Asad Ali, working with a team of AI agents (GPT-6 Astra Pro, Gemini 4 Argon, Fable 5.2, Mythos 5.2 and Opus 5.5), with Claude Science supporting the research.
"""Set up the flat verifier directory, clean rebuild, and bound gate receipts for a single staged table."""
from design import *
from incumbent import current as bank_cost
import shutil
def logged(p):
    raw=own(p).read_text();decoder=json.JSONDecoder()
    footer=json.loads(raw.splitlines()[-1]);assert footer["status"]==0 and footer["stop"] is None
    vals=[]
    for line in range(len(raw)):
        if raw[line]=="{" and (line==0 or raw[line-1]=="\n"):
            try:obj,_=decoder.raw_decode(raw[line:])
            except ValueError:continue
            if obj.get("status")=="PASS" and "score" in obj:vals.append(obj)
    assert len(vals)==1,(p,len(vals));return vals[0]
def rw(p,z):
    q=dict(z);q.pop("copyright",None)
    tmp=output(p.with_name(p.name+".new"));save_json(tmp,q);tmp.replace(output(p))
def main():
    safe_job();cmd,label=sys.argv[1:3];pkg=output(DIR/"release"/label);work=output(DIR/"release_checks"/label)
    man=json.loads(own(pkg/"manifest.json").read_text());loaders=man["loaders"]
    assert sha(pkg/"submission.npz")==man["npz_sha256"] and len(loaders)==15
    if cmd=="arrange":
        work.mkdir(parents=True,exist_ok=False);flat=output(work/"flat");flat.mkdir()
        shutil.copyfile(own(pkg/"submission.npz"),output(flat/"submission.npz"))
        for c in loaders:
            fn=f"angle_k_{c['k']}.kmb";src=own(pkg/"circuits"/fn);assert sha(src)==c["sha256"]
            shutil.copyfile(src,output(flat/fn))
        clean=output(work/"clean");clean.mkdir()
        for f in ["submission.npz","manifest.json","rebuild.py"]:shutil.copy2(own(pkg/f),output(clean/f))
        for d in ["plans","compiler"]:shutil.copytree(own(pkg/d),output(clean/d))
        assert not (clean/"circuits").exists() and not (clean/"sources").exists()
    elif cmd=="first6":
        proof=json.loads(own(pkg/"all_branch_proof.json").read_text())
        assert proof["status"]=="PASS" and proof["all_HMR_outcomes"] and len(proof["checks"])==30
        assert {(p["loader"],p["direction"]) for p in proof["checks"]}=={(k,d) for k in range(15) for d in ["current_to_previous","previous_to_current"]}
        for p in proof["checks"]:
            assert p["addresses"]==1220 and p["all_phase_coefficients_zero"] and p["toffoli_count"]==loaders[p["loader"]]["toffoli_per_call"]
            assert p["source_sha256"]==sha(pkg/"sources"/f"angle_k_{p['loader']}.kmx")
        rw(pkg/"all_branch_proof.json",proof)
        scores={}
        for name in ["official_verify","official_verify_salt1","official_verify_saltpro3-sector-20261118","kme_verify"]:
            report=logged(pkg/(name+".log"));scores[name]=report
            m=report["metrics"];R=report["resources"]
            assert max(m["error_1"],m["error_2"])<=.01999999 and m["E_gap"]>3.914898 and m["Lambda"]>49 and m["gap_in_domain"]
            assert m["E_gap"]*(2*m["Lambda"]-m["E_gap"])>0 and all(x["qubits"]<=128 for x in loaders) and R["angles_within_cap"]
            assert report["verified_shots"]==78080 and report["num_circuits"]==15 and R["angles_toffoli_per_pass"]==man["L"]
            assert report["toffoli_count"]==man["T"] and report["num_qubits"]==man["Q"]
            assert report["score"]<bank_cost()
            save_json(pkg/(name+".json"),report)
        default=scores["official_verify"]
        assert all(z["score"]==default["score"] and z["submission_sha256"]==default["submission_sha256"] for z in scores.values())
        clean=own(work/"clean");reb=[]
        for c in loaders:
            k=c["k"];nm=f"angle_k_{k}"
            for sub,ext in [("circuits",".kmb"),("sources",".kmx")]:
                pa=own(pkg/sub/(nm+ext));pb=own(clean/sub/(nm+ext));assert pa.read_bytes()==pb.read_bytes()
            digest=sha(clean/"circuits"/(nm+".kmb"));assert digest==c["sha256"]
            reb.append(dict(k=k,sha256=digest,source_sha256=sha(clean/"sources"/(nm+".kmx"))))
        save_json(pkg/"rebuild_verification.json",dict(label="[measured]",status="PASS",clean_directory=True,binary_and_source_identical=reb))
        save_json(pkg/"verification_summary.json",dict(label="[measured] all reported data came from this frozen package",status="PASS",conditions=list(range(1,7)),score=default["score"],
                lambda_eff=default["lambda_eff"],metrics=default["metrics"],counts=[c["toffoli_per_call"] for c in loaders],qubits=[c["qubits"] for c in loaders],
                salts=["","1","pro3-sector-20261118"],npz_sha256=man["npz_sha256"],submission_sha256=default["submission_sha256"],
                verifier_sha256=sha(QK/"data/competition/verifiers/dfthcsos/verify.py")))
        print("[measured] six conditions passed; official cost",default["score"],"verifier digest",default["submission_sha256"],flush=True)
    else:raise ValueError(cmd)
if __name__=="__main__":main()
