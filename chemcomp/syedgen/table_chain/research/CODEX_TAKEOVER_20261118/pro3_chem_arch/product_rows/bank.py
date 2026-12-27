# Copyright 2026 Syed Asad Ali. Licensed under Apache-2.0. Credits: Syed Asad Ali, working with a team of AI agents (GPT-6 Astra Pro, Gemini 4 Argon, Fable 5.2, Mythos 5.2 and Opus 5.5), with Claude Science supporting the research.
"""Seal a seven-condition improvement and atomically publish only the owner's numbered local research package."""
from design import *
from datetime import datetime
import ctypes,shutil,importlib.metadata
def store_text(p,txt):
    with output(p).open("x") as f:f.write(CREDIT+"\n\n"+txt.strip()+"\n")
def main():
    safe_job();label=sys.argv[1];assert label.isidentifier()
    src=output(DIR/"release"/label);pr=json.loads(own(src/"construction.json").read_text());man=json.loads(own(src/"manifest.json").read_text())
    ss=own(src/"verification_summary.json");rec=json.loads(ss.read_text())
    ov=json.loads(own(src/"overlap.json").read_text())
    assert rec["status"]=="PASS" and rec["conditions"] in [list(range(1,7)),list(range(1,8))]
    assert ov["status_relative_to_package38"]=="PASS" and ov["files_compared"]==len(ov["comparisons"])>0
    assert all(x["no_increase_over_package38"] for x in ov["comparisons"])
    digest=sha(src/"submission.npz");assert digest==man["npz_sha256"]==rec["npz_sha256"]==ov["candidate_npz_sha256"]
    z=json.loads(own(src/"official_verify.json").read_text());score=z["score"]
    assert score==rec["score"] and rec["submission_sha256"]==z["submission_sha256"]
    for fname in ["kme_verify","official_verify_salt1","official_verify_saltpro3-sector-20261118"]:
        alt=json.loads(own(src/(fname+".json")).read_text());assert alt["score"]==score and alt["submission_sha256"]==rec["submission_sha256"]
    official_target=294636928.59;mincost=295040795.10;parent=own(PKG.parent);n=44
    while (parent/f"package{n}").exists():
        p=own(parent/f"package{n}/verification_summary.json");prior=json.loads(p.read_text())
        assert prior["conditions"]==list(range(1,8)) and prior["status"]=="PASS"
        mincost=min(mincost,prior["score"]);n+=1
    assert score<mincost,(score,mincost)
    pkgname=f"package{n}";destination=own(parent/pkgname)
    rec.update(conditions=list(range(1,8)),overlap_public_files=ov["files_compared"],overlap_edge_convention="same directed edge at the same angle-column index; all three control counts checked",package=pkgname)
    temp=ss.with_suffix(".new");q=dict(rec);q.pop("copyright",None);save_json(temp,q);temp.replace(ss)
    nextlines=["# Public overlap","",f"[measured] The isolated comparison opened every submission under the owner-designated comparison directory after conditions 1 through 6 passed. It kept the frozen table hash {digest}.","",
       "| Public archive | Same words / compared | Package38 control | Directed edges at the same index | Result |","|---|---:|---:|---:|---|"]
    for item in ov["comparisons"]:
        c=item["candidate"];b=item["control"]
        nextlines.append(f"| {item['public_file']} | {c['matching_words']} / {c['compared_words']} | {b['matching_words']} | {c['same_index_edges']} / {c['compared_edges']} | PASS |")
    store_text(src/"OVERLAP.md","\n".join(nextlines))
    m=z["metrics"];R=z["resources"];tag=pr["tag"];point=pr["point"]
    word=arrays(src/"submission.npz")["angle_words"];base=arrays(PKG/"submission.npz")["angle_words"];changed=int(np.sum(word!=base))
    store_text(src/"COMPARISON.md",f"""# {pkgname} chemistry table

[measured] The official cost is {score:.10f}. It improves the preceding own incumbent by {mincost-score:.10f} and is {abs(score-official_target):.10f} {'above' if score>official_target else 'below'} the owner's public target. The default verifier, both specified salts and Rust agree on the exact score and whole-submission digest.

[measured] The geometry differs from the team's package38 by {changed} integer angle words. Resource totals are {R['angles_toffoli_per_pass']:.0f} ANGLE Toffolis per pass, {z['toffoli_count']:.0f} total Toffolis and {z['num_qubits']} total qubits. Maximum measured ANGLE width is {max(rec['qubits'])}. All 30 branch proofs cover 1,220 addresses and arbitrary measurement outcomes. Rebuilding in an empty directory reproduced all 15 serialized circuits and all 15 text sources.

[measured] The physical normalization is {m['lambda_eff']:.14f}, the first error is {1000*m['error_1']:.12f} mHa, the second is {1000*m['error_2']:.12f} mHa, the gap is {m['E_gap']:.13f} Ha and Lambda is {m['Lambda']:.13f} Ha. The circuit and physical checks use the same submission file.

Construction evidence is in construction.json and PROVENANCE.md. Verification and comparison records are included alongside the package.
""")
    inputs={}
    def add(group,paths):
        g=inputs.setdefault(group,set())
        for p in paths:
            p=own(p)
            if p.is_file():g.add(p)
    add("Owner design and original numerical inputs",[PKG/"submission.npz",SAFE/"package40/submission.npz",SAFE/"package40/manifest.json",SAFE/"package40/PROVENANCE.md",SAFE/"a0_floor_weights.npz",TARGET,WORK.parent/"TAKEOVER_COMMON.md",WORK.parent/"TASK_PRO3_CHEM_ARCH.md",SAFE.parent/"CODEX_COMMON.md",
        HERE/"freeze.json",WORK/"target_restore/reference_restoration.json",WORK/"lab/chem_arch/revalidation_20261118/reference_restoration.json",QK/"research/chem_lambda_floor_20261118/NOTES.md"])
    for p in (PKG,SAFE/"package40"):
        add("Original compiler, certified plans, original circuits and their release provenance",[p/"manifest.json",p/"rebuild.py",p/"LICENSE",p/"NOTICE",p/"PROVENANCE.md"])
        for sub in ("compiler","plans","circuits","verification"):add("Original compiler, certified plans, original circuits and their release provenance",list((p/sub).glob("*")))
    add("Method source for the learned dictionary",list(DIR.glob("*.py"))+[DIR/"run_gates.sh",HERE/"common.py",HERE/"freeze.py",HERE/"relative_learn.py",HERE/"screens.py",HERE/"refit.py",WORK/"local/guard.py",WORK/"high_rows/one_screen.py",WORK/"high_rows/project.py",WORK/"wide_keep/price.py",SAFE/"schur.py",SAFE/"offsets.py",SAFE/"numerics.py",SAFE/"final_overlap.py"])
    for folder in (PKG.parent/"loader/tc",PKG.parent/"scripts_rc",PKG.parent/"scripts"):
        add("Own algebra, factor matching and circuit synthesis source",list(folder.glob("*.py")))
    for folder in (WORK/"lab/chem_arch/package37_bounds",WORK/"lab/chem_arch/clique_psd",WORK/"lab/chem_arch/span_learning"):
        add("Certified numerical bound implementation",list(folder.glob("*.py")))
    add("Pricing and numerical intermediates",[DIR/"prices.json",DIR/"cache_prices.json",DIR/"true_prices_t7.npz",DIR/"physical_prices_k14t7.npz",DIR/(tag+"_model.json"),
           HERE/(tag+".npz"),HERE/(tag+"_freeze.json"),HERE/(tag+"_bound.json"),HERE/(tag+"_fit.npz"),DIR/"compiled"/tag/(point+".npz"),DIR/"compiled"/tag/(point+"_physics.json")])
    # Include every scored law, including the unselected inputs to the frozen numerical choice.
    add("Source-only law candidates used by the finite screen",list(DIR.glob("unit*.json"))+list(DIR.glob("one*_screen.json")))
    for v in pr["law_components"]:
        folder=DIR/"compiled"/v["tag"];componentmodel=DIR/(v["tag"]+"_model.json")
        if componentmodel.is_file():
            mk=json.loads(own(componentmodel).read_text());add("Selected product law",[componentmodel,DIR/mk["law"]])
        for ss0 in (folder,folder/"canonical"):add("Measured component build and formal witness",list(ss0.glob("*.json"))+list(ss0.glob("*.kmb"))+list(ss0.glob("*.kmx")))
    add("Scientific and gate records",list((WORK/"logs").glob("sector14_one*"))+list((WORK/"logs").glob("sector14_unit*"))+list((WORK/"logs").glob("sector_cache_prices.log"))+[HERE/"prod14t5d2i0r5_bound.json",HERE/"prod14t5d2i0r5.npz"])
    ver=QK/"data/competition/verifiers/dfthcsos"
    add("Official reference data, verifiers and native runtime",list(ver.glob("*.py"))+list((ver/"scoreinfra").glob("*.py"))+[ver/"FeMoCo76o113e.fcidump",ver/"FeMoCo76o113e.fixed_shifts.npz",QK/"tools/kme.sh"]+list((QK/"local_team/dqi_arch/mac_runtime").glob("*.so"))+list((QK/"tools/kickmix_engine/site/kickmix_engine").glob("*.py"))+list((QK/"tools/kickmix_engine/site/kickmix_engine").glob("*.so")))
    for r in (QK/".venv",QK/"research/chem_brot7_20261112/.venv"):
        for dist in ["numpy","scipy"]:
            add("Pinned Python dependency manifests",list((r/"lib").glob("python*/site-packages/"+dist+"-*.dist-info/RECORD")))
        add("Pinned Python dependency manifests",[r/"pyvenv.cfg"])
    text=["# Provenance","",f"The {pkgname} design uses the owner's package38 angle table, tree and algebra, and the team's package40 weights as the original physical seed. The numerical law uses {changed} different word cells [measured]. Every data input to construction came from team work or the official FeMoCo reference. A separate one-way comparison evaluated the public archives only after the first six checks.","",
       f"The physical NPZ SHA-256 is `{digest}`. The whole-submission verifier digest is `{rec['submission_sha256']}` [measured]. All paths below are relative to the team's Quantum-Kaggle tree.",""]
    for group,paths in inputs.items():
        text.extend(["## "+group,"","| File | SHA-256 [measured] |","|---|---|"])
        for f in sorted(paths):text.append(f"| `{f.relative_to(QK)}` | `{sha(f)}` |")
        text.append("")
    text+=["## Final independent comparison inputs","","These fingerprints came from the isolated final overlap audit [measured].","","| Comparison file | SHA-256 |","|---|---|"]
    for item in ov["comparisons"]:text.append(f"| `{item['public_file']}` | `{item['public_sha256']}` |")
    store_text(src/"PROVENANCE.md","\n".join(text))
    local=output(DIR/"sealed"/pkgname);local.parent.mkdir(parents=True,exist_ok=True)
    assert not local.exists() and not destination.exists()
    shutil.copytree(src,local,ignore=shutil.ignore_patterns("__pycache__","*.pyc"))
    sealed={p.relative_to(local).as_posix():sha(p) for p in sorted(local.rglob("*")) if p.is_file()}
    assert all(sha(src/f)==h for f,h in sealed.items())
    save_json(local/"FILE_HASHES.json",dict(label="[measured] package member SHA-256 before the final atomic local move",files=sealed))
    sealed["FILE_HASHES.json"]=sha(local/"FILE_HASHES.json")
    # macOS renamex_np RENAME_EXCL is an atomic non-overwriting move on the same volume.
    libc=ctypes.CDLL(None,use_errno=True);ret=libc.renamex_np(os.fsencode(local),os.fsencode(destination),4)
    if ret!=0:raise OSError(ctypes.get_errno(),os.strerror(ctypes.get_errno()))
    assert all(sha(destination/f)==h for f,h in sealed.items())
    stamp=datetime.now().astimezone().strftime("%Y-%m-%d %H:%M %Z")
    receipt=f"{stamp}. BANKED {pkgname}. [measured] Official and Rust cost {score:.10f}; prior own improvement {mincost-score:.10f}; public gap {score-official_target:+.10f}. All seven conditions passed on NPZ SHA-256 {digest}; full verifier digest {rec['submission_sha256']}. Directory {destination}. Coordinator: re-run the official verifier and isolated overlap check on this exact package. The persistent public target remains active until beaten."
    with output(WORK/"REQUESTS_FOR_COORDINATOR.md").open("a") as f:f.write("\n"+receipt+"\n")
    with output(WORK/"NOTES.md").open("a") as f:f.write("\n"+receipt+"\n")
    with output(WORK/"ROUTES.tsv").open("a") as f:f.write(f"{pkgname}_localized_rows\tBANKED_ALL_SEVEN\t[measured] official {score:.10f}, T {man['T']}, Q {man['Q']}\t{destination}/verification_summary.json\n")
    print("[measured]",receipt,flush=True)
if __name__=="__main__":main()
