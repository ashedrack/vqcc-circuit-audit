# Copyright 2026 Syed Asad Ali. Licensed under Apache-2.0. Credits: Syed Asad Ali, working with a team of AI agents (GPT-6 Astra Pro, Gemini 4 Argon, Fable 5.2, Mythos 5.2 and Opus 5.5), with Claude Science supporting the research.
"""Cap-constrained full physics for a proven cheaper table, using the owner's own Schur numerical kernel."""
from design import *
from incumbent import current as bank_cost
from types import ModuleType
import importlib.util
sys.path[:0]=[str(own(QK/"local_team/dqi_arch/mac_runtime")),str(own(QK/"data/competition/verifiers"))]
from dfthcsos.verify import load_inputs
from dfthcsos.scoreinfra import dfthc_math as M,reference
shim=ModuleType("local");shim.own=own;sys.modules["local"]=shim
schur_file=own(SAFE/"schur.py")
sp=importlib.util.spec_from_file_location("own_schur_numeric",schur_file);s=importlib.util.module_from_spec(sp);sp.loader.exec_module(s)
def metric(words,w,h,ed,inp):
    m=M.evaluate_dfthc_angle_words(words,w,h-w.sum(axis=1),inp.S,inp.beta_1,inp.ref,brot=8,tree_edges=ed,energy_upper=reference.UPPER_ENERGY)
    return {k:float(m[k]) for k in ("lambda_eff","error_1","error_2","E_gap","Lambda")}|{"gap_in_domain":bool(m["gap_in_domain"])}
def ok(x):
    return x["gap_in_domain"] and x["Lambda"]>49 and x["E_gap"]>3.914898 and max(x["error_1"],x["error_2"])<=.01999999
def main():
    safe_job();p=argparse.ArgumentParser();p.add_argument("tag");p.add_argument("seconds",type=int);p.add_argument("--from-file",default=None);p.add_argument("--name",default="face");p.add_argument("--weight-source",default=None);args=p.parse_args()
    assert 0<args.seconds<=800
    root=output(DIR/"compiled"/args.tag);compiled=json.loads(own(root/"compiled.json").read_text())
    z=arrays(own(SAFE/"package40/submission.npz"));words=arrays(HERE/(args.tag+".npz"))["words"].astype(np.int64)
    ed=z["tree_edges"];w=z["W"];h=z["H2_I"]
    seed_file=SAFE/"package40/submission.npz"
    if args.weight_source:
        assert not args.from_file
        seed_file=own(DIR/"compiled"/args.weight_source);assert seed_file.is_relative_to(DIR/"compiled")
        state=arrays(seed_file);assert np.array_equal(state["tree_edges"],ed) and state["W"].shape==w.shape
        w=state["W"];h=state["H2_I"]
    if args.from_file:
        seed_file=root/(args.from_file+".npz");prev=arrays(seed_file);assert np.array_equal(prev["angle_words"],words);w=prev["W"];h=prev["H2_I"]
    inp=load_inputs(own(SAFE/"package40/submission.npz"));T=np.load(verify(TARGET),mmap_mode="r")
    L=4029-259+compiled["toffolis"];Tcount=6662+2*L
    seed=metric(words,w,h,ed,inp);print("[measured] original physical weights on new words",seed,"resource product",427*Tcount,flush=True)
    engine=s.SchurActiveFaceEngine(words,ed,w,h,inp.ref,T,inp.S,inp.beta_1)
    a,info=s.run_schur_active_face_refit(engine,engine.pack_vec(w,h),budget_seconds=args.seconds,err_cap=.019999988,gap_floor=3.914898003)
    w,h=engine.unpack_vec(a);m=metric(words,w,h,ed,inp)
    path=output(root/(args.name+".npz"));assert not path.exists()
    norm=decoder(words[76:],ed,8).reshape(8,143,76)
    np.savez_compressed(path,**dict(z,U=norm,W=w,H2_I=h,angle_words=words))
    score=m["lambda_eff"]*Tcount*427
    save_json(root/(args.name+"_physics.json"),dict(label="[measured] official physical equations evaluated directly. Cost is modelled until full official circuit verification.",
         score_at_measured_TQ=score,physical_caps=ok(m),metrics=m,initial=seed,T=Tcount,Q=427,L=L,
         source_npz_sha=sha(SAFE/"package40/submission.npz"),initial_physical_sha=sha(seed_file),kernel_sha=sha(schur_file),candidate_sha=sha(path)))
    print("[measured] final candidate",m,"caps",ok(m),"[modelled] cost",score,"state",sha(path),flush=True)
if __name__=="__main__":main()
