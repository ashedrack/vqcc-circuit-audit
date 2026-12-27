# Copyright 2026 Syed Asad Ali. Licensed under Apache-2.0. Credits: Syed Asad Ali, working with a team of AI agents (GPT-6 Astra Pro, Gemini 4 Argon, Fable 5.2, Mythos 5.2 and Opus 5.5), with Claude Science supporting the research.
"""Stage an admitted physical state and exact loader certificates for all seven independent checks."""
from sector_search import *
from incumbent import current as bank_cost
from gauge_plan_fit import cross_tensor
import shutil

def copy_inputs(src,dst):
    src=own(src);dst=output(dst)
    dst.mkdir(parents=True,exist_ok=False)
    for f in sorted(src.iterdir()):
        if f.is_file() and f.suffix in (".py",".json"):
            shutil.copy2(own(f),output(dst/f.name))
def put(p,data):
    q=dict(data);q.pop("copyright",None);save_json(p,q)
def stage(tag,point,label):
    if any('/' in x or '..' in x for x in (tag,point,label)):raise ValueError("invalid stage identifier")
    src=own(DIR/"compiled"/tag);dst=output(DIR/"release"/label);pkg=own(SAFE/"package40")
    phys=json.loads(own(src/(point+"_physics.json")).read_text())
    assert phys["physical_caps"] and phys["score_at_measured_TQ"]<bank_cost() and phys["candidate_sha"]==sha(src/(point+".npz"))
    nn=arrays(src/(point+".npz"));old=arrays(PKG/"submission.npz");new=nn["angle_words"].astype(np.uint8)
    assert np.array_equal(nn["tree_edges"],old["tree_edges"]) and new.shape==(1220,75)
    man=json.loads(own(pkg/"manifest.json").read_text());digest=hashlib.sha256(new.tobytes()).hexdigest()
    changed=json.loads(own(src/"compiled.json").read_text())
    changes=changed.get("components",[dict(tag=tag,k=changed["k"])]) if "components" not in changed else changed["components"]
    ids=[q["k"] for q in changes];assert sorted(set(ids))==sorted(ids)
    dst.mkdir(parents=True,exist_ok=False);(dst/"plans").mkdir()
    copy_inputs(pkg/"compiler",dst/"compiler");copy_inputs(pkg/"verification",dst/"verification")
    for name in ["LICENSE","NOTICE","rebuild.py"]:shutil.copy2(own(pkg/name),output(dst/name))
    shutil.copy2(own(src/(point+".npz")),output(dst/"submission.npz"))
    manifest_sources={}
    for k in range(15):
        z=own(PKG/"plans"/f"angle_k_{k}.json")
        delta=lambda w,j:w[:,5*j:5*j+5]^(w[:,5*j-5:5*j] if j else np.uint8(0))
        if k not in ids:
            assert np.array_equal(delta(old["angle_words"].astype(np.uint8),k),delta(new,k))
            state=json.loads(z.read_text());man["loaders"][k]["source_plan_sha256"]=sha(z)
        else:
            block=next(x for x in changes if x["k"]==k);dr=own(DIR/"compiled"/block["tag"])
            if (dr/"canonical/compiled.json").is_file():dr=own(dr/"canonical")
            rec=json.loads(own(dr/"compiled.json").read_text());z=own(dr/f"angle_k_{k}.json")
            assert rec["plan_sha"]==sha(z) and rec["binary_sha"]==sha(dr/f"angle_k_{k}.kmb")
            state=json.loads(z.read_text())
            if len(ids)>1 and "padding" in changed:state["padding_completion"]["words"]=changed["padding"]
            words=np.vstack((new,np.array(state["padding_completion"]["words"],dtype=np.uint8)))
            cols=[outer(p[key],p["out"]) for p in state["explicit_products"] for key in ["l1","l2"] if p[key]]
            co=coordinate_basis(cols);tensor=cross_tensor(words,k);high=[0]*len(cols)
            for h in range(1,77):
                coeff=coordinates(tensor[h],co);assert xorcols(cols,coeff)==tensor[h]
                for j in bits(coeff):high[j]|=1<<h
            state["explicit_high_coefficients"]=high
            man["loaders"][k]=dict(k=k,sha256=rec["binary_sha"],toffoli_per_call=rec["toffolis"],qubits=rec["width"],source_plan_sha256=sha(z))
        state["padding_completion"]["real_word_prefix_sha256"]=digest
        put(dst/"plans"/f"angle_k_{k}.json",state);manifest_sources[str(k)]=str(z.relative_to(QK))
    total=sum(x["toffoli_per_call"] for x in man["loaders"])
    assert 6662+2*total==phys["T"] and phys["Q"]==427
    man.update(npz_sha256=sha(dst/"submission.npz"),real_word_prefix_sha256=digest,source_npz_sha256=sha(pkg/"submission.npz"),baseline_npz_sha256=sha(PKG/"submission.npz"),
               changed_loaders=ids,changed_batches=[k for k in range(15) if not np.array_equal(new[:,5*k:5*k+5],old["angle_words"][:,5*k:5*k+5])],
               tree_edges_changed=False,shape=[8,143,44],brot=8,T=phys["T"],Q=phys["Q"],L=total)
    put(dst/"manifest.json",man)
    save_json(dst/"construction.json",dict(label="[measured] frozen source identities and verified local physical measurements",tag=tag,point=point,physical=phys,plan_sources=manifest_sources,
                compiler_source=str(pkg.relative_to(QK)),law_components=changes))
    return dst
if __name__=="__main__":safe_job();print("[measured] staged",stage(*sys.argv[1:]),flush=True)
