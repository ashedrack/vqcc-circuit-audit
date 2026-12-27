# Copyright 2026 Syed Asad Ali. Licensed under Apache-2.0. Credits: Syed Asad Ali, working with a team of AI agents (GPT-6 Astra Pro, Gemini 4 Argon, Fable 5.2, Mythos 5.2 and Opus 5.5), with Claude Science supporting the research.
"""Rebuild from the submission and its certified loader plans. Requires NumPy and kickmix."""
from pathlib import Path
import argparse
import hashlib
import json
import os
import sys

LICENSE = "Copyright 2026 Syed Asad Ali. Licensed under Apache-2.0. Credits: Syed Asad Ali, working with a team of AI agents (GPT-6 Astra Pro, Gemini 4 Argon, Fable 5.2, Mythos 5.2 and Opus 5.5), with Claude Science supporting the research."
ROOT = Path(__file__).resolve().parent
def own(p):
    raw = os.fsdecode(p)
    full = Path(raw).resolve()
    if any(s in q.lower() for q in (raw,str(full)) for s in ("public_check","package39","public_4022")):
        raise PermissionError(f"Forbidden build input {raw}")
    return full

def audit(event,args):
    if event == "open" and not isinstance(args[0], int):
        own(args[0])
sys.addaudithook(audit)
sys.path.insert(0,str(own(ROOT/"compiler")))
import numpy as np
import kickmix as km
from emit_k0c import emit as emit_zero
from emit_plan import emit as emit_regular

def write_json(path, **obj):
    own(path).write_text(json.dumps(dict(copyright=LICENSE,**obj),indent=2)+"\n")

def run():
    p = argparse.ArgumentParser()
    p.add_argument("--submission",type=Path,default=ROOT/"submission.npz")
    p.add_argument("--output",type=Path,default=ROOT/"rebuilt_circuits")
    p.add_argument("--source-output",type=Path,default=ROOT/"rebuilt_sources")
    a=p.parse_args()
    with np.load(own(a.submission),allow_pickle=False) as z:
        w=z["angle_words"]
    assert w.shape==(1220,75) and np.issubdtype(w.dtype,np.integer) and np.all((w>=0)&(w<=255))
    padded=np.zeros((1232,75),np.uint8)
    padded[:1220]=w
    man=json.loads(own(ROOT/"manifest.json").read_text())
    assert hashlib.sha256(w.astype(np.uint8).tobytes()).hexdigest()==man["real_word_prefix_sha256"]
    for d in (a.output, a.source_output):
        own(d).mkdir(parents=True,exist_ok=True)
    for k in range(15):
        s=json.loads(own(ROOT/"plans"/f"angle_k_{k}.json").read_text())
        assert s["k"]==k and "padding_completion" in s and "explicit_high_coefficients" in s
        source=own(a.source_output/f"angle_k_{k}.kmx")
        r=(emit_zero if k==0 else emit_regular)(s,padded,source)
        # Register comments are accepted by kickmix. The original symbolic prover also
        # reads this declaration, and both resulting binaries must match exactly.
        text=source.read_text()
        declaration='REGISTER r0 "selection"'
        assert text.count(declaration)==1
        source.write_text(text.replace(declaration,declaration+" # "+LICENSE,1))
        report=source.with_suffix(".plan.json")
        if report.exists():
            obj=json.loads(report.read_text())
            write_json(report,**obj)
        dest=own(a.output/f"angle_k_{k}.kmb")
        circ=km.Circuit.from_file(source)
        circ.to_file(dest,format="kmb")
        stats=circ.operation_statistics()
        actual_count=int(stats.num_toffoli_like)
        digest=hashlib.sha256(dest.read_bytes()).hexdigest()
        expected=man["loaders"][k]
        assert int(r["toffoli_count"])==actual_count==expected["toffoli_per_call"],(k,r,actual_count,expected)
        assert int(circ.num_qubits)<=128,(k,circ.num_qubits)
        if "sha256" in expected:
            assert expected["sha256"]==digest,(k,"binary hash differs")
        print(json.dumps({"k":k,"sha256":digest,"toffoli_per_call":actual_count,"qubits":int(circ.num_qubits)}),flush=True)
if __name__=="__main__":
    run()
