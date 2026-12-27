# Copyright 2026 Syed Asad Ali. Licensed under Apache-2.0. Credits: Syed Asad Ali, working with a team of AI agents (GPT-6 Astra Pro, Gemini 4 Argon, Fable 5.2, Mythos 5.2 and Opus 5.5), with Claude Science supporting the research.
"""Read-only final public comparison on frozen, already-verified candidates. Only aggregates leave this script."""
from pathlib import Path
import argparse
import hashlib
import json
import os
import sys
import numpy as np

ARM=Path(__file__).resolve().parent
QK=Path("/Users/asad.ali/Quantum-Kaggle")
PUBLIC=QK/"research/public_check_20261115"
BASE=QK/"research/chem_codes_20261113/codes_b3/package38/submission.npz"
LICENSE="Copyright 2026 Syed Asad Ali. Licensed under Apache-2.0. Credits: Syed Asad Ali, working with a team of AI agents (GPT-6 Astra Pro, Gemini 4 Argon, Fable 5.2, Mythos 5.2 and Opus 5.5), with Claude Science supporting the research."
authorized=set()
def guard(event,args):
    if event!="open" or isinstance(args[0],int):
        return
    raw=os.fsdecode(args[0]); path=Path(os.path.realpath(raw))
    forbidden=any(t in str(path).lower() or t in raw.lower() for t in ("package39","public_4022"))
    public="public_check" in raw.lower() or "public_check" in str(path).lower()
    allowed_audit_read=path in authorized and path.is_relative_to(PUBLIC) and not args[2]&(os.O_RDWR|os.O_WRONLY|os.O_CREAT|os.O_TRUNC)
    if (forbidden or public) and not allowed_audit_read:
        raise PermissionError(f"Path is outside the final-overlap allowlist: {path}")
    if args[2]&(os.O_RDWR|os.O_WRONLY|os.O_CREAT) and not path.is_relative_to(ARM):
        raise PermissionError("Output outside safe_arm")
sys.addaudithook(guard)

def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()

def read_table(path):
    with np.load(path,allow_pickle=False) as z:
        words=z["angle_words"];edges=z["tree_edges"]
    assert words.ndim==2 and np.issubdtype(words.dtype,np.integer)
    assert edges.ndim==2 and edges.shape[1]==2 and np.issubdtype(edges.dtype,np.integer)
    return words,edges

def compare(candidate,other):
    cw,ce=candidate;pw,pe=other
    rows,cols=min(cw.shape[0],pw.shape[0]),min(cw.shape[1],pw.shape[1])
    assert rows>0 and cols>0
    matches=cw[:rows,:cols]==pw[:rows,:cols]
    dn=min(len(ce),len(pe))
    directed=lambda edges:set(map(tuple,edges.tolist()))
    undirected=lambda edges:{tuple(sorted(x)) for x in edges.tolist()}
    d=directed(ce)&directed(pe);u=undirected(ce)&undirected(pe)
    return {"compared_shape":[rows,cols],"public_shape":list(pw.shape),"matching_words":int(matches.sum()),
            "compared_words":matches.size,"word_percent":float(100*matches.mean()),
            "same_index_edges":int(np.sum(np.all(ce[:dn]==pe[:dn],axis=1))),
            "common_directed_edges":len(d),"common_undirected_edges":len(u),"compared_edges":dn,
            "same_index_edge_percent":float(100*np.sum(np.all(ce[:dn]==pe[:dn],axis=1))/dn),
            "directed_edge_percent":100*len(d)/dn,"undirected_edge_percent":100*len(u)/dn}

def main():
    p=argparse.ArgumentParser()
    p.add_argument("candidates",nargs="+")
    paths=[(ARM/a).resolve() for a in p.parse_args().candidates]
    tables={}
    for path in paths:
        assert path.is_relative_to(ARM) and path.is_dir()
        summary=json.loads((path/"verification_summary.json").read_text())
        man=json.loads((path/"manifest.json").read_text())
        assert summary["conditions"][:6]==list(range(1,7)) and summary["status"]=="PASS"
        assert digest(path/"submission.npz")==man["npz_sha256"]
        tables[path]=read_table(path/"submission.npz")
    assert digest(BASE)=="ead5e12ace0d7f7b236128f15cd5bcacf35439ca4fc2a58e2253758e865ee45e"
    base=read_table(BASE)
    public_files=sorted(PUBLIC.rglob("submission.npz"))
    assert public_files, "No public comparisons found"
    for f in public_files:
        assert f.resolve().is_relative_to(PUBLIC) and not f.is_symlink()
        authorized.add(f.resolve())
    checks={path:[] for path in paths}
    for f in public_files:
        fingerprint=digest(f)
        public=read_table(f)
        assert digest(f)==fingerprint
        control=compare(base,public)
        for path,tab in tables.items():
            item=compare(tab,public)
            # Package38 is the brief's own, accepted overlap control. No increase in
            # aligned word count or in any of the three tree-edge counts is accepted.
            keys=("matching_words","same_index_edges","common_directed_edges","common_undirected_edges")
            ok=all(item[k]<=control[k] for k in keys)
            row=dict(public_file=str(f.relative_to(PUBLIC)),public_sha256=fingerprint,control=control,candidate=item,
                     no_increase_over_package38=ok)
            checks[path].append(row)
            print("[measured]",path.name,json.dumps(row),flush=True)
        del public
    for path,rows in checks.items():
        passed=all(row["no_increase_over_package38"] for row in rows)
        obj=dict(copyright=LICENSE,status_relative_to_package38="PASS" if passed else "FAIL",
                 candidate_npz_sha256=digest(path/"submission.npz"),public_directory=str(PUBLIC),
                 files_compared=len(rows),comparisons=rows)
        (path/"overlap.json").write_text(json.dumps(obj,indent=2)+"\n")
    assert all(len(x)==len(public_files) for x in checks.values())
if __name__=="__main__":
    main()
