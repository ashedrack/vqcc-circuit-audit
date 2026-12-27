# Copyright 2026 Syed Asad Ali. Licensed under Apache-2.0. Credits: Syed Asad Ali, working with a team of AI agents (GPT-6 Astra Pro, Gemini 4 Argon, Fable 5.2, Mythos 5.2 and Opus 5.5), with Claude Science supporting the research.
"""Restrict data and writes to the owner's declared scope."""
import hashlib
import json
import os
import sys
from pathlib import Path
import numpy as np

CREDIT = "Copyright 2026 Syed Asad Ali. Licensed under Apache-2.0. Credits: Syed Asad Ali, working with a team of AI agents (GPT-6 Astra Pro, Gemini 4 Argon, Fable 5.2, Mythos 5.2 and Opus 5.5), with Claude Science supporting the research."
HERE = Path(__file__).resolve().parent
WORK = HERE.parent
QK = WORK.parents[2]
assert QK.name == "Quantum-Kaggle"
PKG = QK / "research/chem_codes_20261113/codes_b3/package38"
SAFE = QK / "research/codex_chem_pkg40_20261118/safe_arm"
SHAPE = QK / "research/chem_brot7_20261112/agents/shape/fit"
TARGET = WORK / "lab/chem_arch/cache/target.npy"
PINS = {PKG / "submission.npz":"ead5e12ace0d7f7b236128f15cd5bcacf35439ca4fc2a58e2253758e865ee45e",
        SAFE / "a0_floor_weights.npz":"55bb6544cd05650ebb82dd9904a741a980a1df6991340b2114a0dc5453927309",
        SAFE / "a2_offset_pos.npz":"b00a3913275d0a93a2d8e708c4aefce80bde8e7b9d311386e7c33fece679ef01",
        SHAPE / "M8x127x44_8000its_19.93mHa.npz":"b75ef847d5776c3159154d3a6dc3d72951f4810156f15b0b64dfe2137650d859",
        TARGET:"3bd50c219a7dde0c0f3c4bea28403424e1485afd3e9bff29a2769336964dedb6"}

def own(p):
    p=Path(p).resolve()
    if not p.is_relative_to(QK) or any(x in str(p).lower() for x in ("public_check","package39","public_4022","/artifacts/")):
        raise ValueError(f"outside own research inputs: {p}")
    return p

def output(p):
    p=own(p)
    if not p.is_relative_to(WORK):
        raise ValueError(f"outside this task: {p}")
    return p

def sha(p):
    with own(p).open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()

def verify(p):
    p=own(p)
    if p in PINS and sha(p)!=PINS[p]:
        raise ValueError(f"source changed: {p}")
    return p

def arrays(p):
    with np.load(verify(p),allow_pickle=False) as z:
        return {k:z[k] for k in z.files}

def save_json(p,fields):
    with output(p).open("x") as f:
        json.dump(dict(copyright=CREDIT,**fields),f,indent=2,allow_nan=False)
        f.write("\n")

def decoder(words,edges,bits):
    """Use the same arithmetic ordering and normalizations as the verifier."""
    sys.path.insert(0,str(own(QK / "data/competition/verifiers")))
    from dfthcsos.scoreinfra.dfthc_math import reconstruct_u_vectors
    angles=words.astype(float)/(1<<(bits-1))
    u=reconstruct_u_vectors(angles,edges)
    return u/np.linalg.norm(u,axis=1,keepdims=True)

def pack(u):
    i,j=np.triu_indices(u.shape[-1])
    return np.ascontiguousarray(u[...,i]*u[...,j]*np.where(i==j,1.,np.sqrt(2.)))

def safe_job():
    for k in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","VECLIB_MAXIMUM_THREADS","MKL_NUM_THREADS"):
        assert os.environ[k]=="1"
    assert os.uname().machine=="arm64" and os.getpriority(os.PRIO_PROCESS,0)>=10
