# Copyright 2026 Syed Asad Ali. Licensed under Apache-2.0. Credits: Syed Asad Ali, working with a team of AI agents (GPT-6 Astra Pro, Gemini 4 Argon, Fable 5.2, Mythos 5.2 and Opus 5.5), with Claude Science supporting the research.
"""Local joint weight directions from nearby independently feasible coded designs."""
from pathlib import Path
import numpy as np
import json
def transferred(root,own,arrays,w,a):
    sources=[
        ("mult14s9j0f0bea460","next143"),("mult14s9j0f0bea460","multfiber"),
        ("one14n1i0h11t7fa3056","continued46_48"),
        ("sec14h73d2f0bea4i0t5r12","fiber_face"),("sec14h66d2f4c02di1t5r7","face_natural")]
    dwv=[];dav=[];labels=[]
    for i,(table,point) in enumerate(sources):
        rec=json.loads(own(root/table/(point+"_physics.json")).read_text())
        if not rec["physical_caps"]:continue
        z=arrays(root/table/(point+".npz"));v=z["W"]-w
        da=z["H2_I"]-z["W"].sum(axis=1)-a
        # These physical endpoints share the original signed copy axes.
        # Preserve the small literal moves and all intentional orthant zeros.
        assert np.linalg.norm(v)<.20*np.linalg.norm(w)
        for g in range(8):
            x=np.zeros_like(w);y=np.zeros_like(a);x[g]=v[g];y[g]=da[g]
            dwv.append(x.ravel());dav.append(y.ravel());labels.append((table,point,g))
            if i==0:
                dwv.append(np.zeros(w.size));dav.append(y.ravel());labels.append((table,point,g,"offset"))
        if i<3:
            wa=np.sum(v*a[:,None,:],axis=2)
            along=wa[:,:,None]*a[:,None,:]/(a*a).sum(axis=1)[:,None,None]
            dwv.append((v-along).ravel());dav.append(np.zeros(a.size));labels.append((table,point,"onebody-null"))
    print("[measured] feasible neighbour directions and Euclidean displacements",len(dwv),[(k,float(np.linalg.norm(dwv[k])),float(np.linalg.norm(dav[k]))) for k in range(0,len(dwv),8)],flush=True)
    return np.stack(dwv),np.stack(dav)
