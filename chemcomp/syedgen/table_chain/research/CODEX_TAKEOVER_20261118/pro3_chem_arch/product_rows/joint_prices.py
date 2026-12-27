# Copyright 2026 Syed Asad Ali. Licensed under Apache-2.0. Credits: Syed Asad Ali, working with a team of AI agents (GPT-6 Astra Pro, Gemini 4 Argon, Fable 5.2, Mythos 5.2 and Opus 5.5), with Claude Science supporting the research.
"""Compute single-row angular costs with the actual banked physical weights, including the one-body response."""
from single_prices import *
from scipy.optimize import linear_sum_assignment
def generate(k,tbits):
    safe_job();z=arrays(P40);raw=z["angle_words"].astype(np.uint8);edges=z["tree_edges"]
    assert k==14 and tbits==7 and (DIR/"prices.json").is_file()
    w=z["W"];a=z["H2_I"]-w.sum(axis=1);v=words_to_u(raw,edges)
    p=pack(v[76:]).reshape(8,143,-1)
    f=w.transpose(0,2,1)@p;ff=f.reshape(-1,2926);target=np.load(verify(TARGET),mmap_mode="r")
    R=ff.T@ff-target;Z=w@f;quadw=(w*w).sum(axis=2);az=np.sum(w*a[:,None,:],axis=2)
    hp=physical(z,load_inputs(P40));ev,V=np.linalg.eigh(hp);one=v[:76]
    _,ix=linear_sum_assignment(-np.abs(one@V));res=(one.T*ev[ix])@one-hp
    i,j=np.triu_indices(76);res=res[i,j]*np.where(i==j,1.,np.sqrt(2.))
    pv=pack(V[:,ix].T);pq=pack(one)
    c1=np.zeros((1232,5,128));c2=np.zeros_like(c1)
    for lane in range(5):
        c=k*5+lane
        cc=coeff(raw,tbits,c)
        for r in range(8):
            sl=slice(76+r*143,76+(r+1)*143)
            ops=unit(raw[sl],edges,c);C=cc[sl];flat=ops.reshape(-1,2926)
            dl=(flat-(flat@pv.T)@pq).reshape(143,5,-1);h=az[r,:,None]
            gram=dl@dl.transpose(0,2,1)
            c1[sl,lane]=1e6*(2*h*np.einsum("ink,ik->in",C,dl@res)+h**2*np.einsum("ink,ikl,inl->in",C,gram,C))
            norm=np.einsum("ink,ikl,inl->in",C,ops@ops.transpose(0,2,1),C)
            Rw=(flat@R).reshape(143,5,-1)
            qform=np.einsum("ink,ikl,inl->in",C,Rw@ops.transpose(0,2,1),C)
            dzw=np.einsum("ink,ikd,id->in",C,ops,Z[r])
            zd=np.einsum("ink,ikd,id->in",C,Rw,Z[r])
            q=quadw[r,:,None]
            c2[sl,lane]=1e6*(4*zd+2*q*qform+2*(Z[r]*Z[r]).sum(axis=1)[:,None]*norm+2*dzw**2+4*q*dzw*norm+(q*norm)**2)
    assert np.max(abs(c1[:,:,0]))==0 and np.max(abs(c2[:,:,0]))==0
    # Independently test three finite perturbations with the actual dense reference residual.
    for row,lane,mask in [(87,2,1),(473,1,5),(1206,3,3)]:
        a0=raw[[row]].copy();a0[:,70+lane]^=mask|((mask&64)<<1)
        dr=pack(words_to_u(a0,edges))[0]-p.reshape(-1,2926)[row-76]
        r,b=divmod(row-76,143);delta=np.outer(Z[r,b],dr)+np.outer(dr,Z[r,b])+quadw[r,b]*np.outer(dr,dr)
        actual=(2*np.vdot(R,delta)+np.vdot(delta,delta))*1e6
        assert abs(c2[row,lane,mask]-actual)<1e-7*max(1.,abs(actual))
        hh=hp-az[r,b]*(np.outer(words_to_u(a0,edges)[0],words_to_u(a0,edges)[0])-np.outer(v[row],v[row]))
        e,Vt=np.linalg.eigh(hh);_,mapping=linear_sum_assignment(-abs(one@Vt))
        err1=np.sum(((one.T*e[mapping])@one-hh)**2)*1e6
        print("[measured] single physical probe row",row,"angular mask",mask,"exact two-body change",actual,"true E1sq change",err1-1e6*(res@res),"linear eigenvalue E1sq estimate",c1[row,lane,mask],flush=True)
    dest=output(DIR/f"physical_prices_k{k}t{tbits}.npz");assert not dest.exists()
    np.savez_compressed(dest,c1=c1.reshape(77,16,5,-1),c2=c2.reshape(77,16,5,-1),source_sha=sha(P40))
    print("[measured] cached two-body price and one-body local response",sha(dest),flush=True)
if __name__=="__main__":generate(14,7)
