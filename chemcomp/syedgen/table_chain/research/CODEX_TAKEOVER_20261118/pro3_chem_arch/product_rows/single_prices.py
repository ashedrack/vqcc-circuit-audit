# Copyright 2026 Syed Asad Ali. Licensed under Apache-2.0. Credits: Syed Asad Ali, working with a team of AI agents (GPT-6 Astra Pro, Gemini 4 Argon, Fable 5.2, Mythos 5.2 and Opus 5.5), with Claude Science supporting the research.
"""Exact transported squared residual change for every angle-mask choice in the final batch."""
from design import *
from relative_learn import words_to_u
sys.path.insert(0,str(own(WORK/"high_rows")))
from one_screen import P40,physical,load_inputs,linear_sum_assignment
def dyad(a,b):
    i,j=np.triu_indices(76);sc=np.where(i==j,1.,np.sqrt(2.))
    return (a[...,i]*b[...,j]+a[...,j]*b[...,i])*sc
def unit(raw,edges,col):
    src=words_to_u(raw,edges)
    w=raw.copy();w[:,col]^=128
    ua=words_to_u(w,edges)
    w[:,col]=((raw[:,col].astype(int)+64)%256).astype(np.uint8)
    ub=words_to_u(w,edges)
    a=(src-ua)*.5;b=ub-src+a
    return np.ascontiguousarray(np.stack((dyad(src,a),dyad(src,b),pack(a),pack(b),dyad(a,b)),axis=1))
def trig(x):
    c=np.cos(x)-1.;s=np.sin(x)
    return np.stack((c,s,c*c,s*s,c*s),axis=-1)
def coeff(raw,mode,col):
    m=np.arange(1<<mode)
    if mode==7:m|=(m&64)<<1
    before=raw[:,col].astype(int)[:,None]
    return trig((((before^m)-before+128)%256-128)*np.pi/128)
def generate(tbits):
    # Use an earlier proper sample and full fixed-grid certificate from this pre-priced design family.
    pre=json.loads(own(HERE/"prod14t5d2i0r5_bound.json").read_text())
    assert pre["frozen_sha"]==sha(HERE/"prod14t5d2i0r5.npz") and pre["full"]["ranks"]["352"]["lower"]<=.015
    z=arrays(PKG/"submission.npz");raw=z["angle_words"].astype(np.uint8);ed=z["tree_edges"]
    w=arrays(SAFE/"a0_floor_weights.npz")["floor_w"]
    t=np.load(verify(TARGET),mmap_mode="r")
    u=words_to_u(raw[76:],ed).reshape(8,143,76);p=pack(u)
    inv=np.linalg.inv(p@p.transpose(0,2,1));f=w.transpose(0,2,1)@p
    ff=f.reshape(-1,2926);D=ff.T@ff-t
    zg=w@f; z2=np.sum(zg*zg,axis=2);normw=np.sum(w*w,axis=2)
    grad=w@(f@D);grad-=((grad@p.transpose(0,2,1))@inv)@p
    z40=arrays(P40);inp=load_inputs(P40);hp=physical(z40,inp);ev,V=np.linalg.eigh(hp)
    v=decoder(raw[:76],ed,8);_,ii=linear_sum_assignment(-np.abs(v@V));eig=ev[ii]
    r1=(v.T*eig)@v-hp
    i,j=np.triu_indices(76);pr1=r1[i,j]*np.where(i==j,1.,np.sqrt(2.))
    costs=np.zeros((1232,5,1<<tbits))
    for c in range(5):
        col=70+c;C=coeff(raw,tbits,col)
        z=unit(raw[:76],ed,col);g1=z@pr1;nn=z@z.transpose(0,2,1)
        rowc=C[:76]
        costs[:76,c]=1e6*(2*eig[:,None]*np.einsum("ijk,ik->ij",rowc,g1)+eig[:,None]**2*np.einsum("ijk,ikl,ijl->ij",rowc,nn,rowc))
        for r in range(8):
            sl=slice(76+143*r,76+143*(r+1));z=unit(raw[sl],ed,col)
            flat=z.reshape(-1,2926)
            projection=(flat@p[r].T)@inv[r]
            ci=projection.reshape(143,5,143)[np.arange(143),:,np.arange(143)]
            rem=(flat-projection@p[r]).reshape(143,5,2926)
            nrm=rem@rem.transpose(0,2,1)
            quad=((rem.reshape(-1,2926)@D).reshape(143,5,-1))@rem.transpose(0,2,1)
            dgr=np.einsum("ikd,id->ik",rem,grad[r])
            cf=C[sl]
            scale=1+np.einsum("ink,ik->in",cf,ci)
            valid=(abs(scale)>.65)
            scale=np.where(valid,scale,1.)
            n2=np.maximum(0,np.einsum("ijk,ikl,ijl->ij",cf,nrm,cf))
            qq=np.einsum("ijk,ikl,ijl->ij",cf,quad,cf)
            sr=normw[r,:,None]/scale**2
            val=1e6*(4*np.einsum("ink,ik->in",cf,dgr)/scale +
                2*z2[r,:,None]*n2/scale**2 +(sr*n2)**2+2*sr*qq)
            costs[sl,c]=np.where(valid,val,1e14)
    assert np.all(costs[:,:,0]==0)
    dest=output(DIR/f"true_prices_t{tbits}.npz")
    np.savez_compressed(dest,prices=costs.reshape(77,16,5,-1),source_sha=PINS[PKG/"submission.npz"],target_sha=PINS[TARGET])
    print("[measured] single-angle exact price range mHa2, minimum per nonzero body alternative quartiles",
          np.min(costs[76:1220]),np.percentile(np.min(costs[76:1220,:,1:],axis=2),[0,25,50,75,100]),flush=True)
if __name__=="__main__":
    safe_job()
    generate(int(sys.argv[1]))
