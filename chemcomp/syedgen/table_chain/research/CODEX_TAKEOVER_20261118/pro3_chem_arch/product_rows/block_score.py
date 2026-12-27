# Copyright 2026 Syed Asad Ali. Licensed under Apache-2.0. Credits: Syed Asad Ali, working with a team of AI agents (GPT-6 Astra Pro, Gemini 4 Argon, Fable 5.2, Mythos 5.2 and Opus 5.5), with Claude Science supporting the research.
"""Exact finite changes in the two-body Frobenius norm, one-body eigensystem and normalization on actual candidate rows."""
from joint_prices import *
from physics import metric,M
class SourceScore:
    def __init__(self,words,base,inp):
        self.raw=words.copy();self.edges=base["tree_edges"];self.w=base["W"];self.h=base["H2_I"];self.a=self.h-self.w.sum(axis=1)
        v=words_to_u(words,self.edges);self.v=v[:76];self.p=pack(v[76:])
        self.F=(self.w.transpose(0,2,1)@self.p.reshape(8,143,2926)).reshape(352,-1)
        self.B=np.zeros((1144,352))
        for r in range(8):self.B[143*r:143*(r+1),44*r:44*(r+1)]=self.w[r]
        self.T=np.load(verify(TARGET),mmap_mode="r");self.R=self.F.T@self.F-self.T
        self.e2=float(np.vdot(self.R,self.R))*1e6
        self.hc=inp.ref["h1_thc"]-.5*inp.ref["electrons"]*inp.S+inp.beta_1*np.eye(76)
        self.ij=np.triu_indices(76);self.sc=np.where(self.ij[0]==self.ij[1],1.,np.sqrt(2.))
        self.K=inp.energy_upper-inp.ref["ecore"]+inp.ref["electrons"]*inp.beta_1
        self.l2=M.lambda_h2(self.w,self.a)
        self.z=self.B@self.a.ravel();self.hp=self.hc-self.unpack(self.z@self.p)
        self.exact=self.eval_h(self.hp,self.e2)
    def unpack(self,v):
        a=np.zeros((76,76));i,j=self.ij;a[i,j]=v/self.sc;a[j,i]=a[i,j];return a
    def eval_h(self,h,e2):
        ev,O=np.linalg.eigh(h);_,idx=linear_sum_assignment(-abs(self.v@O))
        gap=self.K-2*np.minimum(ev,0).sum()+.5*np.vdot(self.a,self.a)
        ll=abs(ev).sum()+self.l2
        return dict(e1sq=float(np.linalg.norm((self.v.T*ev[idx])@self.v-h)**2*1e6),e2sq=float(e2),gap=float(gap),lambda_eff=float(np.sqrt(gap*(2*ll-gap))))
    def prep(self,sl):
        ri=sl-76;b=self.B[ri];Y=b@self.F
        return ri,b,Y,Y@self.R,b@b.T
    def try_block(self,rows,new,prepared,commit=False):
        ri,b,Y,yR,gg=prepared
        p=pack(words_to_u(new,self.edges))
        d=p-self.p[ri]
        if not np.any(d):return self.exact
        dd=d@d.T;yd=Y@d.T;YY=Y@Y.T
        # trace of (J ZZ^T)^2 for Z=[Y;d] and J=[[0,I],[I,gg]].
        Js=np.block([[yd.T,dd],[YY+gg@yd.T,yd+gg@dd]])
        delta=4*np.vdot(d,yR)+2*np.vdot(gg,(d@self.R)@d.T)+np.einsum("ij,ji",Js,Js)
        e2=self.e2+1e6*float(delta);hp=self.hp-self.unpack(self.z[ri]@d)
        state=self.eval_h(hp,e2)
        if commit:
            self.F+=b.T@d;self.R=self.F.T@self.F-self.T
            direct=np.vdot(self.R,self.R)*1e6
            assert abs(direct-e2)<2e-6,(direct,e2)
            self.e2=float(direct);self.hp=hp;self.p[ri]=p;self.raw[rows]=new;self.exact=self.eval_h(hp,direct)
        return state
def check(score,base,inp):
    direct=metric(score.raw,score.w,score.h,score.edges,inp)
    assert abs(direct["error_1"]**2*1e6-score.exact["e1sq"])<4e-7
    assert abs(direct["error_2"]**2*1e6-score.exact["e2sq"])<3e-6
    assert abs(direct["E_gap"]-score.exact["gap"])<2e-9
    return direct
