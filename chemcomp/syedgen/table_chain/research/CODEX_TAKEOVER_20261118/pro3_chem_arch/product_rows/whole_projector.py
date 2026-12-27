# Copyright 2026 Syed Asad Ali. Licensed under Apache-2.0. Credits: Syed Asad Ali, working with a team of AI agents (GPT-6 Astra Pro, Gemini 4 Argon, Fable 5.2, Mythos 5.2 and Opus 5.5), with Claude Science supporting the research.
"""Optimize a complete orbital row with exact transported residuals and correlated nearest-plane integer search."""
from group_addr_search import *
from pattern_exception import calc_grad
from scipy.optimize import minimize
def realpack(u):return pack(np.asarray(u))
I,J=np.triu_indices(76);SC=np.where(I==J,1.,np.sqrt(2.))
def sym(v):
    s=np.zeros((len(v),76,76));s[:,I,J]=v/SC;s[:,J,I]=s[:,I,J];return s
def jacobian(words,ed):
    orig=decoder(words[None],ed,8)[0];src=np.tile(words,(75,1));i=np.arange(75)
    src[i,i]^=128;a=.5*(orig-decoder(src,ed,8));src[i,i]=(words.astype(int)+64)%256;du=(decoder(src,ed,8)-orig+a)*(np.pi/128)
    jp=(orig[I]*du[:,J]+orig[J]*du[:,I])*SC
    return orig,jp
def beam(center,H,words,rng,width,limit,train):
    dx=np.arange(-limit,limit+1);nodes=np.zeros((1,75));cost=np.zeros(1);diag=np.diag(H)
    order=np.argsort(np.maximum(1e-15,diag)*np.exp(rng.normal(0,.45*train,75)))
    HH=H[np.ix_(order,order)];R=np.linalg.cholesky(HH).T;y=center[order];w=words[order].astype(int)
    legal=(((w[:,None]+dx)%256>>6)^((w[:,None]+dx)%256>>7))%2==(((w>>6)^(w>>7))%2)[:,None]
    for j in reversed(range(75)):
        v=y[j]-((nodes[:,j+1:]-y[j+1:])@R[j,j+1:])/R[j,j]
        d=(dx-v[:,None])**2;d[:,~legal[j]]=np.inf
        ix=np.argsort(d,axis=1)[:,:min(4,len(dx))];ar=np.arange(len(nodes))[:,None];new=cost[:,None]+R[j,j]**2*d[ar,ix]
        els=np.argsort(new.ravel())[:width];parent,nn=np.divmod(els,ix.shape[1]);nodes=nodes[parent].copy();nodes[:,j]=dx[ix[parent,nn]];cost=new[parent,nn]
    out=np.zeros_like(nodes,dtype=int);out[:,order]=nodes.astype(int);return out
def current_branch(v,base,ed):
    # Reconstruct each old intermediate sign using the inverse rotation, then apply it to the new ray.
    z=v.copy();old=decoder(base[None],ed,8)[0];ret=np.zeros(75)
    for t in reversed(range(75)):
        p,q=ed[t];theta=base[t]*np.pi/128;pr=old[p]*np.cos(theta)+old[q]*np.sin(theta)
        sgn=1 if pr>=0 else -1
        ret[t]=(np.arctan2(z[q]*sgn,z[p]*sgn)*128/np.pi) if np.hypot(z[p],z[q])>1e-14 else int(base[t])
        z[p]=sgn*np.hypot(z[p],z[q]);z[q]=0.;old[p]=pr;old[q]=0
    return (ret-base+128)%256-128
class Row:
    def __init__(self,P,inv,D,grad,z2,s,ix):
        self.P=P;self.inv=inv;self.D=D;self.g=grad;self.z2=z2;self.s=s;self.dual=inv[ix]@P
    def components(self,p):
        ci=p@self.dual;safe=np.where(abs(ci)>.55,ci,1.);rem=p-((p@self.P.T)@self.inv)@self.P
        v=rem/safe[...,None];v2=np.sum(v*v,axis=-1);rd=v@self.D
        e=1e6*(4*(v@self.g)+2*self.z2*v2+(self.s*v2)**2+2*self.s*np.sum(v*rd,axis=-1))
        g=4*(self.g+(self.z2+self.s**2*v2[...,None])*v+self.s*rd)
        return np.where(abs(ci)>.55,e,1e8),v,g,safe
    def cont(self,s,origin):
        n=np.linalg.norm(s);u=s/n;p=pack(u);e,z,g,c=self.components(p)
        if abs(c)<.65:return 1e5,np.zeros_like(u)
        dp=(g-((g@self.P.T)@self.inv)@self.P-(g@z)*self.dual)/c
        gu=2*sym(dp[None])[0]@u;return float(e),1e6*(gu-u*(gu@u))/n
    def quadratic(self,words,ed):
        u,Jp=jacobian(words,ed);p=pack(u);v,z,g,c=self.components(p)
        Dp=(Jp-((Jp@self.P.T)@self.inv)@self.P-(Jp@self.dual)[:,None]*z)/c
        sz=Dp@z;H=4e6*((self.z2+self.s**2*(z@z))*(Dp@Dp.T)+self.s*((Dp@self.D)@Dp.T)+2*self.s**2*np.outer(sz,sz))
        return float(v),1e6*(Dp@g),.5*(H+H.T)
def packet_cost(base,y):
    n=(base^y).reshape(15,5);d=n.copy();d[1:]^=n[:-1];return np.flatnonzero(np.any(d,axis=1)).astype(int).tolist()
def main():
    safe_job();ap=argparse.ArgumentParser();ap.add_argument("source",choices=["own43","d1"]);ap.add_argument("--run",type=int,default=1);ap.add_argument("--rows",type=int,default=16);ap.add_argument("--width",type=int,default=48);ap.add_argument("--rounds",type=int,default=2);ap.add_argument("--limit",type=int,default=6);a=ap.parse_args();assert (DIR/"fullrow_prices.json").is_file()
    tag,words,ed,w,cert=load_source(a.source);u=decoder(words[76:],ed,8).reshape(8,143,76);p=pack(u);T=np.load(verify(TARGET),mmap_mode="r");w=refit_factors(p,w,T,35);inv,D,g,z2,s=calc_grad(p,w,T);entry=1e6*np.vdot(D,D)
    pilot=json.loads(own(HERE/"rankpatchs1_bound.json").read_text());assert pilot["frozen_sha"]==sha(HERE/"rankpatchs1.npz") and pilot["full"]["ranks"]["352"]["lower"]<=.015 and cert["full"]["ranks"][str(8*w.shape[-1])]["lower"]<=.015
    mat=sym(g.reshape(-1,2926));uu=u.reshape(-1,76);gu=(mat@uu[...,None])[...,0];gu-=np.sum(gu*uu,axis=1)[:,None]*uu;est=(gu*gu).sum(axis=1)/np.maximum(z2.ravel(),1e-16)
    order=np.argsort(-est)[:a.rows];rng=np.random.default_rng(86071+a.run);found=[];summary=[]
    for ix in order:
        r,i=divmod(int(ix),143);row=Row(p[r],inv[r],D,g[r,i],z2[r,i],s[r,i],i);old=words[76+ix];v=u[r,i];st=.00002
        pg,gr=row.cont(v,v);test=rng.normal(size=76);test/=np.linalg.norm(test)
        v1,_=row.cont(v+st*test,v);v0,_=row.cont(v-st*test,v);assert abs((v1-v0)/(2*st)-gr@test)<.05*max(1,abs(gr@test))
        ans=minimize(lambda x:row.cont(x,v),v,method="L-BFGS-B",jac=True,options=dict(maxiter=100,ftol=1e-12,gtol=1e-7));vv=ans.x/np.linalg.norm(ans.x);cref=current_branch(vv,old,ed)
        curr=old.copy();bestv=0.;ntr=0
        for it in range(a.rounds):
            v0,grad,h=row.quadratic(curr,ed);ev,V=np.linalg.eigh(h);reg=max(2e-7,np.max(ev)*1e-9);e=np.maximum(reg,ev);H=(V*e)@V.T;c=-V@((V.T@grad)/e)
            c=np.clip(c,-24.,24.);clips=np.clip((cref-(curr.astype(int)-old.astype(int))+128)%256-128,-24.,24.)
            cand=np.vstack([beam(ctr,H,curr,rng,a.width,a.limit,j) for j,ctr in enumerate((c,clips,c,clips))]);cand=np.unique(cand,axis=0)
            trial=((curr.astype(int)+cand)%256).astype(np.uint8);pp=pack(decoder(trial,ed,8));zval=row.components(pp)[0];j=int(np.argmin(zval));ntr+=len(trial)
            if zval[j]>=bestv-1e-8:break
            bestv=float(zval[j]);curr=trial[j].copy()
        ks=packet_cost(old,curr);summary.append(dict(row=int(ix)+76,continuous=float(ans.fun),integer=bestv,changed_packets=ks,candidates=ntr))
        if bestv< -1e-7:found.append((bestv,int(ix),curr.copy(),ks))
        print("[measured] complete orbital",a.source,int(ix)+76,"continuous transported delta",ans.fun,"integer attained delta",bestv,"changed differential count",len(ks),"finite candidates",ntr,flush=True)
    found.sort(key=lambda a:a[0])
    for j,(best,ix,nw,ks) in enumerate(found[:3]):
        out=words.copy();out[76+ix]=nw;pp=pack(decoder(out[76:],ed,8)).reshape(p.shape);changed=np.zeros(1144,bool);changed[ix]=True
        from relative_learn import solve_transport
        wt=solve_transport(p,inv,w,pp,changed.reshape(8,143));actual=measure(pp,wt,T);assert abs(actual-entry-best)<1e-5
        nm=f"entire{a.source}r{a.run}j{j}";dst=output(HERE/(nm+".npz"));assert not dst.exists();np.savez_compressed(dst,words=out,w=wt,bits=8,edges=ed)
        save_json(HERE/(nm+"_freeze.json"),dict(label="[measured] single freely recoded orbital in a sparsely extended numerical table, frozen before independent full certificate",designs={nm:dict(sha256=sha(dst))},sample=list(range(17,2926,61)),source=tag,source_sha=sha(HERE/(tag+".npz")),address=ix+76,changed_differentials=ks,exact_transport_mHa2=actual))
    save_json(DIR/f"entire{a.source}r{a.run}_front.json",dict(label="[measured] best attained continuous and exact integer residuals in the tested rank-preserving transport family. The continuous optimization is a feasible relaxation, not a lower bound.",entry=entry,rows=summary,source_sha=sha(HERE/(tag+".npz"))))
if __name__=="__main__":main()
