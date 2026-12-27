# Copyright 2026 Syed Asad Ali. Licensed under Apache-2.0. Credits: Syed Asad Ali, working with a team of AI agents (GPT-6 Astra Pro, Gemini 4 Argon, Fable 5.2, Mythos 5.2 and Opus 5.5), with Claude Science supporting the research.
"""Pure-array orthonormal span cache and audited integer-row admission.

This module knows no chemistry input paths, word search or physical protocol.
The caller owns the immutable target, legal decoding and rebuild schedule.
"""
import hashlib
import math
import numpy as np
from scipy.linalg import qr, solve_triangular

CREDIT='Copyright 2026 Syed Asad Ali. Licensed under Apache-2.0. Credits: Syed Asad Ali, working with a team of AI agents (GPT-6 Astra Pro, Gemini 4 Argon, Fable 5.2, Mythos 5.2 and Opus 5.5), with Claude Science supporting the research.'
POLICY=dict(orthogonality=1e-8,inverse=1e-7,relative=5e-10,
    determinant=5e-9,residual_gram_floor=1e-12,small_condition=1e12,
    strict_multiplier=128.,residualization_passes=2,block_size=128)
ARRAY_KEYS=('A','Q','H','Hi','V','S','z','gram','u')

class NumericalUnresolved(ArithmeticError):
    """A failed numerical identity, never an architecture exclusion."""

def _real(value,name,ndim):
    raw=np.asarray(value)
    if np.iscomplexobj(raw) or not np.issubdtype(raw.dtype,np.number):
        raise ValueError(name+' must be real numeric data')
    a=np.asarray(raw,dtype=np.float64)
    if a.ndim!=ndim or not a.size or not np.all(np.isfinite(a)):
        raise ValueError(name+' has invalid shape or nonfinite entries')
    return a

def _norm2(a):return float(np.vdot(a,a))

def _finite_cache(cache):
    for name in ARRAY_KEYS:
        if not np.all(np.isfinite(cache[name])):
            raise NumericalUnresolved('nonfinite owned cache array: '+name)
    for name in ('eta','target_norm2'):
        if not math.isfinite(cache[name]):raise NumericalUnresolved('nonfinite cache scalar: '+name)
    if 'objective' in cache and not math.isfinite(cache['objective']):
        raise NumericalUnresolved('nonfinite cached objective')

def _limit(*values):
    return POLICY['relative']*max(1.,*(float(np.linalg.norm(v)) for v in values))

def _index(cache,i):
    if isinstance(i,(bool,np.bool_)) or not isinstance(i,(int,np.integer)) or not 0<=i<len(cache['A']):
        raise ValueError('valid integer row index required')
    return int(i)

def cache_hashes(cache):
    answer={}
    for name in ARRAY_KEYS:
        a=np.ascontiguousarray(cache[name])
        h=hashlib.sha256()
        h.update(str((a.shape,a.dtype.str)).encode());h.update(memoryview(a).cast('B'))
        answer[name]=h.hexdigest()
    answer['scalars']=hashlib.sha256(repr((cache['eta'],cache['objective'],
        cache['replacements'],cache['target_norm2'])).encode()).hexdigest()
    return answer

def direct_measure(cache,block_size=None):
    """Direct original-target tensor and moment residuals in fixed blocks."""
    _finite_cache(cache)
    block_size=POLICY['block_size'] if block_size is None else block_size
    if not isinstance(block_size,int) or block_size<1:raise ValueError('positive block size required')
    T,Q,S,u,z=(cache[k] for k in ('T','Q','S','u','z'))
    SQ=S@Q;terms=[]
    for start in range(0,len(T),block_size):
        stop=min(len(T),start+block_size)
        residual=T[start:stop]-Q[:,start:stop].T@SQ
        terms.append(_norm2(residual))
    tensor=math.fsum(terms)
    moment=_norm2(u-z@Q)
    if not math.isfinite(tensor) or not math.isfinite(moment):
        raise NumericalUnresolved('nonfinite direct residual')
    total=tensor+cache['eta']*moment
    if not math.isfinite(total):raise NumericalUnresolved('nonfinite joint direct objective')
    return dict(tensor_residual_squared=tensor,moment_residual_squared=moment,
        objective=total,
        tensor_error=math.sqrt(tensor),moment_error=math.sqrt(moment),block_size=block_size)

def _identities(cache,*,target_products=True):
    _finite_cache(cache)
    A,Q,H,Hi=(cache[k] for k in ('A','Q','H','Hi'))
    eye=np.eye(len(A));gram=Q@Q.T
    orth=float(np.linalg.norm(gram-eye));inv=float(np.linalg.norm(H@Hi-eye))
    HQ=H@Q;AQ=A@Q.T
    reconstruction=float(np.linalg.norm(A-HQ))
    coordinate=float(np.linalg.norm(H-AQ))
    if orth>POLICY['orthogonality'] or inv>POLICY['inverse']:
        raise NumericalUnresolved('full orthogonality or coordinate-inverse quality failed')
    if reconstruction>_limit(A,HQ) or coordinate>_limit(H,AQ):
        raise NumericalUnresolved('coordinate reconstruction or product identity failed')
    # Every incumbent obeys the same normalized residual guard as proposals.
    # This rejects arbitrary QR completions of unresolved dependent inputs;
    # it neither deletes a mode nor returns a mathematical rank certificate.
    row_norms=np.einsum('ij,ij->i',A,A)
    dual_norms=np.einsum('ij,ij->j',Hi,Hi)
    residual_lower=(1.-orth)/(row_norms*dual_norms)
    if (not np.all(np.isfinite(residual_lower))
            or np.min(residual_lower)<=POLICY['residual_gram_floor']):
        raise NumericalUnresolved('current row residual violates conditioning guard')
    gram_difference=float(np.linalg.norm(cache['gram']-gram))
    if gram_difference>_limit(gram):raise NumericalUnresolved('incremental row Gram differs')
    report=dict(orthogonality_defect=orth,coordinate_inverse_defect=inv,
        reconstruction_defect=reconstruction,coordinate_product_defect=coordinate,
        incremental_gram_defect=gram_difference,
        minimum_current_residual_gram_lower=float(np.min(residual_lower)))
    if target_products:
        V=Q@cache['T'];S=V@Q.T;z=Q@cache['u']
        differences=(float(np.linalg.norm(cache['V']-V)),
            float(np.linalg.norm(cache['S']-S)),float(np.linalg.norm(cache['z']-z)))
        if any(delta>_limit(expected) for delta,expected in zip(differences,(V,S,z))):
            raise NumericalUnresolved('target or moment cache product differs')
        report.update(target_product_defect=differences[0],projected_target_defect=differences[1],
            moment_product_defect=differences[2])
    return report

def build(A,T,u,eta=100.):
    A,T,u=_real(A,'A',2),_real(T,'T',2),_real(u,'moment',1)
    m,d=A.shape
    if m>d or T.shape!=(d,d) or u.shape!=(d,) or not np.array_equal(T,T.T):
        raise ValueError('compatible dictionary, symmetric target and moment required')
    eta=float(eta)
    if not math.isfinite(eta) or eta<0:raise ValueError('finite nonnegative eta required')
    seen={}
    for i,row in enumerate(A):
        key=hashlib.sha256(np.ascontiguousarray(row)).digest()
        if key in seen and np.array_equal(row,A[seen[key]]):
            raise NumericalUnresolved('exact duplicate current rows')
        seen[key]=i
    A=np.array(A,copy=True,order='C');u=np.array(u,copy=True,order='C')
    q,r=qr(A.T,mode='economic',check_finite=False)
    sign=np.where(np.diag(r)<0.,-1.,1.)
    Q=np.ascontiguousarray((q*sign).T)
    H=np.ascontiguousarray((sign[:,None]*r).T)
    if np.any(np.diag(H)==0):raise NumericalUnresolved('singular full-row coordinate map')
    Hi=solve_triangular(H,np.eye(m),lower=True,check_finite=False)
    if not np.all(np.isfinite(Hi)):raise NumericalUnresolved('nonfinite coordinate inverse')
    V=Q@T;S=V@Q.T;S=.5*(S+S.T);z=Q@u
    target_norm2=math.fsum(_norm2(T[k:k+POLICY['block_size']])
        for k in range(0,d,POLICY['block_size']))
    cache=dict(A=A,T=T,u=u,eta=eta,Q=Q,H=H,Hi=Hi,V=V,S=S,z=z,
        gram=Q@Q.T,replacements=0,target_norm2=target_norm2)
    quality=_identities(cache,target_products=False)
    measured=direct_measure(cache)
    subtractive=target_norm2-_norm2(S)+eta*(_norm2(u)-_norm2(z))
    if abs(subtractive-measured['objective'])>POLICY['relative']*max(1.,abs(measured['objective'])):
        raise NumericalUnresolved('initial direct and subtractive objectives disagree')
    cache.update(objective=measured['objective'],build_measurement=measured,
        build_quality=quality,subtractive_objective=subtractive)
    return cache

def removed(cache,i):
    i=_index(cache,i);c=cache['Hi'][:,i]
    n=float(np.linalg.norm(c))
    if not math.isfinite(n) or n<=0:raise NumericalUnresolved('invalid dual coordinate')
    h=c/n;q=h@cache['Q'];qT=h@cache['V']
    qnorm=float(np.linalg.norm(q))
    if not math.isfinite(qnorm) or abs(qnorm-1)>POLICY['orthogonality']:
        raise NumericalUnresolved('removed direction has invalid norm')
    # Preserve q=hQ and qT=hV while making the removed direction unit length.
    h=h/qnorm;q=q/qnorm;qT=qT/qnorm
    coefficient=qT@cache['Q'].T
    coupling=coefficient-(coefficient@h)/(h@h)*h
    rayleigh=float(qT@q);moment=float(q@cache['u'])
    old_gain=2*_norm2(coupling)+rayleigh*rayleigh+cache['eta']*moment*moment
    return dict(index=i,h=h,q=q,qT=qT,dual_coordinate_norm=n,
        normalized_dual_norm=n*qnorm,old_gain=old_gain,
        direction_norm_before=qnorm,moment=moment,rayleigh=rayleigh)

def row_gradient(cache,i):
    i=_index(cache,i);dual=cache['Hi'][:,i]
    b=dual@cache['S']
    gradient=-4*(b@cache['V']-(b@cache['S'])@cache['Q'])
    gradient-=2*cache['eta']*float(dual@cache['z'])*(cache['u']-cache['z']@cache['Q'])
    if not np.all(np.isfinite(gradient)):raise NumericalUnresolved('nonfinite row gradient')
    return gradient

def direct_gain(cache,rem,p,*,pT=None):
    """Original-target conditional gain after the fixed two residual passes."""
    p=_real(p,'candidate row',1)
    if p.shape!=(cache['A'].shape[1],):raise ValueError('candidate dimension differs')
    raw_norm2=_norm2(p)
    if raw_norm2<=0:raise ValueError('zero candidate row')
    direct=p@cache['T']
    if pT is not None:
        supplied=_real(pT,'candidate target product',1)
        if supplied.shape!=p.shape or np.linalg.norm(supplied-direct)>_limit(direct):
            raise NumericalUnresolved('supplied candidate target product differs')
    v=p.copy();vT=direct.copy();Q,V,q,qT=cache['Q'],cache['V'],rem['q'],rem['qT']
    for _ in range(POLICY['residualization_passes']):
        projection=v@Q.T;along=float(v@q)
        v=v-projection@Q+along*q
        vT=vT-projection@V+along*qT
    rho=_norm2(v)
    normalized_rho=rho/raw_norm2
    if not math.isfinite(normalized_rho) or normalized_rho<=POLICY['residual_gram_floor']:
        raise NumericalUnresolved('candidate residual violates fixed conditioning guard')
    coefficient=vT@Q.T;h=rem['h']
    coupling=coefficient-(coefficient@h)/(h@h)*h
    rayleigh=float(vT@v);moment=float(v@cache['u'])
    gain=2*_norm2(coupling)/rho+(rayleigh/rho)**2+cache['eta']*moment*moment/rho
    if not math.isfinite(gain):raise NumericalUnresolved('nonfinite conditional gain')
    return dict(gain=gain,rho=rho,normalized_residual_gram=normalized_rho,
        residual=v,residual_T=vT,target_product=direct,raw_norm2=raw_norm2,
        rayleigh_numerator=rayleigh,moment_numerator=moment)

def replace(cache,i,p,*,strict=True,pT=None):
    """Prepare all arrays before returning; failures and rejects never mutate."""
    if not math.isfinite(cache['objective']):raise NumericalUnresolved('nonfinite cached objective')
    i=_index(cache,i);p=_real(p,'candidate row',1)
    rem=removed(cache,i)
    old=direct_gain(cache,rem,cache['A'][i])
    new=direct_gain(cache,rem,p,pT=pT)
    scale=max(1.,abs(old['gain']),abs(new['gain']),abs(cache['objective']))
    if abs(old['gain']-rem['old_gain'])>POLICY['relative']*scale:
        raise NumericalUnresolved('independent incumbent removal gains disagree')
    decrease=new['gain']-old['gain']
    threshold=POLICY['strict_multiplier']*np.finfo(float).eps*scale
    report=dict(accepted=False,direct_gain=decrease,old_gain=old['gain'],new_gain=new['gain'],
        strict_threshold=threshold,normalized_residual_gram=new['normalized_residual_gram'],
        incumbent_gain_discrepancy=old['gain']-rem['old_gain'])
    if strict and decrease<=threshold:
        report['status']='NO_STRICT_IMPROVEMENT';return cache,report
    if np.array_equal(p,cache['A'][i]):
        report['status']='EXACT_NOOP';return cache,report
    nu=math.sqrt(new['rho']);qnew=new['residual']/nu
    orientation=-1. if float(qnew@rem['q'])<0 else 1.
    qnew*=orientation
    w=qnew-rem['q'];wT=orientation*new['residual_T']/nu-rem['qT'];h=rem['h']
    A,Q,H,Hi,V,S,z=(cache[k] for k in ('A','Q','H','Hi','V','S','z'))
    Qnew=Q+np.outer(h,w);Vnew=V+np.outer(h,wT)
    coupling=V@w;self_pair=float(wT@w)
    dS=np.outer(h,coupling)+np.outer(coupling,h)+self_pair*np.outer(h,h)
    Snew=S+dS;Snew=.5*(Snew+Snew.T)
    dz=h*float(w@cache['u']);znew=z+dz
    delta=p-A[i];aw=A@w;b=Qnew@delta
    unit=np.zeros(len(A));unit[i]=1.
    X=np.column_stack((aw,unit));Y=np.column_stack((h,b))
    Hnew=H+X@Y.T;left=Hi@X;small=np.eye(2)+Y.T@left
    condition=float(np.linalg.cond(small));determinant=float(np.linalg.det(small))
    identity=orientation*nu*rem['normalized_dual_norm']
    if not math.isfinite(condition) or condition>POLICY['small_condition']:
        raise NumericalUnresolved('small Woodbury system is unresolved')
    if abs(determinant-identity)>POLICY['determinant']*max(1.,abs(determinant),abs(identity)):
        raise NumericalUnresolved('Woodbury determinant identity differs')
    Hinew=Hi-left@np.linalg.solve(small,Y.T@Hi)
    old_qw=Q@w
    gramnew=cache['gram']+np.outer(h,old_qw)+np.outer(old_qw,h)+_norm2(w)*np.outer(h,h)
    orth=float(np.linalg.norm(gramnew-np.eye(len(A))))
    if orth>POLICY['orthogonality']:
        raise NumericalUnresolved('updated orthogonality guard failed')
    stable=2*float(np.einsum('ij,ij->',S,dS))+_norm2(dS)
    stable+=cache['eta']*(2*float(z@dz)+_norm2(dz))
    if abs(stable-decrease)>POLICY['relative']*scale:
        raise NumericalUnresolved('direct and stable cache replacement gains disagree')
    arrays=(Qnew,Vnew,Snew,znew,Hnew,Hinew,gramnew)
    if not all(np.all(np.isfinite(a)) for a in arrays):
        raise NumericalUnresolved('nonfinite proposed cache')
    Anew=A.copy();Anew[i]=p
    result=dict(cache,A=Anew,Q=Qnew,V=Vnew,S=Snew,z=znew,H=Hnew,Hi=Hinew,
        gram=gramnew,objective=cache['objective']-decrease,
        replacements=cache['replacements']+1)
    offrow=aw.copy();offrow[i]=0.
    report.update(accepted=True,status='ROW_REPLACED',stable_cache_gain=stable,
        direct_minus_stable=decrease-stable,small_condition=condition,
        small_determinant=determinant,determinant_identity=identity,
        finite_offrow_coordinate_leakage=float(np.linalg.norm(offrow)),
        incremental_orthogonality_defect=orth)
    return result,report

def audit(cache):
    """Independent full QR rebuild; caller decides when to commit this basis."""
    quality=_identities(cache)
    old=direct_measure(cache)
    rebuilt=build(cache['A'],cache['T'],cache['u'],cache['eta'])
    new=rebuilt['build_measurement']
    tolerance=POLICY['relative']*max(1.,abs(old['objective']),abs(new['objective']))
    if abs(cache['objective']-old['objective'])>tolerance or abs(old['objective']-new['objective'])>tolerance:
        raise NumericalUnresolved('full direct objective audit differs')
    transition=cache['Q']@rebuilt['Q'].T
    span_error=float(np.linalg.norm(cache['Q']-transition@rebuilt['Q']))
    if span_error>_limit(cache['Q']):raise NumericalUnresolved('rebuilt row span differs')
    return rebuilt,dict(_copyright=CREDIT,status='CACHE_AUDIT_PASS',quality=quality,
        previous_direct=old,rebuilt_direct=new,basis_projection_difference=span_error,
        accumulated_minus_direct=cache['objective']-old['objective'])
