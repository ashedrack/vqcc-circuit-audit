# Copyright 2026 Syed Asad Ali. Licensed under Apache-2.0. Credits: Syed Asad Ali, working with a team of AI agents (GPT-6 Astra Pro, Gemini 4 Argon, Fable 5.2, Mythos 5.2 and Opus 5.5), with Claude Science supporting the research.
"""Numerical baseline bounds only; no word, physical coefficient or offset fit."""
import math
import numpy as np
from chem_arch.clique_psd import component as clique
from chem_arch.span_learning import cache

EPS = np.finfo(np.float64).eps
BLOCK = 128


def up(x):
    x = float(x)
    if not math.isfinite(x):
        raise ArithmeticError('nonfinite bound')
    return float(np.nextafter(x, np.inf))


def down(x):
    x = float(x)
    if not math.isfinite(x):
        raise ArithmeticError('nonfinite bound')
    return float(np.nextafter(x, -np.inf))


def gamma(n):
    x = int(n) * EPS
    if not 0 <= x < .01:
        raise ArithmeticError('rounding model outside declared range')
    return up(x / (1. - x))


def norm(x):
    """Upward scalar Frobenius bound under the declared binary64 model."""
    return up(float(np.linalg.norm(x)) * (1. + gamma(2*x.size + 16)) + 1e-300)


def mm(x, y, ex=0., ey=0., ox=None, oy=None):
    z = x @ y
    nx, ny = norm(x), norm(y)
    ox = nx if ox is None else ox
    oy = ny if oy is None else oy
    e = up(gamma(2*x.shape[1]+8)*nx*ny + ex*oy + ey*ox + ex*ey + 1e-300)
    if not np.isfinite(z).all():
        raise ArithmeticError('nonfinite matrix product')
    return z, e


def add(x, y, ex=0., ey=0., sign=1.):
    z = x + sign*y
    return z, up(ex+ey+gamma(4)*(norm(x)+norm(y)))


def sym(x, e=0.):
    return (x+x.T)*.5, up(e+gamma(4)*norm(x))


def gersh(x, radius=0.):
    x, radius = sym(x, radius)
    lows, highs = [], []
    for i, row in enumerate(x):
        off = math.fsum(abs(float(v)) for j, v in enumerate(row) if j != i)
        allowance = gamma(2*len(row)+8)*(abs(float(row[i]))+off)
        lows.append(float(row[i])-off-allowance-radius)
        highs.append(float(row[i])+off+allowance+radius)
    return down(min(lows)), up(max(highs))


def op(x):
    gram, er = mm(x, x.T)
    return up(math.sqrt(max(0., gersh(gram, er)[1])))


def decode(words, edges):
    """Owned raw Givens loop followed by the two official normalizations."""
    raw = np.zeros((1220, 76), dtype=np.float64)
    raw[:, 0] = 1.
    for k, (p, c) in enumerate(edges):
        left, right = raw[:, p].copy(), raw[:, c].copy()
        theta = np.pi*(words[:, k].astype(np.float64)/128.)
        co, si = np.cos(theta), np.sin(theta)
        raw[:, p] = co*left-si*right
        raw[:, c] = si*left+co*right
    outer = raw/np.linalg.norm(raw, axis=1, keepdims=True)
    body = outer[76:].reshape(8, 143, 76)
    body = body/np.linalg.norm(body, axis=2, keepdims=True)
    if not np.isfinite(body).all():
        raise ArithmeticError('invalid decoded normalized vectors')
    return body


def residual(T, factors, factor_errors=None):
    """Actual products imply PSD feasibility; roundoff weakens the upper."""
    errors = [0.]*len(factors) if factor_errors is None else factor_errors
    covariance_radius = math.fsum(2*norm(f)*e+e*e for f, e in zip(factors, errors))
    squares, radii = [], []
    for first in range(0, len(T), BLOCK):
        last = min(len(T), first+BLOCK)
        z, ez = np.zeros((last-first, len(T)), dtype=np.float64), 0.
        for f in factors:
            part, ep = mm(f[:, first:last].T, f)
            z, ez = add(z, part, ez, ep)
        e, er = add(T[first:last], z, 0., ez, -1.)
        squares.append(float(np.vdot(e, e)))
        radii.append(er*er)
    value = math.sqrt(max(0., math.fsum(squares)))
    rounding = up(math.sqrt(math.fsum(radii)) + gamma(2*T.size+64)*max(value, 1e-300))
    allowance = up(rounding+covariance_radius)
    return dict(error=value, rounding_allowance=allowance,
                feasible_upper=up(value+allowance), block_size=BLOCK)


def input_arrays(root, paths, expected=None):
    with np.load(root/paths['submission'], allow_pickle=False) as z:
        W = np.array(z['W'], dtype=np.float64, order='C', copy=True)
        q = np.array(z['H2_I'], dtype=np.float64, order='C', copy=True)
        edges = np.array(z['tree_edges'], copy=True)
        submitted = np.array(z['angle_words'], copy=True)
    with np.load(root/paths['words'], allow_pickle=False) as z:
        words = np.array(z['words'], copy=True)
        if not np.array_equal(edges, z['tree_edges']):
            raise ValueError('authoritative tree differs from word artifact')
    if (words.shape != (1220,75) or words.dtype != np.uint8
        or not np.array_equal(words, submitted) or edges.shape != (75,2)
        or edges.dtype != np.int64 or np.any(edges < 0) or np.any(edges >= 76)
        or W.shape != (8,143,44) or q.shape != (8,44)
        or not np.isfinite(W).all() or not np.isfinite(q).all()):
        raise ValueError('P37 arrays do not match the frozen geometry')
    with np.load(root/paths['packing'], allow_pickle=False) as z:
        ii, jj, scale = z['iu0'].copy(), z['iu1'].copy(), z['sc'].copy()
    i0, j0 = np.triu_indices(76)
    if not (np.array_equal(ii,i0) and np.array_equal(jj,j0)
            and np.array_equal(scale,np.where(ii==jj,1.,np.sqrt(2.)))):
        raise ValueError('original target packing differs')
    body = decode(words, edges)
    A = np.ascontiguousarray((body[...,ii]*body[...,jj]*scale).reshape(1144,2926))
    T = np.load(root/paths['target'], mmap_mode='r', allow_pickle=False)
    if T.dtype != np.float64 or T.shape != (2926,2926) or not T.flags.c_contiguous:
        raise ValueError('original target layout differs')
    identities = dict(dictionary_sha256=clique.array_hash(A), W_sha256=clique.array_hash(W),
        words_sha256=clique.array_hash(words), offset_sha256=clique.array_hash(q-W.sum(axis=1)))
    native = float(.25*np.sum((np.sum(np.abs(W),axis=1)+np.abs(q))**2))
    if expected is not None:
        if any(expected[k] != v for k,v in identities.items()) or expected['native_api_binding_only'] != native:
            raise ValueError('unchanged numerical input reconstruction differs')
        return A,T,W,native,expected
    # Literal official einsum and lower-triangle symmetrization audit, once.
    X = np.einsum('tjp,tjq,tjl->tlpq', body, body, W, optimize=True)
    X = np.tril(X)+np.swapaxes(np.tril(X,k=-1),-1,-2)
    official_F = X[...,ii,jj]*scale
    Fs, ers = [], []
    for a, w in zip(A.reshape(8,143,2926), W):
        f, er = mm(w.T,a)
        Fs.append(f); ers.append(er)
    difference = norm(np.stack(Fs)-official_F)
    if difference > 1e-10*max(1.,norm(official_F)):
        raise ArithmeticError('actual projector/official channel semantics disagree')
    incumbent = residual(T,Fs,ers)
    official_error = residual(T,list(official_F))['error']
    if abs(official_error-.01999997766135142) > 2e-9:
        raise ArithmeticError('incumbent original tensor error differs from inherited PASS')
    report = dict(identities,
        official_channel_difference=difference, official_error=official_error,
        native_api_binding_only=native, incumbent=incumbent)
    return A,T,W,native,report


def witness_summary(T, Qs, Ks):
    """Block contractions of E=T-sum Q.T K Q, with product radii."""
    opq = [op(q) for q in Qs]
    L = [mm(k,q,oy=oq) for k,q,oq in zip(Ks,Qs,opq)]
    sq, pr, tr, rad2, doterr = [], [], [], [], []
    for first in range(0,len(T),BLOCK):
        last=min(len(T),first+BLOCK)
        e,er=T[first:last].copy(),0.
        for q,(l,el),oq in zip(Qs,L,opq):
            a,ea=mm(q[:,first:last].T,l,ey=el,ox=oq)
            e,er=add(e,a,er,ea,-1.)
        sq.append(float(np.vdot(e,e)))
        pr.append(float(np.vdot(T[first:last],e)))
        tr.extend(float(e[j-first,j]) for j in range(first,last))
        rad2.append(er*er)
        doterr.append(gamma(2*e.size+16)*norm(T[first:last])*norm(e))
    n=math.sqrt(max(0.,math.fsum(sq)))
    en=up(math.sqrt(math.fsum(rad2))+gamma(2*T.size+64)*max(n,1e-300))
    tn=norm(T)
    return dict(norm=n,norm_upper=up(n+en),matrix_radius=en,pairing=math.fsum(pr),
        pairing_radius=up(tn*en+math.fsum(doterr)+gamma(2*len(pr)+8)*math.fsum(abs(x) for x in pr)),
        trace=math.fsum(tr),trace_radius=up(math.sqrt(len(T))*en+gamma(2*len(T)+8)*math.fsum(abs(x) for x in tr)))


def span_report(A,T):
    c=cache.build(A,T,np.zeros(len(T)),eta=0.)
    Q,H,Hi,S=(c[k] for k in ('Q','H','Hi','S'))
    gram,eg=mm(Q,Q.T)
    gd,ged=add(gram,np.eye(len(Q)),eg,0.,-1.)
    orth=up(norm(gd)+ged)
    B,eb=mm(Hi,A)
    D,ed=add(B,Q,eb,0.,-1.)
    delta=up(norm(D)+ed)
    if orth>=1 or delta>=math.sqrt(1-orth):
        raise ArithmeticError('actual dictionary row-space perturbation unresolved')
    rho=up(delta/(math.sqrt(1-orth)-delta)+orth)
    measured=witness_summary(T,[Q],[S])
    qop=up(math.sqrt(1+orth))
    # S is the frozen cache's rounded sym((Q@T)@Q.T).
    _,ev=mm(Q,T,ox=qop)
    _,es=mm(c['V'],Q.T,ex=ev,oy=qop)
    es=up(es+gamma(4)*norm(S))
    allowance=up(measured['matrix_radius']+qop*qop*es+rho*(2+orth)*norm(T))
    lower=max(0.,down(measured['norm']-allowance))
    upper=up(measured['norm']+allowance)
    values,V=np.linalg.eigh(S)
    sv,ee=mm(S,V)
    vd=V*values
    ev,ee=add(sv,vd,ee,gamma(4)*norm(vd),-1.)
    er=up(norm(ev)+ee)
    vg,ve=mm(V.T,V)
    vev,ve=add(vg,np.eye(len(V)),ve,0.,-1.)
    vo=up(norm(vev)+ve)
    if vo>=1:
        raise ArithmeticError('projected eigensystem orthogonality unresolved')
    polar=up(vo/(1+math.sqrt(1-vo)))
    eig_radius=up(er*math.sqrt(1+vo)+norm(S)*vo+max(abs(values[0]),abs(values[-1]))*(2*polar+polar*polar))
    borth=up(orth+2*qop*delta+delta*delta)
    if borth>=1:
        raise ArithmeticError('actual span orthogonalization unresolved')
    zeta=up(delta+borth/(1+math.sqrt(1-borth)))
    eig_radius=up(eig_radius+es+zeta*(1+qop)*norm(T))
    vals=values[::-1]
    ranks={}
    for k in (352,344):
        terms=[]; lo_terms=[]; hi_terms=[]
        for j,v in enumerate(vals):
            lo,hi=float(v)-eig_radius,float(v)+eig_radius
            if j<k:
                terms.append(min(float(v),0.)**2)
                lo_terms.append(min(hi,0.)**2); hi_terms.append(min(lo,0.)**2)
            else:
                terms.append(float(v)**2)
                lo_terms.append(0. if lo<=0<=hi else min(lo*lo,hi*hi))
                hi_terms.append(max(lo*lo,hi*hi))
        raw=math.sqrt(measured['norm']**2+math.fsum(terms))
        ranks[str(k)]=dict(error=raw,lower=max(0.,down(math.sqrt(lower*lower+math.fsum(lo_terms)))),
            upper=up(math.sqrt(upper*upper+math.fsum(hi_terms))),eigenvalue_radius=eig_radius,
            scope='global dictionary PSD rank relaxation; no per-group rank constraint')
    chosen=np.argsort(values)[::-1][:352]
    chosen=chosen[values[chosen]>0]
    f=np.sqrt(values[chosen])[:,None]*(V[:,chosen].T@Q)
    direct=residual(T,[f])
    if abs(direct['error']-ranks['352']['error'])>max(1e-9,10*allowance):
        raise ArithmeticError('rank352 direct residual disagrees with spectral tail')
    ranks['352']['direct_error']=direct['error']
    return dict(span=dict(error=measured['norm'],lower=lower,upper=upper,allowance=allowance,
        actual_rowspace_perturbation=rho,conditioning=c['build_quality']), ranks=ranks,
        full_rows=len(A),dimension=len(T),label='finite numerical evaluation, with conservative binary64 perturbation bounds')


def prepare_dual(model):
    """Precompute only small compressed products; rounded J*A has a radius."""
    entries=[]
    qops=[op(q) for q in model['Q']]
    for a,h in zip(model['A'],model['H']):
        J=np.linalg.solve(h,np.eye(len(h)))
        B,eB=mm(J,a)
        ob=op(B)
        G,eG=mm(B,B.T,ox=ob,oy=ob)
        G,eG=sym(G,eG)
        eG=up(eG+2*ob*eB+eB*eB)
        BT,eBT=mm(B,model['T'],ox=ob)
        Z,eZ=mm(BT,B.T,ex=eBT,oy=ob)
        Z,eZ=sym(Z,eZ)
        cross=[mm(B,q.T,ox=ob,oy=oq) for q,oq in zip(model['Q'],qops)]
        entries.append(dict(G=G,eG=eG,Z=Z,eZ=eZ,cross=cross,eB=eB,opB=ob))
    return entries


def cone_bracket(model,state,dual):
    clique.validate_state(model,state)
    ws=clique.actual_factors(model,state['K'])
    factors=[]; errors=[]
    for w,a in zip(ws,model['A']):
        f,e=mm(w,a);factors.append(f);errors.append(e)
    primal=residual(model['T'],factors,errors)
    del factors,errors,ws
    E=witness_summary(model['T'],model['Q'],state['K'])
    maxima=[]; gam=0.
    for ent in dual:
        Z,ez=ent['Z'].copy(),ent['eZ']
        for (M,em),K in zip(ent['cross'],state['K']):
            MK,ek=mm(M,K,ex=em)
            part,ep=mm(MK,M.T,ex=ek,ey=em)
            Z,ez=add(Z,part,ez,ep,-1.)
        ez=up(ez+E['norm_upper']*(2*ent['opB']*ent['eB']+ent['eB']**2))
        Z,ez=sym(Z,ez)
        _,V=np.linalg.eigh(Z)
        ov=op(V)
        tmp,et=mm(V.T,Z,ey=ez,ox=ov)
        DZ,edz=mm(tmp,V,ex=et,oy=ov)
        tmp,et=mm(V.T,ent['G'],ey=ent['eG'],ox=ov)
        DG,edg=mm(tmp,V,ex=et,oy=ov)
        gl=gersh(DG,edg)[0];zu=gersh(DZ,edz)[1]
        if gl<=0:
            raise ArithmeticError('actual-A generalized metric unresolved')
        ratio=up(max(0.,zu)/gl)
        gam=max(gam,ratio)
        maxima.append(dict(metric_lower=gl,residual_upper=zu,gamma_required=ratio,
                           actual_B_product_radius=ent['eB'],residual_radius=ez))
    gam=up(gam)
    T=model['T']; diag=[float(T[i,i]) for i in range(len(T))]
    trT=math.fsum(diag)
    etr=up(gamma(2*len(T)+8)*math.fsum(abs(x) for x in diag))
    p=E['pairing']-gam*trT
    pe=up(E['pairing_radius']+gam*etr+gamma(8)*(abs(E['pairing'])+abs(gam*trT)))
    n2=E['norm_upper']**2-2*gam*(E['trace']-E['trace_radius'])+len(T)*gam*gam
    n2=up(n2+gamma(16)*(E['norm_upper']**2+2*gam*(abs(E['trace'])+E['trace_radius'])+len(T)*gam*gam))
    if n2<0:
        raise ArithmeticError('polar norm bound unresolved')
    nu=up(math.sqrt(n2))
    lb=0. if nu==0 else max(0.,down(down(p-pe)/nu))
    if lb>primal['feasible_upper']+1e-10:
        raise ArithmeticError('lower/feasible-upper bracket inconsistent')
    return dict(sweep=state['cursor']//8,cursor=state['cursor'],lower=lb,
        feasible_upper=primal['feasible_upper'],primal=primal,gamma=gam,
        pairing=p,pairing_radius=pe,witness_norm_upper=nu,local_checks=maxima,
        small_form_error=math.sqrt(max(0.,clique.small_loss(model,state['K']))),
        label='actual-group unbounded cone; numerical certificate under declared binary64 model')
