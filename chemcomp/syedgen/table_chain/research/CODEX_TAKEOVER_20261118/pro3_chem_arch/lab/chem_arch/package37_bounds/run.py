#!/usr/bin/env python
# Copyright 2026 Syed Asad Ali. Licensed under Apache-2.0. Credits: Syed Asad Ali, working with a team of AI agents (GPT-6 Astra Pro, Gemini 4 Argon, Fable 5.2, Mythos 5.2 and Opus 5.5), with Claude Science supporting the research.
"""One bounded, resumable P37 relaxation study. Prepare/reuse are stdlib only."""
import time
START = time.monotonic()
import argparse
import fcntl
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import platform
import resource
import shutil
import sys
import traceback

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
OUT = HERE/'study'
sys.path.insert(0,str(ROOT))
CREDIT = 'Copyright 2026 Syed Asad Ali. Licensed under Apache-2.0. Credits: Syed Asad Ali, working with a team of AI agents (GPT-6 Astra Pro, Gemini 4 Argon, Fable 5.2, Mythos 5.2 and Opus 5.5), with Claude Science supporting the research.'
SETTINGS = dict(R=8,B=143,C=44,n=76,d=2926,beta=8,J=5,threshold=.015,
    baseline_rank=352,secondary_rank=344,sweeps=128,
    checkpoints=[0,1,2,4,8,16,32,64,128],total_seconds=600.,slice_max_seconds=120.,
    hard_cap_gib=1.4,estimate_gib=.90,row_block=128)
PREFIX='inputs/pro3_chem_bundle/research/chem_codes_20261113/codes_b3/package37/'
INPUTS={
 'submission':(PREFIX+'submission.npz','1ce56aed932660afc38e07ac05e3448ff2ace49c35390ba87753aa12921dc35a'),
 'words':(PREFIX+'build/words.npz','df0d4666b971069fd3c0541c18709fcde5df04abde0614f36ff9628dae7b9edb'),
 'target':('chem_arch/cache/target.npy','3bd50c219a7dde0c0f3c4bea28403424e1485afd3e9bff29a2769336964dedb6'),
 'packing':('chem_arch/cache/physics.npz','f21f0d6cf9520f353a3886218b78d543aec470596ee93160219eb59730f7289d'),
 'official_pass':('chem_arch/logs/package37_official.log','c3e1cc79d0c972e7c68ae998e38e4a69455bea482e8fe95730852e89e12d468d'),
 'official_semantics':('inputs/pro3_chem_bundle/data/competition/verifiers/dfthcsos/scoreinfra/dfthc_math.py','ae82898d47a7a86b96378fb906e0f8a9f46003065cf19c7c09952a123b5b5af8')}
SOURCES=('chem_arch/package37_bounds/run.py','chem_arch/package37_bounds/bounds.py',
 'chem_arch/package37_bounds/BOUND_PROTOCOL.md','chem_arch/package37_bounds/BUDGET_REVISION.md',
 'chem_arch/clique_psd/component.py','chem_arch/span_learning/cache.py',
 'chem_arch/free7/state_io.py','chem_arch/positive_dictionary/kernels.py','chem_arch/guarded_run.py')
THREADS=('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','VECLIB_MAXIMUM_THREADS')


def digest(path):
    path=Path(path)
    if path.is_symlink() or not path.is_file():
        raise ValueError('regular immutable file required: '+str(path))
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def jhash(x):
    return hashlib.sha256(json.dumps(x,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()


def atomic(path,value):
    path=Path(path); pending=path.with_name(path.name+'.pending')
    if pending.exists():raise RuntimeError('unresolved pending publication: '+str(pending))
    with pending.open('x') as f:
        json.dump(value,f,sort_keys=True,indent=2,allow_nan=False);f.write('\n');f.flush();os.fsync(f.fileno())
    os.replace(pending,path)


def environment():
    return dict(python=platform.python_version(),numpy=importlib.metadata.version('numpy'),
        scipy=importlib.metadata.version('scipy'),threads={k:os.environ.get(k) for k in THREADS},
        PYTHONDONTWRITEBYTECODE=os.environ.get('PYTHONDONTWRITEBYTECODE'))


def check_environment(env):
    if not env['python'].startswith('3.12.') or any(v!='1' for v in env['threads'].values()) or env['PYTHONDONTWRITEBYTECODE']!='1':
        raise ValueError('Python3.12, BLAS1 and no bytecode required')


def prepare():
    env=environment();check_environment(env)
    inputs={}
    for role,(name,sha) in INPUTS.items():
        if digest(ROOT/name)!=sha:raise ValueError('input identity differs: '+role)
        inputs[role]=dict(path=name,sha256=sha,bytes=(ROOT/name).stat().st_size)
    p=dict(_copyright=CREDIT,status='P37_BOUND_SOURCE_PREFLIGHT_PASS',settings=SETTINGS,
        files={name:digest(ROOT/name) for name in SOURCES},inputs=inputs,environment=env)
    p['seal']=jhash(p)
    path=HERE/'preflight.json'
    if path.exists():
        if json.loads(path.read_text())!=p:raise ValueError('existing preflight differs')
    else:atomic(path,p)
    print(json.dumps(dict(status=p['status'],sha256=digest(path),files=len(p['files']))))


def verify_preflight():
    p=json.loads((HERE/'preflight.json').read_text())
    if p['seal']!=jhash({k:v for k,v in p.items() if k!='seal'}) or p['settings']!=SETTINGS:
        raise ValueError('preflight seal/settings differ')
    env=environment();check_environment(env)
    if p['environment']!=env:raise ValueError('frozen numerical environment differs')
    for name,sha in p['files'].items():
        if digest(ROOT/name)!=sha:raise ValueError('frozen source differs: '+name)
    if set(p['files'])!=set(SOURCES):raise ValueError('source closure differs')
    for role,(name,sha) in INPUTS.items():
        if p['inputs'][role]['path']!=name or p['inputs'][role]['sha256']!=sha or digest(ROOT/name)!=sha:
            raise ValueError('frozen input differs: '+role)
    return digest(HERE/'preflight.json')


def log_finish(path):
    rows=[]
    for line in Path(path).read_text().splitlines():
        try:v=json.loads(line)
        except ValueError:continue
        if isinstance(v,dict) and v.get('event')=='finish':rows.append(v)
    if len(rows)!=1 or rows[0]['returncode']!=0:
        raise RuntimeError('previous guard is not normally complete')
    return rows[0]


def emit(x):
    out=dict(x);out['_copyright']=CREDIT
    out['peak_rss_mib']=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024
    print(json.dumps(out,sort_keys=True,allow_nan=False),flush=True)


def status_load(binding):
    path=OUT/'status.json'
    if not path.exists():return None
    status=json.loads(path.read_text())
    if status['seal']!=jhash({k:v for k,v in status.items() if k!='seal'}) or status['binding']!=binding:
        raise ValueError('saved metadata binding/seal differs')
    if digest(OUT/'state.npz')!=status['state_sha256']:
        raise ValueError('saved state file differs')
    return status


def main():
    p=argparse.ArgumentParser();p.add_argument('--prepare',action='store_true')
    p.add_argument('--seconds',type=float,default=120.);p.add_argument('--attempt');p.add_argument('--guard-log')
    args=p.parse_args()
    if args.prepare:return prepare()
    if not 0<args.seconds<=120 or not args.attempt or not args.attempt.isdecimal() or not args.guard_log:
        raise ValueError('unique numeric attempt, guard log and 0<seconds<=120 required')
    OUT.mkdir(exist_ok=True)
    lock=(OUT/'.study.lock').open('a+')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    if (OUT/'active.json').exists() or (OUT/'failure.json').exists() or list(OUT.glob('*.pending')):
        raise RuntimeError('interrupted/failed attempt is held for explicit review')
    binding=verify_preflight()
    prior=status_load(binding)
    attempts=[] if prior is None else prior['attempts']
    for item in attempts:
        finish=log_finish(ROOT/item['guard_log'])
        item['charged_seconds']=max(item['body_seconds'],finish['seconds'])
        item['guard_peak_rss_mib']=finish['peak_rss_mib']
        item['guard_log_sha256']=digest(ROOT/item['guard_log'])
    carried=math.fsum(x['charged_seconds'] for x in attempts)
    if prior and prior['terminal']:
        if digest(OUT/'result.json')!=prior['result_sha256']:raise ValueError('terminal result differs')
        emit(dict(status='P37_BOUND_COMPLETED_REUSE',terminal=prior['outcome'],
            full_guard_charged_seconds=carried,budget_cutoff_seconds=600.,
            full_guard_overshoot_seconds=max(0.,carried-600.),
            no_new_numerical_units_after_cutoff=True,
            result_sha256=prior['result_sha256'],new_blocks=0))
        return
    if any(x['attempt']==args.attempt for x in attempts):raise ValueError('attempt label already used')
    guard=Path(args.guard_log).resolve()
    if guard.parent!=OUT.resolve() or not guard.name.startswith('bound_') or not guard.is_file():
        raise ValueError('current unique guard log must already exist under study/')
    active=dict(_copyright=CREDIT,binding=binding,attempt=args.attempt,
        guard_log=str(guard.relative_to(ROOT)),pid=os.getpid(),started_wall=time.time(),
        carried_seconds=carried,previous_state=None if prior is None else prior['state_sha256'])
    atomic(OUT/'active.json',active)
    state=None
    try:
        # All numerical imports/data occur after immutable admission and active marker.
        import numpy as np
        from chem_arch.free7 import state_io
        from chem_arch.package37_bounds import bounds as b
        from chem_arch.clique_psd import component as c
        if prior:
            state=state_io.load_state(OUT/'state.npz')
            if state['binding']!=binding or state['stage']!=prior['stage'] or state['terminal']:
                raise ValueError('saved compact state metadata differs')
        else:
            state=dict(_copyright=CREDIT,binding=binding,stage='INPUT',input_report=None,
                span=None,group=None,qr_hashes=None,brackets=[],terminal=False,outcome=None)
        base_report=dict(incumbent_legal_PASS_unchanged=True,no_candidate_fit=True,
            conditional_fixed_moment_problem_tested=False,settings=SETTINGS,binding=binding)
        current=dict(attempt=args.attempt,guard_log=active['guard_log'])

        def elapsed():return carried+time.monotonic()-START
        def pause():return elapsed()>=600. or time.monotonic()-START>=args.seconds
        def commit():
            if shutil.disk_usage(OUT).free < 36*1024**2:
                raise RuntimeError('DiskHold: 32MiB reserve plus4MiB pending state')
            state_io.save_state(OUT/'state.npz',state)
            current['body_seconds']=time.monotonic()-START
            current['charged_seconds']=current['body_seconds']
            meta=dict(_copyright=CREDIT,binding=binding,state_sha256=digest(OUT/'state.npz'),
                stage=state['stage'],terminal=state['terminal'],outcome=state['outcome'],
                attempts=attempts+[dict(current)],elapsed_seconds=elapsed(),
                group_cursor=None if state['group'] is None else state['group']['cursor'],
                result_sha256=digest(OUT/'result.json') if state['terminal'] else None)
            meta['seal']=jhash(meta);atomic(OUT/'status.json',meta)

        def finish(outcome):
            state['terminal']=True;state['outcome']=outcome;state['stage']='COMPLETE'
            report=dict(base_report,status=outcome,input_report=state['input_report'],
                span=state['span'],brackets=state['brackets'],
                group_cursor=None if state['group'] is None else state['group']['cursor'],
                elapsed_seconds_before_final_publication=elapsed(),
                budget_cutoff_seconds=600.,atomic_unit_completion_allowed=True,
                observed_overshoot_seconds=max(0.,elapsed()-600.),
                no_new_numerical_units_after_cutoff=True,
                full_guard_time_authoritative=True)
            if state['brackets']:
                report['best_lower']=max(x['lower'] for x in state['brackets'])
                report['best_feasible_upper']=min(x['feasible_upper'] for x in state['brackets'])
            atomic(OUT/'result.json',dict(_copyright=CREDIT,**report))
            commit()

        def decision():
            if not state['brackets']:return None
            if max(x['lower'] for x in state['brackets'])>.015:return 'P37_GROUP_CONE_EXCLUDED_AT_15MHA'
            if min(x['feasible_upper'] for x in state['brackets'])<=.015:return 'P37_GROUP_CONE_FEASIBLE_UPPER_AT_15MHA'
            return None

        if elapsed()>=600.:
            finish('P37_BOUND_BUDGET_UNRESOLVED')
        elif not pause():
            paths={k:v[0] for k,v in INPUTS.items()}
            A,T,W,native,input_report=b.input_arrays(ROOT,paths,expected=state['input_report'])
            if state['input_report'] is None:
                state['input_report']=input_report;state['stage']='SPAN';commit()
                emit(dict(event='incumbent',report=input_report,elapsed_seconds=elapsed()))
            if state['stage']=='SPAN' and not pause():
                state['span']=b.span_report(A,T);state['stage']='GROUP';commit()
                emit(dict(event='span_rank',report=state['span'],elapsed_seconds=elapsed()))
            if state['stage'] in ('GROUP','PSD') and not pause():
                model=c.prepare(T,list(A.reshape(8,143,2926)),native,128,
                    source_id=binding,implementation_id=digest(HERE/'bounds.py'))
                hashes={key:[c.array_hash(x) for x in model[key]] for key in ('Q','H','C')}
                if state['qr_hashes'] is not None and state['qr_hashes']!=hashes:
                    raise ArithmeticError('deterministic QR coordinates changed on normal continuation')
                state['qr_hashes']=hashes
                if state['group'] is None and not pause():
                    ks=[]
                    for w,h in zip(W,model['H']):
                        f=w.T@h;ks.append(c.sym(f.T@f))
                    g=dict(schema=1,binding=model['binding'],cursor=0,K=ks,
                        objective=c.small_loss(model,ks),history=[])
                    g['seal']=c._seal(g);state['group']=g;state['stage']='PSD';commit()
                dual=None
                while not pause() and not state['terminal']:
                    cursor=state['group']['cursor']
                    sweep=cursor//8
                    done={x['cursor'] for x in state['brackets']}
                    if cursor%8==0 and sweep in SETTINGS['checkpoints'] and cursor not in done:
                        if dual is None:dual=b.prepare_dual(model)
                        if pause():break
                        bracket=b.cone_bracket(model,state['group'],dual)
                        state['brackets'].append(bracket);commit()
                        emit(dict(event='cone_bracket',report=bracket,elapsed_seconds=elapsed()))
                        d=decision()
                        if d:finish(d);break
                    if pause():break
                    if cursor==8*128:
                        finish('P37_BOUND_FINITE_BRACKET_UNRESOLVED');break
                    state['group'],_=c.run(model,state['group'],max_blocks=1)
                    commit()
                    if state['group']['cursor']%8==0:
                        emit(dict(event='sweep',sweep=state['group']['cursor']//8,
                            small_error=math.sqrt(max(0.,state['group']['objective'])),elapsed_seconds=elapsed()))
        if not state['terminal'] and elapsed()>=600.:
            finish('P37_BOUND_BUDGET_UNRESOLVED')
        else:commit()
        # Publication and normal-stop work precede the last charged metadata save.
        emit(dict(status=state['outcome'] or 'P37_BOUND_PAUSED',stage=state['stage'],
            cursor=None if state['group'] is None else state['group']['cursor'],elapsed_seconds=elapsed()))
        commit()
        (OUT/'active.json').unlink()
    except BaseException as exc:
        failure=dict(_copyright=CREDIT,status='P37_BOUND_HELD_FAILURE',binding=binding,
            attempt=args.attempt,error_type=type(exc).__name__,error=str(exc),
            elapsed_seconds=carried+time.monotonic()-START,traceback=traceback.format_exc())
        if not (OUT/'failure.json').exists():atomic(OUT/'failure.json',failure)
        raise


if __name__=='__main__':main()
