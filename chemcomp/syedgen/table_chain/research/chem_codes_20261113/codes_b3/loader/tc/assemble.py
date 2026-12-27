# Copyright 2026 Syed Asad Ali. Apache-2.0.
# Credits: Syed Asad Ali with a team of AI agents (GPT-6 Astra Pro, Gemini 4 Argon, Fable 5.2, Mythos 5.2, Opus 5.5).
"""Assemble a complete chemistry package from a base package (D35) and a new physical table, then run every gate.

usage: assemble.py PHYS.npz BASE_PACKAGE_DIR "K1 K2 ..." OUTDIR [COMPILED_DIR] [--seeds N] [--allow-above-target]

PHYS.npz: words|angle_words (1220 x 75), w|W, H2|H2_I, tree_edges (must equal the base tree).
Loaders K.. are replaced by freshly compiled ones (taken from COMPILED_DIR/k<K>/ or COMPILED_DIR/ when they were
compiled for exactly these words, otherwise compiled now with compile_one.py). Every other loader keeps the base
plan and must come out byte-identical to the base .kmb; it is allowed only if batches k-1 and k are literally
unchanged. Same checks as our earlier assembler (assemble_from_C.py): changed batches must be covered by the
replacement list, the helper bit (bit7 ^ bit6) of every cell must be unchanged, literal padding is only rebound.

Gates run on the assembled package (all results written into OUTDIR):
  1. rebuild.py -> circuits/ + sources/            build.log
  2. unchanged loaders byte-identical to the base; replaced loaders identical to the compiled components
  3. verification/prove_loader_branches.py on all 15 sources (both directions) -> all_branch_proof.json, proof.log
  4. official dfthcsos/verify.py (submission.npz, circuits, --tree-edges submission.npz) -> official_verify.json
  5. Rust verifier tools/kme.sh dfthcsos -> kme_verify.json / kme_verify.log
  6. second rebuild in a fresh copy of the package -> rebuild.log, rebuild_verification.json (15 x .kmb and .kmx)
Summary: verification_summary.json (status PASS only if every gate passed) and manifest.json.
"""
import argparse, hashlib, json, os, shutil, subprocess, sys, time
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
QK = Path('/Users/asad.ali/Quantum-Kaggle')
VERIFIERS = QK / 'data/competition/verifiers'
RUNTIME = QK / 'local_team/dqi_arch/mac_runtime'
KME = QK / 'tools/kme.sh'
GUARD = [str(QK / 'tools/memguard.sh'), '8', 'nice', '-n', '10']
PY = ['/usr/bin/arch', '-arm64', sys.executable]
ENV = dict(os.environ, PYTHONPATH=f'{RUNTIME}:{VERIFIERS}', OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1',
           VECLIB_MAXIMUM_THREADS='1', MKL_NUM_THREADS='1')
N = 76


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def decode(words, edges, brot=8):
    """Official decoding (reconstruct_u_vectors), vectorized over rows; same code as our fastchem.decode."""
    ang = np.asarray(words, dtype=np.float64) / (1 << (brot - 1))
    v = np.zeros((ang.shape[0], N)); v[:, 0] = 1.0
    for t, (p, c) in enumerate(edges):
        pv = v[:, p].copy(); cv = v[:, c].copy()
        th = np.pi * ang[:, t]; co = np.cos(th); si = np.sin(th)
        v[:, p] = co * pv - si * cv
        v[:, c] = si * pv + co * cv
    return v


def run(cmd, cwd, log, guard=True):
    t = time.time()
    r = subprocess.run((GUARD if guard else []) + [str(c) for c in cmd], cwd=cwd, env=ENV, capture_output=True, text=True)
    Path(log).write_text(r.stdout + '\n--- stderr ---\n' + r.stderr)
    return r, round(time.time() - t, 2)


def find_component(root, k, prefix):
    """A compiled loader (plan, kmx, kmb, report) for exactly these words, or None."""
    if root is None:
        return None
    for d in (Path(root) / f'k{k}', Path(root)):
        plan, rep = d / f'angle_k_{k}.json', d / f'angle_k_{k}.report.json'
        if plan.exists() and rep.exists() and (d / f'angle_k_{k}.kmb').exists():
            pc = json.loads(plan.read_text()).get('padding_completion') or {}
            if pc.get('real_word_prefix_sha256') == prefix and json.loads(rep.read_text()).get('status') == 'PASS':
                return d
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('phys', type=Path); ap.add_argument('base', type=Path); ap.add_argument('ks'); ap.add_argument('out', type=Path)
    ap.add_argument('compiled', type=Path, nargs='?')
    ap.add_argument('--seeds', type=int, default=6)
    ap.add_argument('--allow-above-target', action='store_true')
    a = ap.parse_args()
    t0 = time.time()
    base, out = a.base.resolve(), a.out.resolve()
    auto = a.ks.strip() == 'auto'
    ks = [] if auto else sorted({int(x) for x in a.ks.replace(',', ' ').split()})
    assert all(1 <= k <= 14 for k in ks), 'loader 0 cannot be recompiled here (windowed k0 plan)'
    assert not out.exists(), f'Output exists: {out}'
    out.mkdir(parents=True)
    ev = dict(status='RUNNING', phys=str(a.phys.resolve()), phys_sha256=sha(a.phys), base=str(base),
              base_npz_sha256=sha(base / 'submission.npz'), requested_loaders=ks)

    # ---- 1. submission.npz
    bz = np.load(base / 'submission.npz', allow_pickle=False)
    Wbase = bz['angle_words'].astype(np.int64)
    with np.load(a.phys, allow_pickle=False) as c:
        W = c['words' if 'words' in c.files else 'angle_words'].astype(np.int64)
        w = c['w' if 'w' in c.files else 'W'].astype(np.float64)
        H2 = c['H2' if 'H2' in c.files else 'H2_I'].astype(np.float64)
        edges = c['tree_edges'] if 'tree_edges' in c.files else bz['tree_edges']
    assert W.shape == (1220, 75) and np.all((W >= 0) & (W <= 255))
    assert np.array_equal(edges, bz['tree_edges']), 'tree_edges differ from the base package'
    assert w.shape == bz['W'].shape and H2.shape == bz['H2_I'].shape
    same_words = np.array_equal(W, Wbase)
    same_all = same_words and np.array_equal(w, bz['W']) and np.array_equal(H2, bz['H2_I'])
    U = decode(W, edges)[76:].reshape(8, 143, 76)
    if same_words:
        # the base U was decoded on another machine: equal up to one unit in the last place (verify.py reads only U's shape)
        assert np.abs(U - bz['U']).max() < 1e-14, 'decode(words) does not reproduce the base U'
        ev['decode_max_abs_difference_to_base_U'] = float(np.abs(U - bz['U']).max())
        U = bz['U']
    if same_all:
        shutil.copy2(base / 'submission.npz', out / 'submission.npz')
    else:
        np.savez(out / 'submission.npz', U=U, W=w, H2_I=H2, H1_I=bz['H1_I'], Hsym_lower=bz['Hsym_lower'],
                 tree_edges=bz['tree_edges'], angle_words=W)
    ev.update(npz_copied_from_base=bool(same_all), npz_sha256=sha(out / 'submission.npz'))

    # ---- 2. bindings
    changed = sorted({int(t) // 5 for t in np.nonzero((W != Wbase).any(0))[0]})
    required = sorted(set(changed) | {b + 1 for b in changed if b + 1 < 15})
    if auto:
        ks = list(required); ev['requested_loaders'] = ks
        assert all(1 <= k <= 14 for k in ks), 'batch 0 changed: loader 0 cannot be recompiled here'
    ev.update(changed_batches=changed, loaders_that_must_be_replaced=required,
              changed_cells_per_batch={str(b): int((W[:, 5 * b:5 * b + 5] != Wbase[:, 5 * b:5 * b + 5]).sum()) for b in changed})
    assert set(required) <= set(ks), ('Changed loaders missing from the replacement list', sorted(set(required) - set(ks)))
    helper = lambda X: ((X >> 7) ^ (X >> 6)) & 1
    assert np.array_equal(helper(W), helper(Wbase)), 'Global helper semantics changed (bit7 ^ bit6 of some cell)'
    Wu = np.ascontiguousarray(W.astype(np.uint8))
    prefix = hashlib.sha256(Wu.tobytes()).hexdigest()
    words_only = out / 'build' / 'words.npz'
    words_only.parent.mkdir()
    np.savez(words_only, words=Wu, tree_edges=bz['tree_edges'])

    # ---- 3. components
    comps = {}
    for k in ks:
        d = find_component(a.compiled, k, prefix)
        if d is None:
            d = out / 'build' / f'k{k}'
            r, sec = run(PY + [HERE / 'compile_one.py', words_only, k, d, '--seeds', a.seeds],
                         HERE, out / 'build' / f'compile_k{k}.log')
            if r.returncode == 4:
                r, sec = run(PY + [HERE / 'compile_generic.py', words_only, k, d, '--seeds', 2], HERE,
                             out / 'build' / f'compile_k{k}.log')
            assert r.returncode == 0, (k, 'compile failed', r.stdout[-800:], r.stderr[-800:])
        rep = json.loads((d / f'angle_k_{k}.report.json').read_text())
        assert rep['status'] == 'PASS' and rep['qubits'] <= 128 and len(rep['proofs']) == 2
        assert {p['direction'] for p in rep['proofs']} == {'previous_to_current', 'current_to_previous'}
        assert all(p['loader'] == k and p['addresses'] == 1220 and p['all_phase_coefficients_zero']
                   and p['source_sha256'] == rep['kmx_sha256'] for p in rep['proofs'])
        assert sha(d / f'angle_k_{k}.kmb') == rep['kmb_sha256'] and sha(d / f'angle_k_{k}.json') == rep['plan_sha256']
        if not rep.get('reached_target', True) and not a.allow_above_target:
            print(f"WARNING loader {k}: {rep['products']} products, target {rep['target_products']}", flush=True)
        comps[k] = dict(dir=str(d), products=rep['products'], toffoli=rep['toffoli'], qubits=rep['qubits'],
                        structure=rep.get('structure'), target_products=rep.get('target_products'),
                        kmb_sha256=rep['kmb_sha256'], kmx_sha256=rep['kmx_sha256'], plan_sha256=rep['plan_sha256'])
    ev['components'] = {str(k): v for k, v in comps.items()}

    # ---- 4. plans, compiler, rebuild.py, manifest
    (out / 'plans').mkdir()
    bman = json.loads((base / 'manifest.json').read_text())
    loaders = []
    for k in range(15):
        src = Path(comps[k]['dir']) / f'angle_k_{k}.json' if k in comps else base / f'plans/angle_k_{k}.json'
        plan = json.loads(src.read_text()); plan.pop('report', None)
        assert plan['k'] == k
        pc = plan.get('padding_completion')
        if pc is not None and pc['real_word_prefix_sha256'] != prefix:
            assert k not in comps, ('Replacement was compiled for different words', k)
            cols = slice(max(0, 5 * k - 5), 5 * k + 5)
            assert np.array_equal(W[:, cols], Wbase[:, cols]), ('Endpoint batches changed', k)
            pc['continuation_rebinding'] = {'source_real_word_prefix_sha256': pc['real_word_prefix_sha256'],
                                            'endpoint_batches_unchanged': True, 'invariant_helpers_unchanged': True,
                                            'literal_padding_unchanged': True}
            pc['real_word_prefix_sha256'] = prefix
        text = json.dumps(plan, indent=2) + '\n'
        if k not in comps and same_words:
            text = src.read_text()                       # literal copy when nothing had to be rebound
        (out / f'plans/angle_k_{k}.json').write_text(text)
        if k in comps:
            loaders.append({'k': k, 'sha256': comps[k]['kmb_sha256'], 'toffoli_per_call': comps[k]['toffoli']})
        else:
            b = bman['loaders'][k]
            assert b['sha256'] == sha(base / f'circuits/angle_k_{k}.kmb')
            loaders.append({'k': k, 'sha256': b['sha256'], 'toffoli_per_call': b['toffoli_per_call']})
    shutil.copytree(base / 'compiler', out / 'compiler', ignore=shutil.ignore_patterns('__pycache__'))
    shutil.copytree(base / 'verification', out / 'verification', ignore=shutil.ignore_patterns('__pycache__'))
    for f in ('rebuild.py', 'LICENSE', 'NOTICE'):
        if (base / f).exists():
            shutil.copy2(base / f, out / f)
    man = {'loaders': loaders, 'npz_sha256': sha(out / 'submission.npz'), 'real_word_prefix_sha256': prefix,
           'replaced_loaders': ks, 'changed_batches': changed, 'baseline_npz_sha256': sha(base / 'submission.npz'),
           'tree_edges_changed': False,
           'compiler_provenance': 'Original team portable compiler inherited from package D35; no public code or circuits.'}
    (out / 'manifest.json').write_text(json.dumps(man, indent=2) + '\n')

    # ---- 5. build (rebuild.py asserts every .kmb hash against manifest.json)
    r, sec = run(PY + ['rebuild.py', '--output', out / 'circuits', '--source-output', out / 'sources'], out, out / 'build.log')
    ev['build'] = dict(returncode=r.returncode, seconds=sec)
    assert r.returncode == 0, ('build failed', r.stderr[-1500:])
    for f in (out / 'sources').glob('*.plan.json'):
        f.unlink()                                       # emitter by-product, not part of the package
    ident = {}
    for k in range(15):
        mine = sha(out / f'circuits/angle_k_{k}.kmb')
        if k in comps:
            ident[str(k)] = dict(kind='replaced', kmb_equals_component=mine == comps[k]['kmb_sha256'],
                                 kmx_equals_component=sha(out / f'sources/angle_k_{k}.kmx') == comps[k]['kmx_sha256'])
        else:
            ident[str(k)] = dict(kind='unchanged', kmb_equals_base=mine == sha(base / f'circuits/angle_k_{k}.kmb'),
                                 kmx_equals_base=sha(out / f'sources/angle_k_{k}.kmx') == sha(base / f'sources/angle_k_{k}.kmx'))
    ev['loader_identity'] = ident
    ident_ok = all(all(v for kk, v in d.items() if kk != 'kind') for d in ident.values())

    # ---- 6. all-branch proof
    r, sec = run(PY + ['verification/prove_loader_branches.py', out / 'sources', out / 'submission.npz',
                       out / 'all_branch_proof.json'], out, out / 'proof.log')
    proof = json.loads((out / 'all_branch_proof.json').read_text()) if r.returncode == 0 else {}
    proof_ok = (r.returncode == 0 and proof.get('status') == 'PASS' and proof.get('circuits') == 15
                and len(proof.get('checks', [])) == 30 and proof.get('addresses') == 1220)
    ev['all_branch_proof'] = dict(returncode=r.returncode, seconds=sec, status=proof.get('status'),
                                  angles_toffoli_per_pass=proof.get('angles_toffoli_per_pass'), ok=proof_ok)

    # ---- 7. official verifier (unchanged verify.py)
    ev['official_verifier_sha256'] = sha(VERIFIERS / 'dfthcsos/verify.py')
    r, sec = run(PY + ['dfthcsos/verify.py', out / 'submission.npz', out / 'circuits', '--tree-edges', out / 'submission.npz'],
                 VERIFIERS, out / 'official_verify.log')
    try:
        ov = json.loads(r.stdout[r.stdout.index('{'):])
        (out / 'official_verify.json').write_text(json.dumps(ov, indent=2) + '\n')
    except Exception:
        ov = {'status': 'REJECTED_OR_PARSE_FAIL', 'stdout_tail': r.stdout[-800:], 'stderr_tail': r.stderr[-1500:]}
        (out / 'official_verify.json').write_text(json.dumps(ov, indent=2) + '\n')
    ev['official'] = dict(returncode=r.returncode, seconds=sec,
                          **{k: ov.get(k) for k in ('status', 'score', 'lambda_eff', 'toffoli_count', 'num_qubits', 'submission_sha256')},
                          metrics=ov.get('metrics'), angles_toffoli_per_pass=(ov.get('resources') or {}).get('angles_toffoli_per_pass'),
                          stderr_tail=None if ov.get('status') == 'PASS' else r.stderr[-1500:])
    official_ok = r.returncode == 0 and ov.get('status') == 'PASS'

    # ---- 8. Rust verifier
    stage = out / 'kme_stage'; stage.mkdir()
    for k in range(15):
        shutil.copy2(out / f'circuits/angle_k_{k}.kmb', stage)
    shutil.copy2(out / 'submission.npz', stage)
    r, sec = run([KME, 'dfthcsos', stage, '--threads', '1'], out, out / 'kme_verify.log')
    shutil.rmtree(stage)
    try:
        kv = json.loads(r.stdout[r.stdout.index('{'):r.stdout.rindex('}') + 1])
    except Exception:
        kv = {'status': 'REJECTED_OR_PARSE_FAIL', 'stdout_tail': r.stdout[-800:], 'stderr_tail': r.stderr[-800:]}
    (out / 'kme_verify.json').write_text(json.dumps(kv, indent=2) + '\n')
    kme_ok = r.returncode == 0 and kv.get('score') is not None and (not official_ok or (
        kv.get('toffoli_count') == ov.get('toffoli_count') and kv.get('num_qubits') == ov.get('num_qubits')
        and abs(kv['score'] - ov['score']) <= 1e-9 * abs(ov['score'])))
    ev['kme'] = dict(returncode=r.returncode, seconds=sec, score=kv.get('score'), status=kv.get('status'),
                     toffoli_count=kv.get('toffoli_count'), num_qubits=kv.get('num_qubits'),
                     agrees_with_official=bool(kme_ok and official_ok))

    # ---- 9. fresh byte-identical rebuild from a clean copy of the package inputs
    fresh = out / 'rebuild_check'
    fresh.mkdir()
    for f in ('submission.npz', 'rebuild.py', 'manifest.json'):
        shutil.copy2(out / f, fresh / f)
    shutil.copytree(out / 'plans', fresh / 'plans'); shutil.copytree(out / 'compiler', fresh / 'compiler')
    r, sec = run(PY + ['rebuild.py', '--output', fresh / 'rebuilt_circuits', '--source-output', fresh / 'rebuilt_sources'],
                 fresh, out / 'rebuild.log')
    rb = []
    if r.returncode == 0:
        for k in range(15):
            rb.append(dict(k=k, sha256=sha(fresh / f'rebuilt_circuits/angle_k_{k}.kmb'),
                           kmb_identical=sha(fresh / f'rebuilt_circuits/angle_k_{k}.kmb') == sha(out / f'circuits/angle_k_{k}.kmb'),
                           kmx_identical=sha(fresh / f'rebuilt_sources/angle_k_{k}.kmx') == sha(out / f'sources/angle_k_{k}.kmx'),
                           toffoli_per_call=loaders[k]['toffoli_per_call']))
    rebuild_ok = r.returncode == 0 and len(rb) == 15 and all(x['kmb_identical'] and x['kmx_identical'] for x in rb)
    (out / 'rebuild_verification.json').write_text(json.dumps(dict(status='PASS' if rebuild_ok else 'FAIL',
                                                   fresh_directory='rebuild_check (removed after the comparison)',
                                                   seconds=sec, loaders=rb), indent=2) + '\n')
    with open(out / 'rebuild.log', 'a') as f:
        f.write('\n--- comparison with the package (sha256 of .kmb and .kmx) ---\n' + json.dumps(rb, indent=1) + '\n'
                + ('ALL 15 BYTE-IDENTICAL\n' if rebuild_ok else 'REBUILD MISMATCH\n'))
    shutil.rmtree(fresh, ignore_errors=True)
    for d in out.rglob('__pycache__'):
        shutil.rmtree(d, ignore_errors=True)
    ev['rebuild'] = dict(returncode=r.returncode, seconds=sec, all_15_byte_identical=rebuild_ok)

    counts = [l['toffoli_per_call'] for l in loaders]
    ev.update(toffoli_per_loader=counts, angles_toffoli_per_pass=sum(counts),
              gates=dict(loader_identity=ident_ok, all_branch_proof=proof_ok, official_verify=official_ok,
                         rust_verifier=bool(kme_ok), byte_identical_rebuild=rebuild_ok),
              wall_seconds=round(time.time() - t0, 2))
    ev['status'] = 'PASS' if all(ev['gates'].values()) else 'FAIL'
    (out / 'verification_summary.json').write_text(json.dumps(ev, indent=2) + '\n')
    brief = {k: ev[k] for k in ('status', 'gates', 'changed_batches', 'requested_loaders', 'toffoli_per_loader',
                                'angles_toffoli_per_pass', 'wall_seconds')}
    brief['official'] = {k: ev['official'][k] for k in ('status', 'score', 'lambda_eff', 'toffoli_count', 'num_qubits')}
    brief['official_metrics'] = ev['official']['metrics']
    brief['official_error'] = ov.get('error')
    brief['kme_score'] = ev['kme']['score']
    brief['components'] = {k: {x: v[x] for x in ('products', 'toffoli', 'qubits', 'structure')} for k, v in ev['components'].items()}
    print(json.dumps(brief, indent=1))
    if ov.get('score') is not None:
        print('OFFICIAL_SCORE %.8f' % ov['score'])
    raise SystemExit(0 if ev['status'] == 'PASS' else 1)


if __name__ == '__main__':
    main()
