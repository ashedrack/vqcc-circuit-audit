# Copyright 2026 Syed Asad Ali. Apache-2.0.
# Credits: Syed Asad Ali with a team of AI agents (GPT-6 Astra Pro, Gemini 4 Argon, Fable 5.2, Mythos 5.2, Opus 5.5).
"""Generic (uncoded) loader, e.g. loader 3 = batch 2 (no code) ^ batch 3: our prefix route.

Low basis (rows kept from an earlier plan of the same loader with --rows-from, and/or fresh ones from the native
prefix_minrank engine with a minimum number of rich projection planes), projection-kernel cuts retained,
fixed-quota sparse descent from saturation (prefix_shape_descent / checkpoint_words_quota policy), exact matching,
plan json, .kmx, both-direction all-branch proof, .kmb. D35's loaders 1-3 are 212 products (287 Toffolis).
usage: compile_generic.py WORDS.npz K OUTDIR [target_products=212] [--seeds N] [--seed0 S] [--rows-from PLAN.json]
       [--min-planes 1] [--basis-seconds 120] [--descent-seconds 300] [--slack 6]
"""
import argparse, hashlib, json, random, subprocess, sys, time
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import prefix_shape_descent as psd
from planner import basis, cross_tensor, complete_words
from minrank import slices, _rank
from compile_one import load_words, emit_and_prove, sha, coordinate_ranks

BIN = HERE.parent / 'bin'
PARTS = psd.PARTS
NDIM = psd.NDIM


def engine_rows(T, seed, seconds, min_planes, out, engine='f7'):
    """f7: native_pairplanes_f7 (every block rank 75 with projection-kernel span >= 7; about 5 minutes);
    minrank: prefix_minrank (rank-74 blocks, poor kernels; seconds)."""
    packed = out / 'target.bin'
    np.asarray(T, dtype='<u8').tofile(packed)
    if engine == 'f7':
        empty = out / 'empty_rows.txt'; empty.write_text('')
        cmd = [str(BIN / 'native_pairplanes_f7'), str(packed), str(seed), str(seconds), '7', '7', str(empty)]
    else:
        cmd = [str(BIN / 'prefix_minrank'), str(packed), str(seed), str(seconds), '32767', str(min_planes)]
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=seconds + 30)
    (out / f'basis_{seed}.engine.log').write_text(r.stdout + ('\n--- stderr ---\n' + r.stderr if r.stderr else ''))
    recs = [json.loads(l) for l in r.stdout.splitlines() if l.startswith('{')]
    if not recs or recs[-1].get('status') != 'FOUND':
        return None
    return recs[-1]['rows']


def quotas_for(bp, info, products):
    total = NDIM - 2 * products
    lo = [len(f) for f in bp.F]; hi = [len(f) for f in bp.full]
    q = [max(lo[i], total // 5) for i in range(5)]
    order = sorted(range(5), key=lambda i: -info[i]['retained_kernel_span'])
    j = 0
    while sum(q) < total:
        i = order[j % 5]; j += 1
        if q[i] < hi[i]: q[i] += 1
    while sum(q) > total:
        i = max((i for i in range(5) if q[i] > lo[i]), key=lambda i: q[i] - lo[i], default=None)
        if i is None: return None
        q[i] -= 1
    return q if all(lo[i] <= q[i] <= hi[i] for i in range(5)) else None


def quota_descent(bp, target, rows, quotas, products, seed, seconds, per_block, log, climb_seconds=240, climb_gap=6):
    rng = random.Random(seed)
    t0 = time.time()

    def evaluate(R, paired=True):
        cuts = [bp.F[i] + R[i] for i in range(5)]
        pairs, _ = psd.candidates(dict(parts=PARTS, cuts=cuts), cuts)
        dim = NDIM - sum(map(len, cuts))
        sp = len(basis(v for pair in pairs for v in pair[:2]))
        rk = psd.rank_pairs(pairs, rng) if paired else -1
        return dim, sp, rk

    R = [list(v) for v in bp.Q]
    d, span, rank = evaluate(R)
    steps = 0
    while time.time() - t0 < seconds:
        cuts = [bp.F[i] + R[i] for i in range(5)]
        if d % 2 == 0 and rank == d and d // 2 <= products:
            padding = psd.solve_padding(psd.physical_cuts(PARTS, cuts, Binv=rows), target[76])
            if padding is not None:
                print('PERFECT', d // 2, 'steps', steps, round(time.time() - t0, 1), file=log, flush=True)
                return dict(cuts=cuts, padding_F=padding, products=d // 2, steps=steps,
                            shape=list(map(len, cuts))), time.time() - t0
        pool = []
        for block in range(5):
            if len(cuts[block]) > quotas[block]:
                pool.extend((score, block, y) for score, y in psd.top_sparse_drops(bp, R, block, per_block, rng))
        if not pool:
            print('QUOTAS_REACHED_NO_PAIRING', d, span, rank, file=log, flush=True)
            if d % 2 or d - rank > climb_gap:
                return None, time.time() - t0
            # fixed-count repair (planner.rank_climb idea): swap one non-forced cut for another annihilator of the
            # same block, keep the swap when the sampled pairing rank does not fall
            tc = time.time(); it = 0
            while time.time() - tc < climb_seconds:
                it += 1
                i = rng.randrange(5)
                if not R[i] or len(bp.F[i]) + len(R[i]) >= len(bp.full[i]):
                    continue
                trial = [list(v) for v in R]
                trial[i] = psd.drop(R[i], rng.getrandbits(len(R[i])) or 1)
                cb = basis(bp.F[i] + trial[i]); q = 0
                for _ in range(20):
                    q = 0
                    for v in bp.Q[i]:
                        if rng.getrandbits(1): q ^= v
                    if q and psd.reduce(q, cb): break
                if not q or not psd.reduce(q, cb):
                    continue
                trial[i].append(q)
                _, sn, rn = evaluate(trial)
                if rn >= rank:
                    if rn > rank:
                        print('CLIMB it', it, 'rank', rn, 'of', d, 'span', sn, round(time.time() - tc, 1), file=log, flush=True)
                    R, rank, span = trial, rn, sn
                    if rank == d:
                        cuts = [bp.F[j] + R[j] for j in range(5)]
                        padding = psd.solve_padding(psd.physical_cuts(PARTS, cuts, Binv=rows), target[76])
                        if padding is not None:
                            print('PERFECT_AFTER_CLIMB', d // 2, 'swaps tried', it, round(time.time() - t0, 1), file=log, flush=True)
                            return dict(cuts=cuts, padding_F=padding, products=d // 2, steps=steps, climb_tries=it,
                                        shape=list(map(len, cuts))), time.time() - t0
            print('CLIMB_TIME_LIMIT rank', rank, 'of', d, 'tries', it, file=log, flush=True)
            return None, time.time() - t0
        trials = []
        for score, block, y in pool:
            trial = [list(v) for v in R]; trial[block] = psd.drop(R[block], y)
            dn, sn, _ = evaluate(trial, False)
            trials.append((sn, score, block, y, trial, dn))
        trials.sort(key=lambda t: (t[0], t[1]), reverse=True)
        best = None
        for sn, score, block, y, trial, dn in trials[:max(5, per_block * 2)]:
            _, _, rn = evaluate(trial)
            key = (rn, sn, score)
            if best is None or key > best[0]: best = (key, trial, dn, sn, rn)
        _, R, d, span, rank = best; steps += 1
        print(json.dumps(dict(step=steps, dimension=d, span=span, rank=rank,
                              shape=[len(bp.F[i]) + len(R[i]) for i in range(5)],
                              seconds=round(time.time() - t0, 1))), file=log, flush=True)
    print('TIME_LIMIT', d, span, rank, file=log, flush=True)
    return None, time.time() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('words', type=Path); ap.add_argument('k', type=int); ap.add_argument('out', type=Path)
    ap.add_argument('target', type=int, nargs='?', default=212)
    ap.add_argument('--seeds', type=int, default=2)
    ap.add_argument('--seed0', type=int, default=None)
    ap.add_argument('--rows-from', type=Path, help='plan json whose low_basis_dual_rows are tried first')
    ap.add_argument('--min-planes', type=int, default=1)
    ap.add_argument('--basis-seconds', type=float, default=900)
    ap.add_argument('--basis-engine', default='f7')
    ap.add_argument('--rows', help='comma separated low basis rows tried first')
    ap.add_argument('--descent-seeds', type=int, default=10)
    ap.add_argument('--descent-seconds', type=float, default=300)
    ap.add_argument('--per-block', type=int, default=5)
    ap.add_argument('--climb-seconds', type=float, default=0)
    ap.add_argument('--climb-gap', type=int, default=6)
    ap.add_argument('--slack', type=int, default=2)
    ap.add_argument('--cut-offset', type=int, default=5)   # accepted for symmetry with compile_one.py
    ap.add_argument('--mode', default='generic')
    a = ap.parse_args()
    t0 = time.time(); k = a.k
    assert 1 <= k <= 14
    out = a.out; out.mkdir(parents=True, exist_ok=True)
    W = load_words(a.words)
    target = cross_tensor(complete_words(W), k)
    T, ranks = coordinate_ranks(target)
    log = open(out / f'k{k}_search.log', 'a')
    print('### compile_generic', time.strftime('%Y-%m-%d %H:%M:%S'), 'k', k, 'ranks', ranks, file=log, flush=True)
    print(f'k={k} structure=generic coordinate_ranks={ranks}', flush=True)
    seed0 = a.seed0 if a.seed0 is not None else 61000 + 1000 * k
    sources = []
    if a.rows_from:
        sources.append(('plan:' + a.rows_from.name, json.loads(a.rows_from.read_text())['explicit_certificate']['low_basis_dual_rows']))
    if a.rows:
        sources.append(('rows', [int(x) for x in a.rows.split(',')]))
    for i in range(a.seeds):
        sources.append((seed0 + 10 * i, None))
    best = None; attempts = []
    for goal in range(a.target, a.target + a.slack + 1):
        if best: break
        for name, rows in sources:
            ta = time.time()
            if rows is None:
                rows = engine_rows(T, name, a.basis_seconds, a.min_planes, out, a.basis_engine)
                print('basis', name, 'engine', a.basis_engine, 'seconds', round(time.time() - ta, 1), 'found', rows is not None, flush=True)
                if rows is None:
                    attempts.append(dict(basis=name, status='NO_BASIS')); continue
                sources[[s[0] for s in sources].index(name)] = (name, rows)
            assert _rank(rows) == 15
            bp, _, rows_, B, info = psd.setup(W, dict(rows=rows), k, True)
            q = quotas_for(bp, info, goal)
            if q is None:
                attempts.append(dict(basis=name, goal=goal, status='NO_QUOTAS')); continue
            for j in range(a.descent_seeds):
                cseed = (name if isinstance(name, int) else seed0 - 1) + a.cut_offset + 7 * (goal - a.target) + 101 * j
                td = time.time()
                print('DESCENT basis', name, 'goal', goal, 'quotas', q, 'cut_seed', cseed, 'kernel spans',
                      [x['retained_kernel_span'] for x in info], 'ranks', [x['rank'] for x in info], file=log, flush=True)
                hit, sec = quota_descent(bp, target, rows_, q, goal, cseed, a.descent_seconds, a.per_block, log, a.climb_seconds, a.climb_gap)
                rec = dict(basis=name, goal=goal, quotas=q, cut_seed=cseed, block_ranks=[x['rank'] for x in info],
                           kernel_spans=[x['retained_kernel_span'] for x in info],
                           seconds=round(time.time() - td, 1), products=hit['products'] if hit else None)
                attempts.append(rec); print('attempt', json.dumps(rec), flush=True)
                if hit:
                    best = dict(hit=hit, rows=rows_, B=B, info=info, name=name, cseed=cseed, quotas=q); break
            if best: break
    if best is None:
        (out / f'angle_k_{k}.report.json').write_text(json.dumps(dict(k=k, status='FAILED', mode='generic', ranks=ranks,
                                                      attempts=attempts), indent=1) + '\n')
        print('FAILED: no perfect pairing found', flush=True); raise SystemExit(3)
    hit = best['hit']
    extra = dict(actual_block_info=best['info'],
                 search=dict(basis=str(best['name']), cut_seed=best['cseed'], quotas=best['quotas'], steps=hit['steps'],
                             shape=hit['shape'], word_prefix_sha256=hashlib.sha256(W.tobytes()).hexdigest(),
                             policy='original quota-only deletion policy from full saturation'))
    method = ('own low-basis construction with actual block ranks ' + str([x['rank'] for x in best['info']]) +
              '; retained projection-kernel cuts, physical basis conversion')
    te = time.time()
    report, proofs, hashes = emit_and_prove(W, k, best['rows'], best['B'], hit, method, extra, out)
    result = dict(k=k, status='PASS', structure='generic', coordinate_ranks=ranks, target_products=a.target,
                  products=report['product_count'], toffoli=report['toffoli_count'], qubits=report['num_qubits'],
                  high_cache=report.get('high_cache'), reached_target=report['product_count'] <= a.target,
                  proofs=proofs, attempts=attempts, emit_and_proof_seconds=round(time.time() - te, 2),
                  wall_seconds=round(time.time() - t0, 2), words_file=str(a.words), words_file_sha256=sha(a.words),
                  word_table_sha256=hashlib.sha256(W.tobytes()).hexdigest(),
                  batch_sha256={str(b): hashlib.sha256(W[:, 5 * b:5 * b + 5].tobytes()).hexdigest() for b in (k - 1, k)},
                  report=report, **hashes)
    (out / f'angle_k_{k}.report.json').write_text(json.dumps(result, indent=1) + '\n')
    (out / f'angle_k_{k}.proof.json').write_text(json.dumps(proofs, indent=1) + '\n')
    print(f"RESULT k={k} structure=generic products={result['products']} toffoli={result['toffoli']} "
          f"qubits={result['qubits']} target={a.target} reached={result['reached_target']} "
          f"proof_both_directions=PASS wall={result['wall_seconds']}s", flush=True)


if __name__ == '__main__':
    main()
