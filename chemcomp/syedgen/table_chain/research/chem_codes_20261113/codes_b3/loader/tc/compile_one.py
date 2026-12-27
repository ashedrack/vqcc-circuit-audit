# Copyright 2026 Syed Asad Ali. Apache-2.0.
# Credits: Syed Asad Ali with a team of AI agents (GPT-6 Astra Pro, Gemini 4 Argon, Fable 5.2, Mythos 5.2, Opus 5.5).
"""One loader for a new 8-bit word table: low basis (native engine) -> scheduled saturation beam ->
exact matching -> plan json -> .kmx -> exact all-branch proof (both directions) -> .kmb.

Reuses our own D35 machinery unchanged (copies in this folder): planner.py, minrank.py, lowbasis.py,
packed_rank.py, unforced_descent.py, the package compiler and prove_loader_branches.py, and the two native
basis engines coded_minrank.cpp / weak_s2_minrank.cpp. The structure is read from the table itself
(ranks of the 15 low coordinates of the loader's delta tensor over the 75 determined high slices):
  quad 29 / cubic 28  both batches fully coded (LSB + bit1 affine parity + bit2 quadratic parity)  -> 189
  quad 30 / cubic 29  LSB + bit1 parity in one S2 coset (weak S2, D35 loaders 4-6)                  -> 193
  quad 30 / cubic 30  LSB relations only (D35 loader 7)                                             -> 194
  anything else       generic rank-74 basis (minrank.find_basis_generic) + smart descent            -> about 212-218
usage: compile_one.py WORDS.npz K OUTDIR [target_products] [--seeds N] [--seed0 S] [--basis-seconds T]
       [--beam-seconds T] [--mode auto|two|weak|lsb|generic]
"""
import argparse, hashlib, json, os, random, subprocess, sys, time
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from planner import (BlockPlan, complete_words, cross_tensor, candidates, basis, drop_scores, physical_cuts,
                     solve_padding, padded_words, NDIM)
from transport_cuts import rref
from minrank import LIN, QUAD, CUB, slices, _rank
from lowbasis import inverse15, transform_target, to_physical
from packed_rank import rank_pairs
from unforced_descent import drop
from extract_matching import matching
from emit_plan import emit
from prove_loader_branches import prove_one

BIN = HERE.parent / 'bin'
PARTS = [[3 * i + j for j in range(3)] for i in range(5)]
MODES = {
    'two': dict(engine='weak_s2_minrank', pattern='2,1,1,1,0', cap=17, target=189,
                schedule=[0, 1, 2, 3, 1, 2, 3, 3, 0, 1], forced=lambda n, c: 6 * n + c,
                method='own native high-kernel attack for six affine and cubic bit2 code relations; '
                       'prescribed cubic intersections (2,1,1,1,0)'),
    'weak': dict(engine='weak_s2_minrank', pattern='2,0,0,1,2', cap=17, target=193,
                 schedule=[0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3, 1, 2, 0, 3], forced=lambda n, c: 5 * n + c,
                 method='own weak-S2 relative cross-parity code; constrained high-kernel attack with explicit '
                        'cubic intersections'),
    'lsb': dict(engine='coded_minrank', pattern=None, cap=15, target=194,
                schedule=[0, 1, 2, 3] * 4 + [0, 1], forced=lambda n, c: 5 * n,
                method='own bounded high-kernel MinRank attack with prescribed nonlinear intersections'),
}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_words(path):
    z = np.load(path, allow_pickle=False)
    key = 'angle_words' if 'angle_words' in z.files else 'words'
    W = np.asarray(z[key])
    assert W.shape == (1220, 75), W.shape
    assert W.min() >= 0 and W.max() <= 255
    return W.astype(np.uint8)


def coordinate_ranks(target):
    T = slices(target)
    return T, [len(basis(row[m] for row in T)) for m in range(15)]


def classify(ranks):
    """(mode, default target, listed). Unlisted but uniform coded patterns fall back to the nearest engine."""
    lin = {ranks[m] for m in LIN}; quad = {ranks[m] for m in QUAD}; cub = {ranks[m] for m in CUB}
    if lin == {35} and quad == {29} and cub == {28}: return 'two', 189, True
    if lin == {35} and quad == {30} and cub == {29}: return 'weak', 193, True
    if lin == {35} and quad == {30} and cub == {30}: return 'lsb', 194, True
    if lin == {35} and len(quad) == 1 and len(cub) == 1 and max(quad) <= 30 and max(cub) <= 30:
        rq, rc = max(quad), max(cub)
        if rc < rq:
            return ('two' if rq <= 29 else 'weak'), 194, False
        return 'lsb', 194, False
    return 'generic', 212, True


def native_basis(mode, T, seed, seconds, out):
    cfg = MODES[mode]
    packed = out / 'target.bin'
    np.asarray(T, dtype='<u8').tofile(packed)
    cmd = [str(BIN / cfg['engine']), str(packed), str(seed), str(seconds), str(cfg['cap'])]
    if cfg['pattern']:
        cmd.append(cfg['pattern'])
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=seconds + 30)
    (out / f'basis_{seed}.engine.log').write_text(r.stdout + ('\n--- stderr ---\n' + r.stderr if r.stderr else ''))
    recs = [json.loads(l) for l in r.stdout.splitlines() if l.startswith('{')]
    if not recs or recs[-1].get('status') != 'FOUND':
        return None
    return recs[-1]


def validate_basis(mode, target, rows):
    cfg = MODES[mode]
    assert _rank(rows) == 15
    linmask = sum(1 << m for m in LIN); cubmask = sum(1 << m for m in CUB)
    nonlinear = [3 - _rank([r & linmask for r in rows[3 * b:3 * b + 3]]) for b in range(5)]
    cubic = [3 - _rank([r & (32767 ^ cubmask) for r in rows[3 * b:3 * b + 3]]) for b in range(5)]
    B = inverse15(rows)
    bp = BlockPlan(transform_target(target, B), PARTS, [], per_coord=True, hmax=76)
    full, forced = list(map(len, bp.full)), list(map(len, bp.F))
    assert nonlinear == [2, 2, 2, 2, 3], nonlinear
    assert min(full) >= 31, full
    expect = [cfg['forced'](n, c) for n, c in zip(nonlinear, cubic)]
    info = dict(B=B, full_dimensions=full, forced_dimensions=forced, nonlinear_intersections=nonlinear,
                cubic_intersections=cubic, forced_as_expected=(forced == expect))
    return bp, info


def beam_search(bp, rows, target, schedule, seed, width, ncand, seconds, max_products, log):
    """coded_beam.py's scheduled saturation beam (same proposal rule and scores); the schedule is repeated
    cyclically over blocks 0-3 after its end, until a perfect pairing with exact padding or max_products."""
    rng = random.Random(seed)
    start = time.time()

    def evaluate(R):
        cuts = [bp.F[i] + R[i] for i in range(5)]
        pairs, _ = candidates({'parts': PARTS, 'cuts': cuts}, cuts)
        span = len(basis(v for p in pairs for v in p[:2]))
        return rank_pairs(pairs, rng), span, len(pairs)

    def canon(R):
        return tuple(tuple(rref(bp.F[i] + R[i], 105)) for i in range(5))

    def perfect(states, dimension):
        for metrics, R, path in states:
            if metrics[0] != dimension:
                continue
            cuts = [bp.F[i] + R[i] for i in range(5)]
            padding = solve_padding(physical_cuts(PARTS, cuts, Binv=rows), target[76])
            if padding is not None:
                return dict(cuts=cuts, R=R, path=path, metrics=list(metrics), padding_F=padding,
                            products=dimension // 2)
        return None

    R = [list(q) for q in bp.Q]
    beam = [(evaluate(R), R, [])]
    dimension = NDIM - sum(len(bp.F[i]) + len(R[i]) for i in range(5))
    print('START', beam[0][0], 'full', list(map(len, bp.full)), 'forced', list(map(len, bp.F)),
          'dimension', dimension, file=log, flush=True)
    if dimension % 2 == 0:
        hit = perfect(beam, dimension)
        if hit:
            return hit, time.time() - start
    step = 0
    while True:
        block = schedule[step] if step < len(schedule) else [0, 1, 2, 3][(step - len(schedule)) % 4]
        if not any(len(s[1][block]) for s in beam):
            block = max(range(5), key=lambda b: len(beam[0][1][b]))
        step += 1
        if (dimension + 1 + (dimension + 1) % 2) // 2 > max_products:
            print('GIVE_UP above max products', max_products, file=log, flush=True)
            return None, time.time() - start
        options, seen = [], set()
        for _, R, path in beam:
            if time.time() - start > seconds:
                print('TIME_LIMIT', step, time.time() - start, file=log, flush=True)
                return None, time.time() - start
            if not R[block]:
                continue
            assert len(R[block]) <= 22, 'bounded dense proxy allocation guard'
            score = drop_scores(bp, R, block)
            maxscore = int(score.max())
            order = np.arange(1, len(score), dtype=np.int32)
            rng.shuffle(order)
            order = order[np.argsort(-score[order], kind='stable')]
            directions = list(map(int, order[:ncand]))
            pool = np.flatnonzero(score >= maxscore - 2)
            directions += [int(pool[i]) for i in rng.sample(range(len(pool)), min(4, len(pool)))]
            for y in dict.fromkeys(directions):
                if y == 0:
                    continue
                changed = [list(c) for c in R]
                changed[block] = drop(R[block], y)
                key = canon(changed)
                if key in seen:
                    continue
                seen.add(key)
                options.append((evaluate(changed), changed, path + [(block, y, int(score[y]))]))
        rng.shuffle(options)
        options.sort(key=lambda s: (s[0][0], s[0][1]), reverse=True)
        beam = options[:width]
        dimension = NDIM - sum(len(bp.F[i]) + len(beam[0][1][i]) for i in range(5))
        print(json.dumps({'step': step, 'block': block, 'dimension': dimension, 'best': beam[0][0],
                          'evaluated': len(options), 'seconds': round(time.time() - start, 2)}), file=log, flush=True)
        if dimension % 2 == 0:
            hit = perfect(beam, dimension)
            if hit:
                hit['schedule_used'] = [p[0] for p in hit['path']]
                print('PERFECT', dimension // 2, file=log, flush=True)
                return hit, time.time() - start


def generic_plan(target, seed, seconds, log):
    """Fallback for tables with no recognised code (e.g. loader 3: batch 2 uncoded): rank-74 generic basis and
    the planner's smart descent (last night's r74 route). Returns (rows, B, hit) or None."""
    from minrank import find_basis_generic
    from planner import descend_smart
    rng = random.Random(seed)
    T = slices(target)
    found = find_basis_generic(T, rng, time_limit=seconds / 2)
    rows = found[0] if isinstance(found, tuple) else found
    if rows is None:
        return None
    B = inverse15(rows)
    bp = BlockPlan(transform_target(target, B), PARTS, [], per_coord=True, hmax=76)
    res = descend_smart(bp, seed=seed, time_limit=seconds / 2, verbose=False)
    return rows, B, bp, res


def emit_and_prove(W, k, rows, B, hit, method, extra, out):
    pairs, certificate = matching({'k': k, 'parts': PARTS, 'cuts': hit['cuts']})
    products = [{'l1': int(to_physical(p[2], B)), 'l2': int(to_physical(p[3], B)), 'out': int(p[4])} for p in pairs]
    prefix = hashlib.sha256(W.tobytes()).hexdigest()
    details = dict(certificate, method=method + '; scheduled saturation beam; original matching and exact padding',
                   low_basis_dual_rows=rows, sum_cuts=sum(map(len, hit['cuts'])), **extra)
    Wpad = padded_words(W, k, hit['padding_F'])
    state = {'k': k, 'explicit_products': products, 'explicit_certificate': details,
             'padding_completion': {'version': 1, 'first_unused_address': 1220, 'word_width': 75,
                                    'words': Wpad[1220:].astype(int).tolist(), 'real_word_prefix_sha256': prefix}}
    plan = out / f'angle_k_{k}.json'
    plan.write_text(json.dumps(state, indent=1) + '\n')
    source = out / f'angle_k_{k}.kmx'
    report = emit(state, complete_words(W), source)
    assert report['product_count'] == len(pairs)
    proofs = [prove_one(source, W.astype(np.int64), k, reverse) for reverse in (False, True)]
    import kickmix as km
    circuit = km.Circuit.from_file(str(source))
    binary = out / f'angle_k_{k}.kmb'
    circuit.to_file(str(binary), format='kmb')
    assert circuit.operation_statistics().num_toffoli_like == report['toffoli_count']
    assert report['num_qubits'] <= 128, report['num_qubits']
    return report, proofs, dict(plan_sha256=sha(plan), kmx_sha256=sha(source), kmb_sha256=sha(binary))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('words', type=Path); ap.add_argument('k', type=int); ap.add_argument('out', type=Path)
    ap.add_argument('target', type=int, nargs='?')
    ap.add_argument('--seeds', type=int, default=8)
    ap.add_argument('--seed0', type=int, default=None)
    ap.add_argument('--basis-seconds', type=float, default=120)
    ap.add_argument('--beam-seconds', type=float, default=600)
    ap.add_argument('--width', type=int, default=4)
    ap.add_argument('--candidates', type=int, default=8)
    ap.add_argument('--slack', type=int, default=3, help='accept up to target+slack products when no seed reaches the target')
    ap.add_argument('--mode', default='auto')
    ap.add_argument('--cut-offset', type=int, default=5)
    args = ap.parse_args()
    t0 = time.time()
    k = args.k
    assert 1 <= k <= 14, 'loader 0 is a separate windowed plan'
    out = args.out; out.mkdir(parents=True, exist_ok=True)
    W = load_words(args.words)
    target = cross_tensor(complete_words(W), k)
    T, ranks = coordinate_ranks(target)
    mode, default_goal, listed = classify(ranks)
    if args.mode != 'auto':
        mode, default_goal, listed = args.mode, MODES[args.mode]['target'], True
    if not listed:
        print('UNLISTED structure: using the', mode, 'engine, forced cuts taken from the table; target', default_goal, flush=True)
    log = open(out / f'k{k}_search.log', 'a')
    print('### compile_one', time.strftime('%Y-%m-%d %H:%M:%S'), 'k', k, 'mode', mode, 'ranks', ranks, file=log, flush=True)
    print(f'k={k} structure={mode} coordinate_ranks={ranks}', flush=True)
    if mode == 'generic':
        print('GENERIC table: use compile_generic.py (rank-74 route); no native coded recipe applies', flush=True)
        raise SystemExit(4)
    cfg = MODES[mode]
    goal = args.target or default_goal
    seed0 = args.seed0 if args.seed0 is not None else 41000 + 1000 * k
    best = None
    attempts = []
    for i in range(args.seeds):
        bseed, cseed = seed0 + 10 * i, seed0 + 10 * i + args.cut_offset
        ta = time.time()
        found = native_basis(mode, T, bseed, args.basis_seconds, out)
        if found is None:
            attempts.append(dict(basis_seed=bseed, status='NO_BASIS', seconds=round(time.time() - ta, 2)))
            print('seed', bseed, 'NO_BASIS', flush=True); continue
        rows = found['rows']
        bp, info = validate_basis(mode, target, rows)
        tb = time.time()
        limit = goal + args.slack if best is None else best['hit']['products'] - 1
        if limit < goal:
            break
        print('BEAM basis_seed', bseed, 'cut_seed', cseed, 'forced', info['forced_dimensions'],
              'as_expected', info['forced_as_expected'], file=log, flush=True)
        hit, beam_seconds = beam_search(bp, rows, target, cfg['schedule'], cseed, args.width, args.candidates,
                                        args.beam_seconds, limit, log)
        rec = dict(basis_seed=bseed, cut_seed=cseed, basis_seconds=found.get('seconds'),
                   basis_wall=round(tb - ta, 2), beam_seconds=round(beam_seconds, 2),
                   forced=info['forced_dimensions'], products=hit['products'] if hit else None)
        attempts.append(rec)
        print('attempt', json.dumps(rec), flush=True)
        if hit and (best is None or hit['products'] < best['hit']['products']):
            best = dict(hit=hit, rows=rows, info=info, basis_seed=bseed, cut_seed=cseed, basis_engine=found)
        if best and best['hit']['products'] <= goal:
            break
    if best is None:
        (out / f'angle_k_{k}.report.json').write_text(json.dumps(dict(k=k, status='FAILED', mode=mode,
                                                      ranks=ranks, attempts=attempts), indent=1) + '\n')
        print('FAILED: no perfect pairing found', flush=True)
        raise SystemExit(3)
    hit, info = best['hit'], best['info']
    extra = dict(nonlinear_intersections=info['nonlinear_intersections'],
                 search=dict(basis_seed=best['basis_seed'], cut_seed=best['cut_seed'],
                             schedule=hit.get('schedule_used'), path=hit['path'],
                             word_prefix_sha256=hashlib.sha256(W.tobytes()).hexdigest(),
                             kernel_cap=cfg['cap'], engine=cfg['engine'],
                             method='own fresh rank74 coded basis; prescribed cut drops from saturation with nonlinear block retained'))
    if cfg['pattern']:
        extra['cubic_intersections'] = info['cubic_intersections']
    te = time.time()
    report, proofs, hashes = emit_and_prove(W, k, best['rows'], info['B'], hit, cfg['method'], extra, out)
    high = report.get('high_cache', report['toffoli_count'] - report['product_count'] - 6)
    result = dict(k=k, status='PASS', structure=mode, coordinate_ranks=ranks, target_products=goal,
                  products=report['product_count'], toffoli=report['toffoli_count'], qubits=report['num_qubits'],
                  high_cache=high, reached_target=report['product_count'] <= goal,
                  proofs=proofs, attempts=attempts, emit_and_proof_seconds=round(time.time() - te, 2),
                  wall_seconds=round(time.time() - t0, 2), words_file=str(args.words),
                  words_file_sha256=sha(args.words), word_table_sha256=hashlib.sha256(W.tobytes()).hexdigest(),
                  batch_sha256={str(b): hashlib.sha256(W[:, 5 * b:5 * b + 5].tobytes()).hexdigest() for b in (k - 1, k)},
                  report=report, **hashes)
    (out / f'angle_k_{k}.report.json').write_text(json.dumps(result, indent=1) + '\n')
    (out / f'angle_k_{k}.proof.json').write_text(json.dumps(proofs, indent=1) + '\n')
    print(f"RESULT k={k} structure={mode} products={result['products']} toffoli={result['toffoli']} "
          f"qubits={result['qubits']} target={goal} reached={result['reached_target']} "
          f"proof_both_directions=PASS wall={result['wall_seconds']}s", flush=True)


if __name__ == '__main__':
    main()
