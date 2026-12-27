# Copyright 2026 Syed Asad Ali. Apache-2.0.
# Credits: Syed Asad Ali with a team of AI agents (GPT-6 Astra Pro, Gemini 4 Argon, Fable 5.2, Mythos 5.2, Opus 5.5).
"""One coded loader K with a 68-AND high cache on the plane ALPHA (codes_b3).

compile_one.py's coded route (own native low basis -> scheduled saturation beam -> exact matching) with three
changes taken from our D35 k8 constructor: (1) the free h=76 padding slice is the unique alpha-compatible one
(a linear combination of the determined slices h1..h75, so every cut stays valid); (2) the 68-AND cache plan for
ALPHA comes from codes_b3/scripts/cacheplan.py (own planner, independently re-checked by the emitter);
(3) the combined pure-high polarisation correction is closed exactly by sector output-basis changes
(sector_output_basis.close_correction), several matching orders per cut set. Emission by the unchanged package
emitter (high_subspace_emitter via emit_plan), exact all-branch proof in both directions, .kmb.
usage: compile_cache.py WORDS.npz K OUTDIR ALPHA [--seeds N] [--matching-trials M] [--seed0 S]
exit 0 PASS, 5 words not obstruction-free for ALPHA, 3 no closed component found.
"""
import argparse, hashlib, json, random, sys, time
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / 'scripts'))
import compile_one as C1
from planner import complete_words, cross_tensor, padded_words, physical_cuts, basis
from lowbasis import to_physical
from transport_cuts import coordinate_basis, coordinates
from parity_recover import outer
import extract_matching
from emit_plan import emit
from prove_loader_branches import prove_one
from sector_output_basis import close_correction, truth_from_anf, omega
from cachelib import lowanf4, cross_vectors, base_constraints, par, HIGH_MON
from cacheplan import plan_cache, check_plan


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def attached_coefficients(specs, target):
    columns = []
    for p in specs:
        assert p['l1'] and p['l2']
        columns.extend([outer(p['l1'], p['out']), outer(p['l2'], p['out'])])
    assert len(basis(columns)) == len(columns)
    co = coordinate_basis(columns)
    high = [0] * len(columns)
    for h in range(1, 77):
        value = coordinates(int(target[h]), co)
        while value:
            low = value & -value
            high[low.bit_length() - 1] |= 1 << h
            value ^= low
    return [dict(p, h2=high[2 * i], h1=high[2 * i + 1]) for i, p in enumerate(specs)], columns


def pure_high_syndrome(WP, k, alpha):
    D = WP[::16, 5 * k - 5:5 * k] ^ WP[::16, 5 * k:5 * k + 5]
    packed = sum((D[:, j].astype(np.uint64) & np.uint64(127)) << np.uint64(7 * j) for j in range(5))
    value = 0
    for h in range(77):
        if alpha >> h & 1:
            value ^= int(packed[h])
    return value


def reordered_matching(state, seed, order_seed):
    original = extract_matching.candidates
    if order_seed is None:
        return extract_matching.matching(state, seed=seed)

    def reordered(s, cuts=None):
        pairs, histogram = original(s, cuts)
        groups = {}
        for p in pairs:
            key = tuple(sorted([int(p[2]), int(p[3]), int(p[2]) ^ int(p[3])]))
            groups.setdefault(key, []).append(p)
        rng = random.Random(order_seed)
        keys = list(groups)
        rng.shuffle(keys)
        result = []
        for key in keys:
            group = list(groups[key]); rng.shuffle(group); result.extend(group)
        return result, histogram
    extract_matching.candidates = reordered
    try:
        return extract_matching.matching(state, seed=seed)
    finally:
        extract_matching.candidates = original


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('words', type=Path); ap.add_argument('k', type=int); ap.add_argument('out', type=Path)
    ap.add_argument('alpha', type=int)
    ap.add_argument('--seeds', type=int, default=8)
    ap.add_argument('--seed0', type=int, default=None)
    ap.add_argument('--matching-trials', type=int, default=12)
    ap.add_argument('--basis-seconds', type=float, default=120)
    ap.add_argument('--beam-seconds', type=float, default=600)
    ap.add_argument('--width', type=int, default=4)
    ap.add_argument('--candidates', type=int, default=8)
    ap.add_argument('--max-products', type=int, default=189)
    ap.add_argument('--generic', action='store_true', help='uncoded loader (1-3): compile_generic route, 212 products')
    ap.add_argument('--target', type=int, default=212)
    ap.add_argument('--rows-from', type=Path, help='generic: plan json whose low_basis_dual_rows are tried first')
    ap.add_argument('--descent-seeds', type=int, default=6)
    ap.add_argument('--descent-seconds', type=float, default=300)
    ap.add_argument('--climb-seconds', type=float, default=0)
    ap.add_argument('--climb-gap', type=int, default=6)
    a = ap.parse_args()
    t0 = time.time(); k, alpha = a.k, a.alpha
    out = a.out; out.mkdir(parents=True, exist_ok=True)
    W = C1.load_words(a.words)
    # ---- cache-plane conditions on the words
    vec = cross_vectors(lowanf4(W, k)); base = base_constraints(W)
    bad = [i for i, v in enumerate(vec) if par(v & alpha)] + [f'base{i}' for i, v in enumerate(base) if par(v & alpha)]
    if bad or not alpha >> 76 & 1:
        print('NOT OBSTRUCTION-FREE', bad, flush=True); raise SystemExit(5)
    beta = [par(alpha & HIGH_MON[m]) for m in range(77)]
    assert beta[0] == 0 and all(beta[1 << b] == 0 for b in range(7)) and beta[76] == 1
    target0 = cross_tensor(complete_words(W), k)
    desired = 0
    for h in range(1, 76):
        if beta[h]:
            desired ^= int(target0[h])
    F = desired ^ int(target0[76])
    assert F & ((1 << 105) - 1) == 0, 'fixed lows 1-3 violate the plane'
    WP = padded_words(W, k, F)
    target = cross_tensor(WP, k)
    assert all(int(target[h]) == int(target0[h]) for h in range(76))
    resid = 0
    for h in range(1, 77):
        if beta[h]:
            resid ^= int(target[h])
    assert resid == 0
    cache = plan_cache(alpha)
    assert cache is not None and check_plan(cache)
    pure = pure_high_syndrome(WP, k, alpha)
    # ---- coded route with the forced alpha padding
    T, ranks = C1.coordinate_ranks(target0)
    padfun = lambda pc, D: (F if all(((int(D) ^ F) & c).bit_count() % 2 == 0 for c in pc) else None)
    log = open(out / f'k{k}_search.log', 'a')
    print('### compile_cache', time.strftime('%Y-%m-%d %H:%M:%S'), 'k', k, 'alpha', alpha, 'ranks', ranks,
          'generic', a.generic, file=log, flush=True)
    seed0 = a.seed0 if a.seed0 is not None else 61000 + 1000 * k
    attempts, winner = [], None
    if a.generic:
        import compile_generic as CG
        import prefix_shape_descent as psd
        psd.solve_padding = padfun
        mode, goal = 'generic', a.target
        method = 'own low-basis construction (native F7 engine), retained projection-kernel cuts, quota descent'

        def hits():
            sources = []
            if a.rows_from:
                sources.append(('plan', json.loads(a.rows_from.read_text())['explicit_certificate']['low_basis_dual_rows']))
            sources += [(seed0 + 10 * i, None) for i in range(a.seeds)]
            for name, rows0 in sources:
                if rows0 is None:
                    rows0 = CG.engine_rows(T, name, a.basis_seconds, 1, out, 'f7')
                print('basis', name, 'found', rows0 is not None, flush=True)
                if rows0 is None:
                    attempts.append(dict(basis_seed=name, status='NO_BASIS')); continue
                bp, _, rows_, B, info = psd.setup(W, dict(rows=rows0), k, True)
                q = CG.quotas_for(bp, info, goal)
                if q is None:
                    attempts.append(dict(basis_seed=name, status='NO_QUOTAS')); continue
                for j in range(a.descent_seeds):
                    cseed = (name if isinstance(name, int) else seed0 - 1) + 5 + 101 * j
                    hit, sec = CG.quota_descent(bp, target0, rows_, q, goal, cseed, a.descent_seconds, 5, log, a.climb_seconds, a.climb_gap)
                    rec = dict(basis_seed=name, cut_seed=cseed, quotas=q, products=hit['products'] if hit else None,
                               seconds=round(sec, 1), closures=[])
                    attempts.append(rec)
                    print('descent', name, cseed, 'products', rec['products'], flush=True)
                    if hit:
                        yield hit, rows_, B, rec, name, cseed
    else:
        mode, goal, listed = C1.classify(ranks)
        assert mode in ('two', 'weak', 'lsb'), ('coded structure expected', mode, ranks)
        cfg = C1.MODES[mode]
        C1.solve_padding = padfun
        method = cfg['method']

        def hits():
            for i in range(a.seeds):
                bseed, cseed = seed0 + 10 * i, seed0 + 10 * i + 5
                # odd attempts use the order-randomised engine copy (codes_b3: weak_s2_minrank_p)
                cfg_engine = cfg['engine']
                if i % 2 == 1 and (C1.BIN / (cfg_engine + '_p')).exists():
                    C1.MODES[mode] = dict(cfg, engine=cfg_engine + '_p')
                found = C1.native_basis(mode, T, bseed, a.basis_seconds, out)
                C1.MODES[mode] = cfg
                if found is None:
                    attempts.append(dict(basis_seed=bseed, status='NO_BASIS')); continue
                rows = found['rows']
                bp, info = C1.validate_basis(mode, target0, rows)
                hit, bsec = C1.beam_search(bp, rows, target0, cfg['schedule'], cseed, a.width, a.candidates,
                                           a.beam_seconds, a.max_products, log)
                rec = dict(basis_seed=bseed, cut_seed=cseed, products=hit['products'] if hit else None,
                           beam_seconds=round(bsec, 2), closures=[])
                attempts.append(rec)
                if not hit:
                    print('seed', bseed, 'no perfect pairing', flush=True); continue
                yield hit, rows, info['B'], rec, bseed, cseed
    for hit, rows, B, rec, bseed, cseed in hits():
        assert hit['padding_F'] == F
        cuts_phys = physical_cuts(C1.PARTS, hit['cuts'], Binv=rows)
        assert all((int(t) & c).bit_count() % 2 == 0 for c in cuts_phys for t in target[1:77])
        for trial in range(a.matching_trials):
            order_seed = None if trial == 0 else seed0 + 1000 + trial
            pairs, cert = reordered_matching({'k': k, 'parts': C1.PARTS, 'cuts': hit['cuts']}, 773 + trial, order_seed)
            specs = [dict(l1=int(to_physical(p[2], B)), l2=int(to_physical(p[3], B)), out=int(p[4])) for p in pairs]
            products, columns = attached_coefficients(specs, target)
            assert all(par(alpha & truth_from_anf(p[f])) == 0 for p in products for f in ('h1', 'h2'))
            selected, closure = close_correction(products, alpha, pure, seed=seed0 + trial)
            rec['closures'].append(dict(trial=trial, status=closure['status'],
                                        mutable_rank=closure['mutable_output_span_rank'],
                                        free_rank=closure['unrestricted_output_span_rank']))
            print('seed', bseed, 'trial', trial, closure['status'], 'mutable', closure['mutable_output_span_rank'],
                  'free', closure['unrestricted_output_span_rank'], flush=True)
            if selected is not None:
                new_specs = [{x: p[x] for x in ('l1', 'l2', 'out')} for p in selected]
                checked, new_columns = attached_coefficients(new_specs, target)
                assert all(x == y for x, y in zip(checked, selected))
                assert len(basis(new_columns)) == len(columns) == len(new_columns)
                winner = dict(specs=new_specs, selected=selected, cert=cert, closure=closure, rows=rows,
                              hit=hit, basis_seed=bseed, cut_seed=cseed, trial=trial, order_seed=order_seed)
                break
        if winner:
            break
    if winner is None:
        (out / f'angle_k_{k}.report.json').write_text(json.dumps(dict(k=k, status='FAILED', alpha=str(alpha),
                                                                  attempts=attempts), indent=1) + '\n')
        print('FAILED: no closed 68-AND component', flush=True); raise SystemExit(3)
    prefix = hashlib.sha256(W.tobytes()).hexdigest()
    hit = winner['hit']
    cert = dict(winner['cert'], method=method + '; exact matching; alpha-compatible '
                'padding; exact sector output-basis closure of the pure-high correction (codes_b3 68-AND cache)',
                low_basis_dual_rows=winner['rows'], sum_cuts=sum(map(len, hit['cuts'])),
                all_high_functions_in_H=True, combined_high_obstruction=0,
                sector_closure={x: winner['closure'][x] for x in ('status', 'method', 'original_obstruction',
                                                                   'final_obstruction', 'kernel_trials')},
                search=dict(basis_seed=winner['basis_seed'], cut_seed=winner['cut_seed'],
                            matching_trial=winner['trial'], matching_order_seed=winner['order_seed'],
                            path=hit.get('path'), word_prefix_sha256=prefix))
    state = dict(k=k, explicit_products=winner['specs'],
                 explicit_high_coefficients=[p[f] for p in winner['selected'] for f in ('h2', 'h1')],
                 explicit_certificate=cert, high_cache_plan=cache,
                 padding_completion=dict(version=1, first_unused_address=1220, word_width=75,
                                         words=WP[1220:].astype(int).tolist(), real_word_prefix_sha256=prefix))
    plan = out / f'angle_k_{k}.json'
    plan.write_text(json.dumps(state, indent=1) + '\n')
    source = out / f'angle_k_{k}.kmx'
    report = emit(state, complete_words(W), source)
    assert report['high_cache'] == 68 and report['low_computes'] == 6
    proofs = [prove_one(source, W.astype(np.int64), k, reverse) for reverse in (False, True)]
    import kickmix as km
    circuit = km.Circuit.from_file(str(source))
    binary = out / f'angle_k_{k}.kmb'
    circuit.to_file(str(binary), format='kmb')
    assert circuit.operation_statistics().num_toffoli_like == report['toffoli_count']
    assert report['num_qubits'] <= 128
    result = dict(k=k, status='PASS', structure=mode + '+cache68', coordinate_ranks=ranks, target_products=goal,
                  products=report['product_count'], toffoli=report['toffoli_count'], qubits=report['num_qubits'],
                  high_cache=68, alpha=str(alpha), reached_target=report['product_count'] <= goal,
                  proofs=proofs, attempts=attempts, wall_seconds=round(time.time() - t0, 2),
                  words_file=str(a.words), words_file_sha256=sha(a.words), word_table_sha256=prefix,
                  batch_sha256={str(b): hashlib.sha256(W[:, 5 * b:5 * b + 5].tobytes()).hexdigest() for b in (k - 1, k)},
                  report=report, plan_sha256=sha(plan), kmx_sha256=sha(source), kmb_sha256=sha(binary))
    (out / f'angle_k_{k}.report.json').write_text(json.dumps(result, indent=1) + '\n')
    (out / f'angle_k_{k}.proof.json').write_text(json.dumps(proofs, indent=1) + '\n')
    print(f"RESULT k={k} structure={mode}+cache68 products={result['products']} toffoli={result['toffoli']} "
          f"qubits={result['qubits']} proof_both_directions=PASS wall={result['wall_seconds']}s", flush=True)


if __name__ == '__main__':
    main()
