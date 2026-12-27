# Copyright 2026 Syed Asad Ali. Apache-2.0. Credits: Opus and Astra.
"""Original general k8 high-cache constructor with exact sector closure.

The prescribed cache completion preserves every determined cut. A fresh
paired-column witness is converted to physical low forms. Its full35-bit
pure-high obstruction is explicitly measured, closed by independent sector
output-basis changes, and independently checked by the portable emitter.
"""
import argparse
import hashlib
import io
import json
from pathlib import Path
import random
import sys
import time
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'scripts'))
sys.path.insert(0, str(Path(__file__).parent / 'minimal_constraints'))
sys.path.insert(0, str(ROOT / 'inputs/chem_goal_v18/refit'))
from planner import (basis, complete_words, cross_tensor, padded_words, physical_cuts)
from lowbasis import inverse15, to_physical
from transport_cuts import coordinate_basis, coordinates
from parity_recover import outer
import extract_matching
from emit_plan import emit
from prove_loader_branches import prove_one
from k8_cache_constraints import ALPHA, audit, cache_padding
from sector_output_basis import close_correction, truth_from_anf, omega


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def attached_coefficients(specifications, target):
    columns = []
    for p in specifications:
        assert p['l1'] and p['l2']
        columns.extend([outer(p['l1'], p['out']), outer(p['l2'], p['out'])])
    assert len(basis(columns)) == len(columns)
    co = coordinate_basis(columns)
    high = [0]*len(columns)
    for h in range(1, 77):
        value = coordinates(int(target[h]), co)
        while value:
            low = value & -value
            high[low.bit_length()-1] |= 1 << h
            value ^= low
    products = [dict(p, h2=high[2*i], h1=high[2*i+1]) for i, p in enumerate(specifications)]
    return products, columns


def pure_high_syndrome(words, k, alpha):
    D = words[::16, 5*k-5:5*k] ^ words[::16, 5*k:5*k+5]
    packed = sum((D[:, j].astype(np.uint64) & np.uint64(127)) << np.uint64(7*j)
                 for j in range(5))
    value = 0
    for h in range(77):
        if alpha >> h & 1:
            value ^= int(packed[h])
    return value


def clustered_matching(state, seed, order_seed=None, ordering='random_groups'):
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
        if ordering == 'large_sectors':
            # A sector with more independent output directions gives more
            # exact correction freedom after the matching. Tie ordering is
            # random, while all final paired columns are independently proved.
            sizes = {key: len(basis(p[4] for p in groups[key])) for key in keys}
            keys.sort(key=lambda key: sizes[key], reverse=True)
        result = []
        for key in keys:
            group = list(groups[key])
            rng.shuffle(group)
            result.extend(group)
        return result, histogram
    extract_matching.candidates = reordered
    try:
        return extract_matching.matching(state, seed=seed)
    finally:
        extract_matching.candidates = original


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--witness', type=Path, required=True)
    ap.add_argument('--basis', type=Path, required=True)
    ap.add_argument('--words', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--cache-source', type=Path, default=ROOT / 'packages/package_D10/plans/angle_k_8.json')
    ap.add_argument('--seed', type=int, default=18801)
    ap.add_argument('--matching-trials', type=int, default=8)
    ap.add_argument('--seconds', type=float, default=120)
    ap.add_argument('--max-products', type=int, default=193)
    ap.add_argument('--ordering', choices=['random_groups', 'large_sectors'],
                    default='random_groups')
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    start = time.time()
    witness = json.loads(args.witness.read_text())
    low_basis = json.loads(args.basis.read_text())
    assert witness['k'] == low_basis['k'] == 8
    assert witness['rows'] == low_basis['rows']
    B = inverse15(witness['rows'])
    assert B == witness['B']
    source_bytes = args.words.read_bytes()
    source_hash = hashlib.sha256(source_bytes).hexdigest()
    assert source_hash == low_basis['source_npz_sha256']
    z = np.load(io.BytesIO(source_bytes))
    W = z['words' if 'words' in z.files else 'angle_words'].astype(np.uint8)
    prefix = hashlib.sha256(W.tobytes()).hexdigest()
    assert prefix == low_basis['target_prefix_sha256']
    cache = json.loads(args.cache_source.read_text())['high_cache_plan']
    assert cache['alpha'] == ALPHA and cache['rank'] == 76 and cache['AND_count'] == 68
    assert len(cache['operations']) == 68
    cache_audit = audit(W)
    assert cache_audit['all_fixed_functions_in_requested_hyperplane']
    completion = cache_padding(W)
    WP = padded_words(W, 8, completion['padding_F'])
    target = cross_tensor(WP, 8)
    cuts = physical_cuts(witness['parts'], witness['cuts'], Binv=witness['rows'])
    assert all((int(t) & c).bit_count() % 2 == 0 for c in cuts for t in target[1:77])
    pure = pure_high_syndrome(WP, 8, ALPHA)
    attempt_records, winner = [], None
    for trial in range(args.matching_trials):
        if time.time()-start > args.seconds:
            break
        order_seed = None if trial == 0 and args.ordering == 'random_groups' else args.seed + 1000 + trial
        pairs, certificate = clustered_matching({'parts': witness['parts'], 'cuts': witness['cuts']},
                                                seed=773+trial, order_seed=order_seed,
                                                ordering=args.ordering)
        assert len(pairs) <= args.max_products
        specs = [dict(l1=int(to_physical(p[2], B)), l2=int(to_physical(p[3], B)), out=int(p[4])) for p in pairs]
        products, columns = attached_coefficients(specs, target)
        assert all((ALPHA & truth_from_anf(p[field])).bit_count() % 2 == 0
                   for p in products for field in ['h1', 'h2'])
        obstruction = pure
        for p in products:
            if omega(ALPHA, truth_from_anf(p['h1']), truth_from_anf(p['h2'])):
                obstruction ^= p['out']
        selected, closure = close_correction(products, ALPHA, pure, seed=args.seed+trial)
        record = dict(trial=trial, matching_certificate=certificate, matching_order_seed=order_seed,
                      matching_ordering=args.ordering,
                      products=len(products), original_obstruction=obstruction,
                      all_high_factors_in_H=True, closure=closure, seconds=time.time()-start)
        assert closure['original_obstruction'] == obstruction
        attempt_records.append(record)
        (args.out / f'closure_attempt_{trial}_UNQUALIFIED.json').write_text(json.dumps(record, indent=1)+'\n')
        print('CLOSURE', trial, closure['status'], 'obstruction', obstruction,
              'mutable_rank', closure['mutable_output_span_rank'],
              'free_rank', closure['unrestricted_output_span_rank'], flush=True)
        if selected is not None:
            # This independently reconstructs every high coefficient from the
            # full tensor, rather than relying on sector formulas alone.
            new_specs = [{key:p[key] for key in ['l1', 'l2', 'out']} for p in selected]
            checked, new_columns = attached_coefficients(new_specs, target)
            assert all(a == b for a, b in zip(checked, selected))
            assert len(basis(new_columns)) == len(columns) == len(new_columns)
            winner = (new_specs, selected, certificate, closure, record)
            break
    if winner is None:
        result = dict(status='BOUNDED_NO_CLOSED_HIGH_CACHE_COMPONENT', source_npz_sha256=source_hash,
                      word_prefix_sha256=prefix, cache_audit=cache_audit,
                      padding_compatibility=completion, attempts=attempt_records,
                      seconds=time.time()-start)
        (args.out / 'component_failure_UNQUALIFIED.json').write_text(json.dumps(result, indent=1)+'\n')
        print(json.dumps({k:v for k,v in result.items() if k != 'attempts'}, indent=1), flush=True)
        return
    specs, selected, certificate, closure, record = winner
    search = dict(witness.get('search', {}), witness_sha256=sha(args.witness), basis_sha256=sha(args.basis),
                  cache_source_sha256=sha(args.cache_source), matching_order_seed=record['matching_order_seed'],
                  matching_ordering=args.ordering,
                  cache_constructor_sha256=sha(Path(__file__)),
                  sector_constructor_sha256=sha(Path(__file__).with_name('sector_output_basis.py')))
    state = dict(k=8, qualification='UNQUALIFIED_PHYSICS', explicit_products=specs,
                 explicit_high_coefficients=[p[field] for p in selected for field in ['h2', 'h1']],
                 explicit_certificate=dict(certificate,
                    method=low_basis['construction_method'] + '; own saturation witness; exact alpha-compatible padding; independently certified low-plane output-basis correction closure',
                    low_basis_dual_rows=witness['rows'], sum_cuts=sum(map(len,witness['cuts'])),
                    full_tensor_coordinate_rebuild_matches=True,
                    all_high_functions_in_H=True, combined_high_obstruction=0,
                    independent_sector_column_spaces=True, sector_closure=closure, search=search),
                 high_cache_plan=cache,
                 padding_completion=dict(version=1, first_unused_address=1220, word_width=75,
                                         words=WP[1220:].astype(int).tolist(), real_word_prefix_sha256=prefix))
    plan = args.out / 'angle_k_8_UNQUALIFIED.plan_state.json'
    plan.write_text(json.dumps(state, indent=1)+'\n')
    source = args.out / 'angle_k_8_UNQUALIFIED.kmx'
    report = emit(state, complete_words(W), source)
    assert report['product_count'] <= args.max_products and report['high_cache'] == 68
    assert report['low_computes'] == 6
    proofs = [prove_one(source, W.astype(np.int64), 8, reverse) for reverse in [False, True]]
    import kickmix as km
    circuit = km.Circuit.from_file(str(source))
    binary = source.with_suffix('.kmb')
    circuit.to_file(str(binary), format='kmb')
    assert circuit.operation_statistics().num_toffoli_like == report['toffoli_count']
    result = dict(status='UNQUALIFIED_PHYSICS__NATIVE_HIGH_CACHE_COMPONENT_AND_EXACT_PROOFS_PASS',
                  source_npz_sha256=source_hash, word_prefix_sha256=prefix,
                  report=report, proofs=proofs, cache_audit=cache_audit,
                  padding_compatibility=completion, successful_matching_trial=record['trial'],
                  initial_obstruction=record['original_obstruction'], final_obstruction=0,
                  kmb_sha256=sha(binary), kmx_sha256=sha(source), plan_sha256=sha(plan),
                  witness_sha256=sha(args.witness), basis_sha256=sha(args.basis),
                  seconds=time.time()-start)
    (args.out / 'component_proof_UNQUALIFIED.json').write_text(json.dumps(result, indent=1)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k not in ['report','proofs','padding_compatibility']},indent=1),flush=True)


if __name__ == '__main__':
    main()
