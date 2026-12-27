# Copyright 2026 Syed Asad Ali. Licensed under Apache-2.0. Credits: Syed Asad Ali, working with a team of AI agents (GPT-6 Astra Pro, Gemini 4 Argon, Fable 5.2, Mythos 5.2 and Opus 5.5), with Claude Science supporting the research.
import own_guard
# Copyright 2026 Syed Asad Ali. Apache-2.0.
# Credits: Syed Asad Ali with a team of AI agents (GPT-6 Astra Pro, Gemini 4 Argon, Fable 5.2, Mythos 5.2, Opus 5.5).
"""codes_c2: ANGLE_0 emitter with a 68-AND high cache (cache plane alpha) and an explicit low-cache schedule.

Loader 0 loads batch 0 from zero word registers (and clears it in the reverse pass), so the helper bits cannot serve
as live low monomials and every one of the 11 nonlinear low monomials is computed once; the 128-qubit cap leaves
128 - 51 - 68 = 9 live low slots. The plan carries the schedule (compute / erase events with their AND controls and
HMR phase controls) and the product windows (physical low-monomial masks); every product is emitted while all low
monomials of its two factors are live. The high cache, the cross coefficients, the complete polarisation correction
and every high function are checked exactly against the cache span (as high_subspace_emitter.py does); an
obstruction raises. Same register contract as emit_k0.py (word bits 0-6 payload, bit 7 = bit 6 xor helper).
"""
import json
from pathlib import Path
import numpy as np
from parity_recover import basis, outer
from transport_cuts import coordinate_basis, coordinates
from extract_matching import bitinds
from gauge_plan_fit import cross_tensor
from helper_coordinates import separate as separate_helpers
from padding_completion import apply_padding_completion
from emit_plan import mobius
from high_subspace_emitter import xor_values, form_truth, joint_controls
from stream_compact import emit_products_compact


def emit(state, words, out_path):
    words = apply_padding_completion(state, words)
    assert state['k'] == 0 and 'high_cache_plan' in state and 'low_schedule' in state
    cache = state['high_cache_plan']
    specs = state['explicit_products']
    cert = state['explicit_certificate']
    columns = []
    for p in specs:
        assert p['l1'] and p['l2'] and p['l1'] != p['l2']
        columns.append(outer(p['l1'], p['out']))
        columns.append(outer(p['l2'], p['out']))
    target = cross_tensor(words, 0)
    hc = list(map(int, state['explicit_high_coefficients']))
    assert len(hc) == len(columns) and all(0 <= h < (1 << 77) for h in hc)
    for h in range(1, 77):
        rec = 0
        for c, f in zip(columns, hc):
            if f >> h & 1:
                rec ^= c
        assert rec == target[h], ('cross coefficients mismatch', h)
    products = []
    for i, p in enumerate(specs):
        h2, h1 = hc[2 * i], hc[2 * i + 1]
        if h1 or h2:
            products.append(dict(p, h1=h1, h2=h2))
    windows = [int(w) for w in state['windows']]
    for p in products:
        p['window'] = next(i for i, w in enumerate(windows) if ((p['l1'] | p['l2']) & ~w) == 0)
    # ---- high cache: exactly as high_subspace_emitter
    constant = (1 << 77) - 1
    functions = [sum(((h >> j) & 1) << h for h in range(77)) for j in range(7)]
    high_qubits = list(range(4, 11)); nextq = 51; high_operations = []
    for op in cache['operations']:
        left, right = op['left_form'], op['right_form']
        assert left < (1 << len(functions)) and right < (1 << len(functions))
        truth = xor_values(left, functions) & xor_values(right, functions)
        assert truth == op['truth']
        assert len(basis([constant, *functions, truth])) == len(functions) + 2
        a = sum(1 << high_qubits[i] for i in bitinds(left)); b = sum(1 << high_qubits[i] for i in bitinds(right))
        x, y, ops = joint_controls(a, b); high_operations.append((x, y, nextq, ops))
        high_qubits.append(nextq); functions.append(truth); nextq += 1
    assert len(high_operations) == cache['AND_count']
    high_co = coordinate_basis([constant, *functions])
    assert len(high_co) == cache['rank']

    def high_physical_truth(truth):
        try:
            coord = coordinates(int(truth), high_co)
        except ValueError:
            raise ValueError('Required high function lies outside the explicitly synthesized cache.')
        return sum(1 << high_qubits[i - 1] for i in bitinds(coord) if i), coord & 1

    def high_physical(anf):
        return high_physical_truth(form_truth(anf))

    cur = words[:, :5]
    helper, high_helper = separate_helpers(((cur >> 7) ^ (cur >> 6)) & 1)
    hm = mobius(helper)

    def targets(mask):
        return [11 + 8 * (i // 7) + i % 7 for i in bitinds(mask)]

    # ---- complete polarisation correction (all 1232 rows), checked separable
    addr = np.arange(1232); low = addr % 16; high = addr // 16
    corr = np.zeros(1232, dtype=np.uint64)
    for j in range(5):
        corr |= (cur[:, j].astype(np.uint64) & np.uint64(127)) << np.uint64(7 * j)
    for p in products:
        a = np.zeros(1232, dtype=np.uint8); b = a.copy()
        for i in bitinds(p['l1']): a ^= ((low & (i + 1)) == i + 1)
        for i in bitinds(p['l2']): b ^= ((low & (i + 1)) == i + 1)
        for i in bitinds(p['h1']): a ^= ((high & i) == i)
        for i in bitinds(p['h2']): b ^= ((high & i) == i)
        corr ^= (a & b).astype(np.uint64) * np.uint64(p['out'])
    c = corr.reshape(77, 16); ch = c[:, 0]; cl = c[0] ^ c[0, 0]
    assert np.array_equal(c, ch[:, None] ^ cl[None, :]), 'Cross product mismatch'
    al = mobius(cl)
    lines = [f'APPEND_TO_REGISTER q{q} r0' for q in range(11)] + ['REGISTER r0 "selection"']
    for j in range(5):
        lines += [f'APPEND_TO_REGISTER q{11 + 8 * j + b} r{j + 1}' for b in range(8)]
        lines.append(f'REGISTER r{j + 1} "word_{j}"')
    lines += [f'CX q{17 + 8 * j} q{18 + 8 * j}' for j in range(5)]
    for x, y, z, ops in high_operations:
        lines += ops + [f'R q{z}', f'CCX q{x} q{y} q{z}'] + list(reversed(ops))
    # pure-high part of every payload bit from the cache span
    obstruction = []
    for bit in range(35):
        truth = sum(int((ch[h] >> np.uint64(bit)) & np.uint64(1)) << h for h in range(77))
        try:
            mask, offset = high_physical_truth(truth)
        except ValueError:
            obstruction.append(bit); continue
        z = 11 + 8 * (bit // 7) + bit % 7
        if offset: lines.append(f'X q{z}')
        lines.extend(f'CX q{q} q{z}' for q in bitinds(mask))
    if obstruction:
        raise ValueError('Combined pure-high polarization correction lies outside H at payload bits ' + str(obstruction))
    for j in range(5):
        if hm[0, j]: lines.append(f'X q{18 + 8 * j}')
        mask, offset = high_physical(sum(int(high_helper[h, j]) << h for h in range(len(high_helper))))
        if offset: lines.append(f'X q{18 + 8 * j}')
        lines.extend(f'CX q{q} q{18 + 8 * j}' for q in bitinds(mask))
    lo = {1: 0, 2: 1, 4: 2, 8: 3}

    def low_correction(m):
        for z in targets(int(al[m])): lines.append(f'CX q{lo[m]} q{z}')
        for j in range(5):
            if hm[m, j]: lines.append(f'CX q{lo[m]} q{18 + 8 * j}')

    for m in (1, 2, 4, 8):
        low_correction(m)

    def physical(l, h):
        mask, offset = high_physical(h)
        for i in bitinds(l):
            mask ^= 1 << lo[i + 1]
        return mask, offset

    emitted = set(); low_computes = 0; peak = 0
    low_slot_start = 51 + len(high_operations)
    for e in state['low_schedule']:
        m, q = int(e['m']), int(e['qubit'])
        if e['action'] == 'compute':
            x, y = e['controls']
            assert q not in lo.values() and low_slot_start <= q < 128
            lines += [f'R q{q}', f'CCX q{x} q{y} q{q}']; lo[m] = q; low_computes += 1
            low_correction(m)
            peak = max(peak, len(lo) - 4)
            active = sum(1 << (mm - 1) for mm in lo)
            for wi, win in enumerate(windows):
                if wi not in emitted and (win & ~active) == 0:
                    win_prods = [p for p in products if p['window'] == wi]
                    free_qs = [qq for qq in range(low_slot_start, 128) if qq not in lo.values()]
                    sp = (free_qs[0], free_qs[1]) if len(free_qs) >= 2 else None
                    emit_products_compact(win_prods, physical, lines, scratch_pair=sp)
                    emitted.add(wi)
        else:
            assert e['action'] == 'erase' and lo.get(m) == q
            x, y = e['phase_controls']
            lines += [f'HMR q{q} b0', f'CZ q{x} q{y} if b0']; lo.pop(m)
    assert len(emitted) == len(windows) and set(lo) == {1, 2, 4, 8}, ('schedule incomplete', emitted, lo)
    for x, y, z, ops in reversed(high_operations):
        lines += ops + [f'HMR q{z} b0', f'CZ q{x} q{y} if b0'] + list(reversed(ops))
    lines += [f'CX q{17 + 8 * j} q{18 + 8 * j}' for j in range(5)]
    used = sorted({int(t[1:]) for ln in lines for t in ln.split() if t.startswith('q')})
    report = {'k': 0, 'product_count': len(products), 'high_cache': len(high_operations), 'low_computes': low_computes,
              'toffoli_count': len(products) + len(high_operations) + low_computes, 'num_qubits': max(used) + 1,
              'low_cache_peak': peak, 'windows': len(windows), 'instructions': len(lines),
              'all_high_functions_and_combined_correction_in_cache': True, 'cache_rank': len(high_co),
              'matching_certificate': cert}
    out_path = Path(out_path); out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text('\n'.join(lines) + '\n')
    out_path.with_suffix('.plan.json').write_text(json.dumps({'report': report, 'products': products}, indent=2) + '\n')
    return report
