# Copyright 2026 Syed Asad Ali. Apache-2.0. Credits: Opus and Astra.
"""Original exact output-basis closure for independent low-plane sectors.

Products with the same two-dimensional low span cover S tensor U. Changing
the output basis of U preserves that entire column space and product count.
The possible high corrections are characterized by a binary quadratic form.
No public basis, circuit, or code is used.
"""
import itertools
import random

HIGH_MONOMIALS = [sum(int(h & m == m) << h for h in range(77)) for m in range(77)]


def bit_indices(x):
    while x:
        low = x & -x
        yield low.bit_length()-1
        x ^= low


def xor_selected(mask, values):
    value = 0
    for j in bit_indices(mask):
        value ^= int(values[j])
    return value


def rank(values):
    pivots = {}
    for value in values:
        x = int(value)
        while x:
            p = x.bit_length()-1
            if p in pivots:
                x ^= pivots[p]
            else:
                pivots[p] = x
                break
    return len(pivots)


def inverse_rows(rows):
    n = len(rows)
    left, right = list(rows), [1 << i for i in range(n)]
    for c in range(n):
        hit = next(i for i in range(c, n) if left[i] >> c & 1)
        left[c], left[hit] = left[hit], left[c]
        right[c], right[hit] = right[hit], right[c]
        for i in range(n):
            if i != c and left[i] >> c & 1:
                left[i] ^= left[c]
                right[i] ^= right[c]
    assert left == [1 << i for i in range(n)]
    assert all(xor_selected(row, right) == 1 << i for i, row in enumerate(rows))
    return right


def solve_columns(columns, target):
    """Exact affine solution and a full independent kernel for XOR columns."""
    pivots, kernel = {}, []
    for j, value in enumerate(columns):
        x, coefficient = int(value), 1 << j
        while x:
            p = x.bit_length()-1
            if p in pivots:
                v, c = pivots[p]
                x ^= v
                coefficient ^= c
            else:
                pivots[p] = (x, coefficient)
                break
        if not x:
            kernel.append(coefficient)
    x, answer = int(target), 0
    while x:
        p = x.bit_length()-1
        if p not in pivots:
            return None, kernel, len(pivots)
        v, c = pivots[p]
        x ^= v
        answer ^= c
    assert xor_selected(answer, columns) == target
    assert all(xor_selected(k, columns) == 0 for k in kernel)
    return answer, kernel, len(pivots)


def truth_from_anf(mask):
    return xor_selected(mask, HIGH_MONOMIALS)


def omega(alpha, f, g):
    return (alpha & f & g).bit_count() & 1


def quadratic(matrix, u):
    result = 0
    for i in bit_indices(u):
        result ^= (matrix[i] & u).bit_count() & 1
    return result


def quadratic_info(matrix):
    n = len(matrix)
    diagonal = sum((matrix[i] >> i & 1) << i for i in range(n))
    polar = [matrix[i] ^ sum((matrix[j] >> i & 1) << j for j in range(n)) for i in range(n)]
    r = rank(polar)
    assert r % 2 == 0
    forbidden = None
    if r == 2:
        p = next(i for i, row in enumerate(polar) if row)
        q = next(bit_indices(polar[p]))
        a, b = polar[p], polar[q]
        assert all(row == ((b if a >> i & 1 else 0) ^ (a if b >> i & 1 else 0))
                   for i, row in enumerate(polar))
        # q(u)=(a.u)(b.u)+ell.u. Only ell+a+b has a non-spanning zero set.
        forbidden = diagonal ^ (a | b)
    return dict(polar_rank=r, diagonal=diagonal, forbidden=forbidden)


def zero_basis(matrix, desired, rng):
    """Return a certified basis on which q(u)=desired.u."""
    n = len(matrix)
    pivots, selected = {}, []
    def add(u):
        if not u or quadratic(matrix, u) != ((desired & u).bit_count() & 1):
            return
        value = u
        while value:
            p = value.bit_length()-1
            if p in pivots:
                value ^= pivots[p]
            else:
                pivots[p] = value
                selected.append(u)
                return
    for weight in [1, 2, 3]:
        for indices in itertools.combinations(range(n), weight):
            add(sum(1 << i for i in indices))
            if len(selected) == n:
                break
        if len(selected) == n:
            break
    for _ in range(4096):
        if len(selected) == n:
            break
        add(rng.getrandbits(n))
    if len(selected) != n:
        raise RuntimeError('Bounded zero-basis construction did not complete')
    assert rank(selected) == n
    assert all(quadratic(matrix, u) == ((desired & u).bit_count() & 1) for u in selected)
    return selected


def split_sectors(products, alpha):
    groups = {}
    for index, p in enumerate(products):
        a, b = int(p['l1']), int(p['l2'])
        assert a and b and a != b
        key = tuple(sorted([a, b, a ^ b]))
        groups.setdefault(key, []).append((index, p))
    sectors = []
    for key, members in sorted(groups.items()):
        a, b = key[:2]
        coords = {a: 1, b: 2, a ^ b: 3}
        outputs, fs, gs = [], [], []
        for index, p in members:
            u, v = coords[int(p['l1'])], coords[int(p['l2'])]
            F = (int(p['h2']) if u & 1 else 0) ^ (int(p['h1']) if v & 1 else 0)
            G = (int(p['h2']) if u & 2 else 0) ^ (int(p['h1']) if v & 2 else 0)
            outputs.append(int(p['out']))
            fs.append(F)
            gs.append(G)
        n = len(outputs)
        assert rank(outputs) == n, 'sector output basis must be independent'
        ft, gt = list(map(truth_from_anf, fs)), list(map(truth_from_anf, gs))
        assert all((alpha & x).bit_count() % 2 == 0 for x in ft + gt)
        matrix = [sum(omega(alpha, f, g) << j for j, g in enumerate(gt)) for f in ft]
        info = quadratic_info(matrix)
        old = xor_selected(info['diagonal'], outputs)
        direct = 0
        for _, p in members:
            if omega(alpha, truth_from_anf(int(p['h1'])), truth_from_anf(int(p['h2']))):
                direct ^= int(p['out'])
        assert old == direct, 'low-plane normalization changed the high correction'
        sectors.append(dict(low_plane=key, members=[i for i, _ in members], outputs=outputs,
                            F=fs, G=gs, matrix=matrix, n=n, old_correction=old, **info))
    return sectors


def close_correction(products, alpha, pure_high_target, seed=1701, attempts=4096):
    """Close the exact35-bit correction using independent sector basis changes."""
    rng = random.Random(seed)
    sectors = split_sectors(products, alpha)
    old_correction = 0
    for s in sectors:
        old_correction ^= s['old_correction']
    residual = int(pure_high_target) ^ old_correction
    columns, old_values, free_indices = [], 0, []
    for s in sectors:
        if s['polar_rank'] == 0:
            s['offset'] = None
            continue
        s['offset'] = len(columns)
        old_values |= s['diagonal'] << s['offset']
        columns.extend(s['outputs'])
        if s['polar_rank'] >= 4:
            free_indices.extend(range(s['offset'], s['offset'] + s['n']))
    def admissible(value):
        return all(s['polar_rank'] != 2 or
                   ((value >> s['offset']) & ((1 << s['n'])-1)) != s['forbidden'] for s in sectors)
    free_answer, _, free_rank = solve_columns([columns[i] for i in free_indices], residual)
    chosen, method, used_attempts = None, None, 0
    if free_answer is not None:
        delta = sum(((free_answer >> j) & 1) << i for j, i in enumerate(free_indices))
        chosen = old_values ^ delta
        method = 'exact_linear_solve_using_polar_rank_at_least4_sectors'
    else:
        answer, kernel, available_rank = solve_columns(columns, residual)
        if answer is not None:
            for trial in range(attempts + 1):
                delta = answer if trial == 0 else answer ^ xor_selected(rng.getrandbits(len(kernel)), kernel)
                candidate = old_values ^ delta
                if admissible(candidate):
                    chosen, used_attempts = candidate, trial
                    method = 'exact_linear_solve_plus_bounded_kernel_choices_avoiding_rank2_forbidden_values'
                    break
    summary = dict(seed=seed, original_obstruction=residual, pure_high_target=int(pure_high_target),
                   sector_count=len(sectors), mutable_output_span_rank=rank(columns),
                   unrestricted_output_span_rank=free_rank,
                   sectors=[{k: s[k] for k in ['low_plane', 'members', 'n', 'polar_rank', 'diagonal', 'forbidden', 'old_correction']}
                            for s in sectors])
    if chosen is None:
        achievable, _, _ = solve_columns(columns, residual)
        summary['status'] = ('EXACT_OUTPUT_SECTOR_SPAN_OBSTRUCTION' if achievable is None else
                             'BOUNDED_NO_ADMISSIBLE_SECTOR_ASSIGNMENT')
        return None, summary
    assert admissible(chosen)
    assert xor_selected(chosen ^ old_values, columns) == residual
    result, changes = [], []
    for s in sectors:
        desired = s['diagonal'] if s['offset'] is None else (chosen >> s['offset']) & ((1 << s['n'])-1)
        U = [1 << i for i in range(s['n'])] if desired == s['diagonal'] else zero_basis(s['matrix'], desired, rng)
        B = inverse_rows(U)
        new_outputs = [xor_selected(sum(((B[i] >> j) & 1) << i for i in range(s['n'])), s['outputs'])
                       for j in range(s['n'])]
        fs = [xor_selected(u, s['F']) for u in U]
        gs = [xor_selected(u, s['G']) for u in U]
        assert rank(new_outputs) == s['n']
        correction = 0
        for out, F, G in zip(new_outputs, fs, gs):
            if omega(alpha, truth_from_anf(F), truth_from_anf(G)):
                correction ^= out
            result.append(dict(l1=s['low_plane'][0], l2=s['low_plane'][1], out=out, h1=G, h2=F))
        assert correction == xor_selected(desired, s['outputs'])
        changes.append(dict(low_plane=s['low_plane'], output_basis_inverse_rows=U,
                            new_output_basis_rows=B, chosen_correction_coordinates=desired,
                            correction=correction, old_correction=s['old_correction'],
                            column_space_preserved_by_invertible_basis_changes=True))
    final = int(pure_high_target)
    for p in result:
        if omega(alpha, truth_from_anf(p['h1']), truth_from_anf(p['h2'])):
            final ^= p['out']
    assert final == 0 and len(result) == len(products)
    summary.update(status='EXACT_SECTOR_OUTPUT_BASIS_CLOSURE', final_obstruction=final,
                   method=method, kernel_trials=used_attempts, changes=changes,
                   product_count_preserved=True, independent_sector_column_spaces_preserved=True)
    return result, summary


def exhaustive_small_quadratic_check(max_n=4):
    """Check the correction-set theorem independently by every small zero set."""
    checked = 0
    for n in range(1, max_n+1):
        positions = [(i, j) for i in range(n) for j in range(i, n)]
        for coefficients in range(1 << len(positions)):
            matrix = [0]*n
            for b, (i, j) in enumerate(positions):
                if coefficients >> b & 1:
                    matrix[i] |= 1 << j
            info = quadratic_info(matrix)
            for desired in range(1 << n):
                zero = [u for u in range(1 << n)
                        if quadratic(matrix, u) == ((desired & u).bit_count() & 1)]
                actual = rank(zero) == n
                predicted = (desired == info['diagonal'] if info['polar_rank'] == 0 else
                             desired != info['forbidden'] if info['polar_rank'] == 2 else True)
                assert actual == predicted, (n, matrix, desired, info)
                checked += 1
    return dict(status='PASS', all_quadratic_forms_through_dimension=max_n,
                correction_vectors_checked=checked,
                independent_zero_set_span_enumeration=True)
