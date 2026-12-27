# Copyright 2026 Syed Asad Ali. Apache-2.0.
# Credits: Syed Asad Ali with a team of AI agents (GPT-6 Astra Pro, Gemini 4 Argon, Fable 5.2, Mythos 5.2, Opus 5.5).
"""codes_c2: apply the RELS guard (extra bit-1 relations, scripts/relg.py), loader-0 repairs, REPAIR_KS and PREV_ALPHAS
on top of codes_b3's RELPAR-guarded copies of cd2.py, rphase.py, ob3.py, ob4.py, repair.py (run in scripts/)."""
G = ("\nfrom relg import load_rels as _load_rels, rel_ok as _rel_ok, check_all as _check_rels, batch_masks as _bm, "
     "g_delta_ok as _gok\nRELS = _load_rels(_os.environ.get('RELS', ''))   # codes_c2: extra bit-1 relations kept by every move\n"
     "RBM = _bm(RELS)\n")
FBL = "FB = int(_os.environ.get('FB', '3'))      # first coded batch (3: D35 layout; 1: codes on batches 1-14)\n"


def sub(s, old, new):
    assert s.count(old) == 1, (old[:80], s.count(old))
    return s.replace(old, new)


# ---- cd2.py
p = 'cd2.py'; s = open(p).read()
s = sub(s, FBL, FBL + G)
s = sub(s, """                    if _RELP: ok &= _rg_ok(tb, nb_, b)
                    X = T[ok].copy(); X[:, 5 * b:5 * b + 5] = nb_[ok]
                    R_.append(rows[ok]); NW.append(X)""", """                    if _RELP: ok &= _rg_ok(tb, nb_, b)
                    X = T[ok].copy(); X[:, 5 * b:5 * b + 5] = nb_[ok]
                    if RELS:
                        g = _rel_ok(T[ok], X, RELS); X = X[g]; R_.append(rows[ok][g]); NW.append(X); continue
                    R_.append(rows[ok]); NW.append(X)""")
s = sub(s, """            X = T[ok].copy(); X[:, 5 * b:5 * b + 5] = nb_[ok]
            R_.append(rows[ok]); NW.append(X); B_.append(np.full(int(ok.sum()), b)); P_.append(pat[ok])""", """            X = T[ok].copy(); X[:, 5 * b:5 * b + 5] = nb_[ok]
            if RELS:
                g = _rel_ok(T[ok], X, RELS)
                R_.append(rows[ok][g]); NW.append(X[g]); B_.append(np.full(int(g.sum()), b)); P_.append(pat[ok][g]); continue
            R_.append(rows[ok]); NW.append(X); B_.append(np.full(int(ok.sum()), b)); P_.append(pat[ok])""")
s = sub(s, """    assert (((W >> 7) ^ (W >> 6)) & 1 == ((W0 >> 7) ^ (W0 >> 6)) & 1).all()


for it in range(ITERS):""", """    assert (((W >> 7) ^ (W >> 6)) & 1 == ((W0 >> 7) ^ (W0 >> 6)) & 1).all()
    assert _check_rels(W, RELS), 'codes_c2 relation broken'


for it in range(ITERS):""")
open(p, 'w').write(s)

# ---- rphase.py
p = 'rphase.py'; s = open(p).read()
s = sub(s, FBL, FBL + G)
s = sub(s, """                    if _RELP: ok &= _rg_ok(tb, nb_, b)
                    n = int(ok.sum())""", """                    if _RELP: ok &= _rg_ok(tb, nb_, b)
                    if RELS:
                        X = T.copy(); X[:, 5 * b:5 * b + 5] = nb_
                        ok &= _rel_ok(T, X, RELS)
                    n = int(ok.sum())""")
s = sub(s, """    assert (((W >> 7) ^ (W >> 6)) & 1 == ((W0 >> 7) ^ (W0 >> 6)) & 1).all()


for sw in range(SWEEPS):""", """    assert (((W >> 7) ^ (W >> 6)) & 1 == ((W0 >> 7) ^ (W0 >> 6)) & 1).all()
    assert _check_rels(W, RELS), 'codes_c2 relation broken'


for sw in range(SWEEPS):""")
open(p, 'w').write(s)

# ---- ob3.py / ob4.py
for p in ('ob3.py', 'ob4.py'):
    s = open(p).read()
    s = sub(s, FBL, FBL + G)
    s = sub(s, """                    if np.bitwise_xor.reduce((nb_ >> 1) & 1) != p1 or np.bitwise_xor.reduce((nb_ >> 2) & 1) != p2: continue
""", """                    if np.bitwise_xor.reduce((nb_ >> 1) & 1) != p1 or np.bitwise_xor.reduce((nb_ >> 2) & 1) != p2: continue
                    if RELS and not _gok(RBM, b, [(j1, tb[j1], n1), (j2, tb[j2], n2)]): continue
""")
    s = sub(s, """                    r_ = row.copy(); r_[5 * b:5 * b + 5] = nb_; cand.append(r_); pats.append(pat)""",
            """                    if RELS and not _gok(RBM, b, [(j, tb[j], nb_[j]) for j in range(5)]): continue
                    r_ = row.copy(); r_[5 * b:5 * b + 5] = nb_; cand.append(r_); pats.append(pat)""")
    s = sub(s, """assert (((W >> 7) ^ (W >> 6)) & 1 == ((W0 >> 7) ^ (W0 >> 6)) & 1).all()
m2 = Model(ref)""", """assert (((W >> 7) ^ (W >> 6)) & 1 == ((W0 >> 7) ^ (W0 >> 6)) & 1).all()
assert _check_rels(W, RELS), 'codes_c2 relation broken'
m2 = Model(ref)""")
    open(p, 'w').write(s)

# ---- repair.py
p = 'repair.py'; s = open(p).read()
s = sub(s, "RELB = {int(x) for x in _os.environ.get('RELBATCHES', '').split(',') if x}   # codes_b3: relative bit-2 codes\n",
        "RELB = {int(x) for x in _os.environ.get('RELBATCHES', '').split(',') if x}   # codes_b3: relative bit-2 codes\n" + G)
s = sub(s, "from cachelib import (lowanf4, cross_vectors, base_constraints, alpha_space, syndrome, par, NH)",
        "from cachelib import (lowanf4, batch_lowanf4, cross_vectors, base_constraints, alpha_space, syndrome, par, NH)")
s = sub(s, """                        r_ = row.copy(); r_[cols[j1]] ^= x1; r_[cols[j2]] ^= x2; cand.append(r_)""",
        """                        r_ = row.copy(); r_[cols[j1]] ^= x1; r_[cols[j2]] ^= x2
                        if RELS and not _gok(RBM, k, [(j1, row[cols[j1]], r_[cols[j1]]), (j2, row[cols[j2]], r_[cols[j2]])]):
                            continue
                        cand.append(r_)""")
s = sub(s, '''def loader_vectors(k):
    return cross_vectors(lowanf4(W, k))''', '''def loader_vectors(k):
    if k == 0:                                   # codes_c2: loader 0 loads batch 0 itself
        return cross_vectors(batch_lowanf4(W, 0))
    return cross_vectors(lowanf4(W, k))''')
s = sub(s, '''for k in range(K0, 15):
    tk = time.time()
    wt = coord_weights(k)
    cands, vec = alpha_candidates(k, base, wt, rng)''', '''KS = [int(x) for x in _os.environ.get('REPAIR_KS', '').split(',') if x] or list(range(K0, 15))   # codes_c2
PREV = {}
if _os.environ.get('PREV_ALPHAS'):                # codes_c2: keep a loader's previous alpha when still obstruction-free
    PREV = {int(r['k']): int(r['alpha']) for r in json.load(open(_os.environ['PREV_ALPHAS']))}
for k in KS:
    tk = time.time()
    if k in PREV and sum(syndrome(loader_vectors(k), PREV[k])) == 0:
        a = PREV[k]
        rec = dict(k=k, alpha=str(a), alpha_weight=bin(a).count('1'), onebody_blocks=[e_ for e_ in range(5) if a >> e_ & 1],
                   obstructions=0, predicted_cost_mHa2=0.0, exact_d_e1sq_mHa2=0.0, moves=0, cells=0,
                   error_1_mHa=round(float(np.sqrt(np.sum(R1 * R1))) * 1e3, 4), seconds=round(time.time() - tk, 1), kept_previous=True)
        report.append(rec); print(json.dumps(rec), flush=True)
        continue
    wt = coord_weights(k)
    cands, vec = alpha_candidates(k, base, wt, rng)''')
s = sub(s, """assert (((W >> 7) ^ (W >> 6)) & 1 == ((W0 >> 7) ^ (W0 >> 6)) & 1).all()
m2 = Model(ref)""", """assert (((W >> 7) ^ (W >> 6)) & 1 == ((W0 >> 7) ^ (W0 >> 6)) & 1).all()
assert _check_rels(W, RELS), 'codes_c2 relation broken'
m2 = Model(ref)""")
open(p, 'w').write(s)
print('patched cd2 rphase ob3 ob4 repair')
