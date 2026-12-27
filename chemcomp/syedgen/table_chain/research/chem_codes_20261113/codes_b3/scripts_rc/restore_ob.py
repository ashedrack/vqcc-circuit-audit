# Copyright 2026 Syed Asad Ali. Apache-2.0.
# Credits: Syed Asad Ali with a team of AI agents (GPT-6 Astra Pro, Gemini 4 Argon, Fable 5.2, Mythos 5.2, Opus 5.5).
"""codes_c2: restore the one-body rows (0..75) of the given batches from a reference table (weights and two-body rows
of IN kept), so that the relations can be re-imposed on the one-body rows with exact error_1 prices.
usage: restore_ob.py IN.npz REF.npz OUT.npz BATCHES(e.g. 7,8,9,10)"""
import sys, numpy as np
src, ref, out, bs = sys.argv[1], sys.argv[2], sys.argv[3], [int(x) for x in sys.argv[4].split(',')]
a = np.load(src); r = np.load(ref)
W = a['words'].astype(np.int64).copy(); R = r['words'].astype(np.int64)
for b in bs:
    W[:76, 5 * b:5 * b + 5] = R[:76, 5 * b:5 * b + 5]
np.savez(out, words=W, w=a['w'], H2=a['H2'])
print('restored one-body rows of batches', bs, 'cells changed', int((W != a['words']).sum()))
