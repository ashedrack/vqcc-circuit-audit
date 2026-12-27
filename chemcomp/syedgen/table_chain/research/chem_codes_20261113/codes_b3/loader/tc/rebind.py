# Copyright 2026 Syed Asad Ali. Apache-2.0.
# Credits: Syed Asad Ali with a team of AI agents (GPT-6 Astra Pro, Gemini 4 Argon, Fable 5.2, Mythos 5.2, Opus 5.5).
"""Re-bind a compiled loader K to a new word table whose batches K-1 and K are byte-identical (codes_b3).

The plan's products, coefficients, cache plan and the padding rows of batches K-1, K are kept; only the
authenticated real-table hash changes (the loader reads batches K-1, K and the global helper only). The plan is
re-emitted by the package emitter and proved again in both directions on the new table.
usage: rebind.py OLD_COMPONENT_DIR NEW_WORDS.npz K OUTDIR
"""
import hashlib, json, sys, time
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from compile_one import load_words, sha
from planner import complete_words
from emit_plan import emit
from prove_loader_branches import prove_one


def main():
    old, words, k, out = Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3]), Path(sys.argv[4])
    t0 = time.time()
    out.mkdir(parents=True, exist_ok=True)
    W = load_words(words)
    rep_old = json.loads((old / f'angle_k_{k}.report.json').read_text())
    assert rep_old['status'] == 'PASS'
    for b in (k - 1, k):
        assert hashlib.sha256(W[:, 5 * b:5 * b + 5].tobytes()).hexdigest() == rep_old['batch_sha256'][str(b)], b
    helper = lambda X: ((X >> 7) ^ (X >> 6)) & 1
    state = json.loads((old / f'angle_k_{k}.json').read_text())
    prefix = hashlib.sha256(W.tobytes()).hexdigest()
    state['padding_completion']['real_word_prefix_sha256'] = prefix
    plan = out / f'angle_k_{k}.json'
    plan.write_text(json.dumps(state, indent=1) + '\n')
    source = out / f'angle_k_{k}.kmx'
    report = emit(state, complete_words(W), source)
    proofs = [prove_one(source, W.astype(np.int64), k, reverse) for reverse in (False, True)]
    import kickmix as km
    circuit = km.Circuit.from_file(str(source))
    binary = out / f'angle_k_{k}.kmb'
    circuit.to_file(str(binary), format='kmb')
    assert circuit.operation_statistics().num_toffoli_like == report['toffoli_count'] == rep_old['toffoli']
    result = dict(rep_old, status='PASS', proofs=proofs, report=report, rebound_from=str(old),
                  wall_seconds=round(time.time() - t0, 2), words_file=str(words), words_file_sha256=sha(words),
                  word_table_sha256=prefix, plan_sha256=sha(plan), kmx_sha256=sha(source), kmb_sha256=sha(binary))
    (out / f'angle_k_{k}.report.json').write_text(json.dumps(result, indent=1) + '\n')
    (out / f'angle_k_{k}.proof.json').write_text(json.dumps(proofs, indent=1) + '\n')
    print(f"RESULT k={k} rebound products={result['products']} toffoli={result['toffoli']} proof_both_directions=PASS "
          f"kmb_same_as_old={result['kmb_sha256'] == rep_old['kmb_sha256']}", flush=True)


if __name__ == '__main__':
    main()
