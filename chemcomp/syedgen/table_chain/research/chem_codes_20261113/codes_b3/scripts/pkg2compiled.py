# Copyright 2026 Syed Asad Ali. Apache-2.0.
# Credits: Syed Asad Ali with a team of AI agents (GPT-6 Astra Pro, Gemini 4 Argon, Fable 5.2, Mythos 5.2, Opus 5.5).
"""codes_b3: turn a verified package (plans/, circuits/, sources/, all_branch_proof.json) into a compiled-component
directory for loader/assemble.sh (kK/angle_k_K.{json,kmb,kmx,report.json}), so a weights-only change can be re-assembled
with byte-identical circuits. usage: pkg2compiled.py PKG_DIR OUT_DIR"""
import hashlib, json, shutil, sys
from pathlib import Path

pkg, out = Path(sys.argv[1]), Path(sys.argv[2])
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
proof = json.loads((pkg / 'all_branch_proof.json').read_text())
man = json.loads((pkg / 'manifest.json').read_text())
for k in range(1, 15):
    d = out / f'k{k}'; d.mkdir(parents=True, exist_ok=True)
    for ext, sub in (('json', 'plans'), ('kmb', 'circuits'), ('kmx', 'sources')):
        shutil.copy2(pkg / sub / f'angle_k_{k}.{ext}', d / f'angle_k_{k}.{ext}')
    plan = json.loads((d / f'angle_k_{k}.json').read_text())
    checks = [c for c in proof['checks'] if c['loader'] == k]
    assert len(checks) == 2 and all(c['all_phase_coefficients_zero'] for c in checks)
    assert all(c['source_sha256'] == sha(d / f'angle_k_{k}.kmx') for c in checks)
    tof = checks[0]['toffoli_count']
    rep = dict(k=k, status='PASS', structure='from_package', products=len(plan.get('explicit_products', [])),
               toffoli=tof, qubits=128, proofs=checks, reached_target=True, source_package=str(pkg),
               kmb_sha256=sha(d / f'angle_k_{k}.kmb'), kmx_sha256=sha(d / f'angle_k_{k}.kmx'),
               plan_sha256=sha(d / f'angle_k_{k}.json'))
    (d / f'angle_k_{k}.report.json').write_text(json.dumps(rep, indent=1) + '\n')
print('components written for loaders 1-14 from', pkg)
