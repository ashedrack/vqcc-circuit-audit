#!/bin/bash
# Copyright 2026 Syed Asad Ali. Licensed under Apache-2.0. Credits: Syed Asad Ali, working with a team of AI agents (GPT-6 Astra Pro, Gemini 4 Argon, Fable 5.2, Mythos 5.2 and Opus 5.5), with Claude Science supporting the research.
set -euo pipefail
tag="$1"
point="$2"
label="$3"
case "$label" in *[!a-zA-Z0-9_-]*|'') exit 2;; esac
qk="/Users/asad.ali/Quantum-Kaggle"
native="$qk/.venv/bin/python"
official="$qk/research/chem_brot7_20261112/.venv/bin/python"
pkg="$PWD/product_rows/release/$label"
work="$PWD/product_rows/release_checks/$label"
export PYTHONPATH="$qk/local_team/dqi_arch/mac_runtime:$qk/data/competition/verifiers"
export PYTHONDONTWRITEBYTECODE=1
guard=(arch -arm64 "$native" local/guard.py)
"${guard[@]}" "logs/stage_${label}.log" 1000 350 60 arch -arm64 "$native" product_rows/stage.py "$tag" "$point" "$label"
"${guard[@]}" "$pkg/build.log" 1200 450 90 arch -arm64 "$native" "$pkg/rebuild.py" --output "$pkg/circuits" --source-output "$pkg/sources"
"${guard[@]}" "$pkg/proof.log" 950 330 110 arch -arm64 "$native" "$pkg/verification/prove_loader_branches.py" "$pkg/sources" "$pkg/submission.npz" "$pkg/all_branch_proof.json"
"${guard[@]}" "$pkg/layout.log" 800 270 60 arch -arm64 "$native" product_rows/gate_layout.py arrange "$label"
"${guard[@]}" "$pkg/official_verify.log" 2800 1550 150 arch -arm64 "$official" -m dfthcsos.verify "$work/flat"
"${guard[@]}" "$pkg/official_verify_salt1.log" 2800 1550 150 arch -arm64 "$official" -m dfthcsos.verify "$work/flat" --salt 1
"${guard[@]}" "$pkg/official_verify_saltpro3-sector-20261118.log" 2800 1550 150 arch -arm64 "$official" -m dfthcsos.verify "$work/flat" --salt pro3-sector-20261118
"${guard[@]}" "$pkg/kme_verify.log" 3100 1600 150 "$qk/tools/kme.sh" dfthcsos "$work/flat" --threads 1 --no-cache
"${guard[@]}" "$pkg/rebuild.log" 1100 400 90 arch -arm64 "$native" "$work/clean/rebuild.py" --output "$work/clean/circuits" --source-output "$work/clean/sources"
"${guard[@]}" "$pkg/six_conditions.log" 850 300 60 arch -arm64 "$native" product_rows/gate_layout.py first6 "$label"
"${guard[@]}" "$pkg/overlap.log" 850 290 70 arch -arm64 "$native" product_rows/final_overlap.py "release/$label"
