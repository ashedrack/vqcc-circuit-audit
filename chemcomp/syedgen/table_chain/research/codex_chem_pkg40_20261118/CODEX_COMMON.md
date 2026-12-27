# Common brief for the two Codex chemistry tasks (read this first)

Copyright 2026 Syed Asad Ali. Licensed under Apache-2.0. Credits: Syed Asad Ali, working with a team of AI agents (GPT-6 Astra Pro, Gemini 4 Argon, Fable 5.2, Mythos 5.2 and Opus 5.5), with Claude Science supporting the research.

Written 18 Nov 2026 by the coordinator session. Everything is on this Mac under `/Users/asad.ali/Quantum-Kaggle/` (QK below). There are two tasks, each in its own file and its own sub-folder: `TASK_SAFE_ARM.md` and `TASK_CODED_ARMS.md`. Work on your own; do not wait for approval between steps. Report measured numbers only.

## 1. Goal and reference numbers
Build our own chemistry package (task `dfthcsos`, FeMoCo) that costs less than our current own package, and if possible less than the best public one, using only our own data.
- Official cost = lambda_eff x T x Q, lower is better. T = 2 x (loader Toffolis per pass) + 6,662; Q = 427. Verifier: `QK/data/competition/verifiers/dfthcsos/verify.py` (read its docstring first).
- Our best own package, **package38**: 295,050,700.41 (lambda_eff 46.941933, 4,029 per pass, T 14,720, Q 427, both errors at the 19.99999 mHa cap). Loaders: 291, 286, 286, 286, 263, 263, 263, 263, 261, 263, 261, 263, 259, 262, 259.
- Best public cost: 294,636,928.59 (4,022 per pass).
- Owner's caps: error_1 and error_2 at or under 19.99999 mHa (error_2 squared at or under 400 mHa^2), E_gap above 3.914898, every loader within 128 qubits.
- Break-even lambda_eff by loader layout [computed]:

| Toffolis per pass | T | beats package38 below | beats the public below | layout |
|---|---|---|---|---|
| 3,995 | 14,652 | 47.1598 | 47.0937 | parity codes on batches 3-14 plus relations |
| 4,007 | 14,676 | 47.0827 | 47.0166 | parity codes on batches 3-14, no relations |
| 4,029 | 14,720 | 46.9419 | 46.8761 | package38 today |
| about 4,065 | 14,792 | 46.7134 | 46.6479 | bit-0 code only, no parity codes [inferred count]; both are below the floor in section 4, so this layout can never win |

## 2. Hard rules
1. **Own data only.** No file under `QK/research/public_check_*`, no public notebook output, and not package39 may be used as a base, tree, weights, start point, target or projection. Put a hard guard in every build script that aborts if an input path lies under `public_check` or `package39`. Public files may be opened only by the final overlap report (condition 7 in section 7). Reason: today another agent built "package39" from a public table (73 % of its angle words and the whole tree were the public file's) and labelled it "own". It is held: `QK/research/chem_codes_20261113/codes_b3/package39/HOLD_PUBLIC_DERIVED.md`.
2. **No Kaggle.** Run no `kaggle` command. Submit, push and publish nothing. Build no stacks and touch nothing under `QK/artifacts/`.
3. **Your own folder.** Each task works only in its own sub-folder of `QK/research/codex_chem_pkg40_20261118/` (`safe_arm/` or `coded_arms/`). Copy any script you want to change into it first. Never edit or delete files elsewhere; other agents use them. The only other place a task may write is its own final package folder (named in the task file).
4. **Mac limits.** `nice -n 10`, one job at a time per task, BLAS and OMP threads set explicitly. If both tasks run at the same time, each uses at most 2 cores; a task running alone may use 4. No Colab, no cloud, no GPU job. If a single job would run longer than about 30 minutes, stop and write that down instead.
5. **Python.** Native arm64 only: `arch -arm64 QK/research/chem_brot7_20261112/.venv/bin/python`. For the official verifier set `PYTHONPATH=QK/local_team/dqi_arch/mac_runtime:QK/data/competition/verifiers`.
6. Never relax a gate or a check. If a check blocks you, say why and stop that arm.
7. Label every number [measured] (script + log), [modelled] or [inferred]. Keep `NOTES.md` in your sub-folder as you go, with times from `date` (PKT). Put the copyright line above on every new text file.

## 3. What exists (read before running anything)
- **package38**: `QK/research/chem_codes_20261113/codes_b3/package38/` (`submission.npz` sha256 ead5e12ace0d7f7b..., `circuits/`, `compiler/`, `plans/`, `rebuild.py`, `manifest.json`). How it was built, its codes and its one-body repair: `QK/research/chem_codes_20261113/codes_b3/NOTES.md` and `RESUME.md`.
- **Tools written by another agent** in `QK/research/antigravity_kit2_20261117/` (our own code; read it, do not trust its comments):
  - `own_d1_residue_repair.py`: helper re-gauge, a small continuous excursion, a block-coset rounder for the "D1" code layout, a discrete coset residue repair, and `SchurActiveFaceEngine` (line 599), a weight refit that pushes sign mixing to zero. **Its `--base-npz` default is a public file: never run it with the default.**
  - `compile_real_d1_table.py`: compiles the 15 loaders of a table and proves them.
  - `build_and_verify_pkg39.py`: assembles a package and runs six gates. Reuse the gate logic, not its inputs.
  - `task1_gd1_audit_and_relax.py`: audits our own coded tables and runs pure-error coset rounds.
- **Our own coded ("D1") tables, their tree and their full record**: `QK/research/chem_d1_finish_20261116/` (`NOTES.md` sections 0, 2 and 4, and `RESUME.md`). Tables: `work/T06_e5000p.npz` (sha d15da01186cfb07d...), `work/T06_p1.npz`, `work/T06_imp.npz`, `runs/d1fin/box/work/LT06v_c2_cd.npz` (sha 38da1f73e1ddc737...). Tree: `data/frame_bfs.npz` (sha 8f70ccab06c1a2e3...). Our own continuous fit: `QK/research/chem_d1_gpu_20261116/data/cf1_E315.npz`.
- **Floor check**: `QK/research/chem_lambda_floor_20261118/NOTES.md` and `lam_floor_check.py` (run as `python lam_floor_check.py name=/path/to/submission.npz`).
- **Verifiers**: official, `python -m dfthcsos.verify <dir> [--salt <s>]`; Rust, `QK/tools/kme.sh dfthcsos <dir> --salt <s>`. `<dir>` holds `submission.npz` and `angle_k_0.kmb` to `angle_k_14.kmb`.

## 4. Facts we measured (use them as targets)
- **Hard floor:** K = E_upper - ecore + 113 x beta_1 = -559.132473 Ha is the same for every table, and E_gap = K + 2 nu + (1/2) sum W^2 (nu = sum of the magnitudes of h1_prime's negative eigenvalues; this reproduces the verifier to 9 digits). So lambda_eff > sqrt(-K x 3.914898) = 46.7862 for every accepted table.
- **Slack above the floor, in Lambda** = positive eigenvalues of h1_prime + sign mixing (lambda_h2 - (1/4) sum W^2):
  package38 1.1773 + 0.6872 Ha (0.333 % above the floor); best public table 1.4751 + 0.2178 (0.302 %); the held package39 1.4611 + 0.0000 (its refit removed all sign mixing at the cap).
- package38 with its sign mixing removed and the rest unchanged would be at lambda_eff 46.8846 = 294,690,248 at 4,029 per pass [computed].
- **Our coded tables were closed on 16 Nov** (`chem_d1_finish_20261116/NOTES.md` section 4): at fixed words the pure-error floor was already above 400 mHa^2 before any parity code (403.85; 402.96 after an error-only polish; 402.30 after later coset rounds), and 408.2 after the parity codes on batches 3-14 (407.72 after later coset rounds). Their lambda_eff sat at 47.045 to 47.054 with error_2 at 20.29 to 20.32 mHa, and pushing the error down cost lambda steeply: 1.35 mHa^2 less error for 0.17 more lambda_eff.
- The same notes price the codes: parity on batch 1 costs +36.7 and on batch 2 +28.4 units of the joint objective J; on batches 3-8 between -0.4 and +3.1 each. One unit of J is worth about 0.054 of lambda_eff.
- Loader counts proven on a coded table of ours that fails accuracy: 291, 286, 269, 268, then 263 x 11 = 4,007 per pass.

## 5. Intel from a forum thread by a computational chemist (18 Nov), with our checks
His five controlled tests, all negative, and a commenter's bound. Forum numbers are leads; the label says what we checked.
1. **Seed grouping by exchange integrals.** Better starts (seed error_2 791.11 -> 705.89 / 695.96 mHa) but after a 5,000-step fit the control is ahead (34.60 against 34.96 / 35.34); the head start is gone by step 1,000 [forum, not re-measured]. Direction: do not regroup seeds.
2. **Givens-tree choice.** The expected rounding error is linear in the orbital masses, which are nearly uniform for FeMoCo; the default log-depth tree is within about 1 % of the local optimum. Naive 8-bit rounding: 192.7 -> 187.6 mHa with a searched tree (-2.7 %) in-sample, 193.1 against 193.6 held-out (no gain) [forum]. Ours: a searched tree on the 4,007 layout came out 5.57 % worse, and the codes do not depend on the tree [measured by another agent today]. Direction: keep our trees.
3. **More bits per angle.** Going from 8 to 9 bits raises the state-preparation temporary qubits from 303 to 606 [forum; agrees with our cost census]. Direction: stay at 8 bits.
4. **Angles per loader (J).** Same table, generic builder: J = 3 342.1M, J = 4 330.9M, J = 5 about 331M, J = 6 334.3M [forum; our census agrees]. Direction: keep J = 5.
5. **Is Lambda reducible?** Refits of published continuous fits at error_2 <= 14.5 mHa give Lambda 286.8 to 287.6 and lambda_eff 47.24 to 47.30 across several shapes. A stronger cancellation penalty inside the fit cut the sign mixing measure from 5.06 to 0.52, but error_2 rose to 15.54 mHa and refitting back gave lambda_eff 47.61, worse than 47.24 [forum, not re-measured]. Direction: no new continuous fit with a stronger penalty; remove sign mixing at the final refit instead.
6. **Commenter's hard floor.** lambda_eff^2 >= -K x E_gap, so lambda_eff > 46.786 for any accepted submission; the best public table is about 0.3 % above it, with its remaining slack in h1_prime's positive eigenvalues (about 1.5 Ha) and a little sign mixing [forum; **verified by us**, section 4, with our own table's numbers].
7. **His conclusion.** On the 8 x 143 x 44 coded-word design the tunable levers are exhausted; lambda_eff has almost nothing left; further gains have to come from T or Q, that is loaders, the formula or the shape [forum; consistent with our numbers].

How this maps to the two tasks: lambda has at most 0.33 % left for us, and the measurable part of it is our sign mixing (safe arm). The T lever inside today's design is the coded layout, 4,029 -> 4,007 or 3,995 per pass (coded arms).

## 6. Closed levers: do not spend time on these
Seed regrouping, tree search, more bits per angle, another J, a stronger cancellation penalty inside a continuous fit, 7-bit words, and any new continuous fit (no GPU in these tasks).

## 7. A package counts only if all of this holds
1. All 30 loader branches proven (forward and reverse), phase-clean.
2. Official `dfthcsos.verify`, default salt: PASS.
3. Official verifier at `--salt 1` and one salt of your own: PASS.
4. Rust verifier: PASS with the same score to the last digit.
5. A clean-directory rebuild reproduces all 15 circuit files byte for byte.
6. The owner's caps hold (section 1).
7. Overlap report: the share of identical angle words and tree edges against every `submission.npz` under `QK/research/public_check_20261115/`. Expect about 1 % of words and a few edges, as for package38. Anything higher is a failure.
A passing package uses the same folder layout as package38, plus `PROVENANCE.md` listing every input file with its sha256.

## 8. Report
When you finish, or after about three hours, write `REPORT.md` in your sub-folder: one table of the stages you ran with their measured numbers, then what failed and why, in plain words. The coordinator re-runs the official verifier and the overlap check on anything you build before it is used.
