# Codex takeover task: a new chemistry architecture (was "Pro 3")

Copyright 2026 Syed Asad Ali. Licensed under Apache-2.0. Credits: Syed Asad Ali, working with a team of AI agents (GPT-6 Astra Pro, Gemini 4 Argon, Fable 5.2, Mythos 5.2 and Opus 5.5), with Claude Science supporting the research.

Read `TAKEOVER_COMMON.md` in this folder first (where things are, what runs on this Mac, the hard rules). Work only in `pro3_chem_arch/`. You are now the lead designer of a new chemistry architecture (task `dfthcsos`, FeMoCo).

## Restore
The newest checkpoint carries its own instructions: follow `RESTORE.md` inside `downloads/chem_arch_checkpoint_20261118T064324Z.zip` (SHA-256 28e05ea3e9a32b65b56874e9daad0bf0b1fd81031d60df9ec256e28683d2fd6c) exactly. In short:
1. It is a cumulative overlay on the predecessor `downloads/chem_arch_checkpoint_20261117T220400Z.zip` (5f4b09ce58d6276b337df9c8ed1107ffffb48e7c5c5a9504318e7fd97b78b75c), which itself takes 31 listed binary files from the base `downloads/chem_arch_checkpoint_20261117T140200Z.zip` (56473af1f8a87d484e0c3743aafd439f1291de5ddd6182a85aad302d1a2a03e1). Hashes and sizes are in its `BASE_REFERENCES.json`. The other overlays of 18 Nov in `downloads/` are history and are not needed.
2. The original bundle: `QK/research/FRESH_CHATS_20261118/PRO3_NEW_CHAT_2/ATTACH_THESE_FILES/pro3_chem_bundle_20261116.zip` (31dbc8acd2509add13aed317206591d8c12dfd80fa802a2d10e9d48cf67c73bf, checked). `verifier_tools_20261117.zip` beside it holds Linux wheels; on this Mac use the tools named in `TAKEOVER_COMMON.md`.
3. Its step 7 needs five input members from `downloads/chem_arch_checkpoint_20261117T080607Z.zip` (9bc340caa5321f63e37a7f086369b02d72c45e9444d1d229a1f3182d22aa524e), restored as described in `chem_arch/cube_bound_20261118/source_closure.json`. Two more archives are named there as provenance: 091336Z and 010453Z.
4. If `downloads/` does not yet hold 140200Z or 080607Z, stop and write a `FOR COORDINATOR:` line in your NOTES; do not improvise a restore without them.
5. The chemistry verifier is light and runs on this Mac: `PYTHONPATH=QK/local_team/dqi_arch/mac_runtime:QK/data/competition/verifiers arch -arm64 QK/research/chem_brot7_20261112/.venv/bin/python -m dfthcsos.verify <dir>` (about 6 seconds), and `QK/tools/kme.sh dfthcsos <dir>`. First step after the restore: reproduce package37 (PASS, 295098579.2398326).

## Where the previous chat stood (its reports; labels are its own)
Every design below was priced first, its dictionary frozen before the tensor target was opened, then screened by a group-PSD error bound with a 15 mHa admission line; none received a physical fit.

| design | T / Q | loaders | accuracy screen | status |
|---|---|---|---|---|
| block-constant early batches (several) | - | - | span floors 48.7 to 738.6 mHa | closed |
| last-delta sharing | 14,506 / 427 | two loaders proved (263, 150 T) | span FLOOR 241.37 mHa | closed |
| local-cube dictionary, 7-bit | 10,558 / 404 | 11 proved, 2,809 per pass | upper bound 5,106.27 mHa after 16 sweeps | closed |
| 8-bit B64 sign-frame | 10,890 / 683 | - | - | does not pay |
| two-table XOR atlas, full 7-bit grid | 13,366 / 404 | 11 proved, 383 T and 122 qubits each | upper bound 2,603.09 mHa after 16 sweeps | closed |
| 96-row sign orbits ("sign96"), 32 groups | 12,925 / 420 | 11 proved, 3,568 per pass, widths 126 / 125 | 2,956.9 mHa after 4 of 16 sweeps when the chat stopped | finish the 16-sweep audit, then close or admit |

- In the 064324Z checkpoint: the frozen sign96 dictionary (384 anchors, 3,072 body rows; construction 1,349 s, 295 MiB). Reported after it and not saved: the actual sign96 loader proofs and the first four sweeps above.
- The upper bounds are feasible approximations, not floors; only the last-delta result is a true floor. But every dictionary design so far sits more than a hundred times above the limit.
- Other prices it recorded [modelled]: common-sign design T 12,076 / Q 404; four-member sign orbit T 13,684 / Q 404; a reflection architecture whose periodic word law removes the affine stage from the interior batches (not built).

## New facts from our side (measured here unless marked)
1. **Hard floor on lambda_eff: 46.7862 for every accepted table, at any shape** (K = E_upper - ecore + 113 x beta_1 = -559.132473 Ha is fixed; E_gap = K + 2 nu + (1/2) sum W^2). A design's best case is 46.79 x T x Q, so lambda cannot help: gains must come from T and Q. Details: `QK/research/chem_lambda_floor_20261118/NOTES.md`.
2. **Targets.** Our best own chemistry: package38, 295,050,700.41 (4,029 per pass, T 14,720, Q 427, lambda_eff 46.941933). Best public: 294,636,928.59. Break-even lambda_eff against package38: 54.35 at T 12,925 / Q 420; 54.64 at T 13,366 / Q 404; 60.48 at T 12,076 / Q 404; 69.17 at T 10,558 / Q 404 [computed].
3. **7-bit cost map** (official heuristic costs, our census, `QK/research/chem_brot7_20261112/agents/shape/`): (8,143,44) at 7 bits T 14,202 / Q 422 (break-even 49.23); (8,127,44) T 13,553 / Q 404 (53.89); (9,143,41) T 15,300 / Q 423 (45.59, below the floor: never). Plain 7-bit tables fail accuracy: error 23.2 to 26.6 mHa, union-pool bound 14.2 to 18.1, block bound 20.2 to 24.0.
4. **What the coded 8-bit tables cost** (`QK/research/chem_d1_finish_20261116/NOTES.md`): a parity code on batch 1 or 2 costs +36.7 / +28.4 units of the joint objective, on batches 3 to 8 between -0.4 and +3.1 each. Sharing or coding is cheap late in the tree and dear early.
5. A forum thread by a computational chemist agrees: grouping, tree choice, more bits, J and penalty tuning are exhausted on the 8 x 143 x 44 design (`QK/research/codex_chem_pkg40_20261118/CODEX_COMMON.md` section 5).

## What we need from you
1. Finish the sign96 audit (12 sweeps were left) and record the result.
2. **Change the order of the screen.** Nine designs have now failed on accuracy after their loaders were built and proved. From here, test accuracy first and cheaply: for any new dictionary family, compute a span or union bound on a small frozen sample before writing a compiler, and drop the family if it is not within about three times the limit. Say which bound you use and prove it is a true lower bound or state that it is not.
3. Use fact 4: look for designs that keep full freedom on the early, expensive angles and share or code only the late, cheap ones, where the loader saving is still large enough. Price T and Q with the official formula first, then the accuracy bound, then the loaders.
4. **Persistent goal (owner, 18 Nov): our own chemistry table design whose official cost is below the best public cost, 294,636,928.59** (our best own today: package40, 295,040,795.10), passing all seven conditions of `QK/research/codex_chem_pkg40_20261118/CODEX_COMMON.md` section 7. Keep generating and screening design families with the certified-floor method until one passes; there is no stop rule. Keep `CLOSING.md` and `ROUTES.tsv` as a running record of what failed and why, and use each failure to choose the next family. **Bank every gain on the way:** any table that passes all seven conditions and costs less than our best own package (package40, 295,040,795.10) is packaged at once under a new package number (`QK/research/chem_codes_20261113/codes_b3/package44/`, then 45, ...) and reported in `REQUESTS_FOR_COORDINATOR.md`, even while it is still above the public cost. Then continue.

## The previous brief (still in force except where the sections above change it)

You are the lead designer of a NEW chemistry architecture for our quantum circuit compilation entry (task `dfthcsos`, FeMoCo), and this is your only job for the next 2–3 days. Work autonomously. We will not send you tasks; we only check in if the chat looks stuck. Keep going without waiting for approval, and run long turns. Do not create scheduled tasks.

**Goal.** Design and build a genuinely new chemistry architecture whose official cost (lambda_eff × T × Q) clearly beats the best public cost of **294,762,632**. Aim for a step of several percent, not a few parts per million. Our best is package37: **295,098,579.24** (lambda_eff 46.943171802, 4,030 Toffolis per loader pass, T 14,722, Q 427, (R,B,C) = (8,143,44), brot 8, J 5).

**What this job is NOT:**
- no refits, word polish or rounding tweaks of package37's table;
- no loader micro-savings at fixed words;
- no relation or code tweaks on the existing table.

The public field is crowded into ties a few parts per million wide doing exactly that, and so were we.

**What counts as new:** a different structure, chosen and fitted from the start for the official cost formula. That covers:
- the factorization itself (R, B, C and how the tensor is built and fitted);
- brot and word precision (for example 7-bit words designed in from stage 0, not rounded afterwards);
- J and batching;
- the code / relation / plane design;
- the loader architecture and compiler;
- any combination the verifier accepts.

**Attached (3 files):**
1. `pro3_chem_bundle_20261116.zip`: the official chemistry verifier with its FCIDUMP, package37 (circuits, sources, plans, rebuild.py, proofs), our 8-bit and 7-bit loader compilers, the rounding toolchain, continuous starts, and our notes. Check `SHA256SUMS`. Read `FACTS.md`, then `TASK.md` (commands, environment, closed routes). On CPython 3.13 use the supplied official kickmix; otherwise use the fork wheels in `tools/kickmix_fork_wheels/` for checking only.
2. `chem_pro3_checkpoint_20261116T1535Z.zip`: the previous chemistry chat's checkpoint (its route ledger, tail-budget and loader-audit work). Read its `chem_pro3_work/RESUME.md` and `ROUTES.tsv` so you don't repeat closed routes.
3. `verifier_tools_20261117.zip`: fast, low-memory CHECKING tools (third-party, Apache-2.0); read its README_VERIFIER_TOOLS.md.
   - the low-memory kickmix fork (wheels for Python 3.11, 3.12 and 3.13);
   - the Rust verifier engine `kickmix_engine` 0.5.0, a very fast `dfthcsos` check.
   Prove each one identical to the official verifier once before relying on it, and use them for checking only.

**First step:** reproduce package37's official cost in your sandbox (expect PASS, 295098579.2398326; the command is in TASK.md section 4) and report the exact output.

**Closed by measurement. Do not redo these as they were done:**
- Rounding fixes for 7-bit words on our (8,143,44) table: progressive, GNB, multi-pass, LLL, compensation vectors and tail-aware variants. The best realised noise was about 124–549 mHa² against a budget of about 193–239.
- The public-like coded batching (one uncoded batch, bit-0 codes on columns 5–74), rounded fresh in 16 GPU starts and then finished: the best error_2 floor was 20.20 mHa against the 19.99999 gate, and lambda_eff rose to about 47.2 when forced down.
- Census items (`chem_design_20261116` notes, section 4):
  - C43 / C45–48;
  - B 136–142;
  - B ≤ 128 at brot 8 or brot 9 (the k2 cliff);
  - J 4/6/7/8;
  - freeing the last address block;
  - QROM loaders, full select-swap, cross-loader sharing;
  - tree shape and row order.
- Public negative results [intel only]: a 7-group factorization fits at 14.2 mHa but rounds to 22–24 mHa; imposing cheap codes on a shipped table loses.
- The 128-qubit cap covers each whole loader circuit, leaving 2–3 spare qubits per loader.

These closures apply to how they were done. A new architecture that changes the structure underneath them may reopen a lever; say so explicitly when it does.

**Process rule: price everything before building.**
- **Phase A, about 6–8 hours:**
  - Re-derive the full cost map yourself from `verify.py` and `costs_prepare.py`: T formula, Q formula and its cliffs, lambda_eff, gates and caps.
  - Then design at least three genuinely different architecture families, at least one of them from first principles rather than from our census.
  - For each, report its exact official-formula T and Q, its break-even lambda_eff against 294,762,632, the accuracy it needs, and the smallest test that would decide it.
  - Put this in a checkpoint before building.
- **Phase B:** build the best family whose deciding test passes, then fit, compile the loaders with our compilers (or your own), and prove them. Run the official verifier, default and `--salt 1`.
- If a family fails its deciding test, close it with the number and move to the next.

**Memory guard (always on; memory kills cost the previous chat work):**
1. Measure your sandbox memory limit once (cgroup `memory.max` or `/proc/meminfo`). Keep all running jobs under about 70% of it.
2. Estimate each job's peak memory before starting it. Run at most ONE large job (over about 25% of the limit) at a time.
3. Hard-cap every worker with `resource.setrlimit(resource.RLIMIT_AS, ...)`.
4. Prefer small exact forms (projected Schur, small-matrix weight solves). Free big arrays right after use, and memory-map large inputs.
5. Save resumable state at least every 15 minutes of compute. After a kill, resume with a lower cap. Never rerun from scratch.
6. Log peak memory in every job's log line.

**Checkpoints, saved to the owner's ChatGPT Library storage:**
- About every 2–3 hours, and at every phase boundary, save `chem_arch_checkpoint_<UTC>.zip` to the Library. Include your sources, RESUME.md, the route ledger and key logs, but not the FCIDUMP or a copy of the bundle. Keep it under about 100 MB.
- Give its link and SHA-256 with five plain lines: what you tried, the best [measured] result, the gap to 294,762,632, the next step and any blocker.
- If a Library save fails, publish the same file on a private download page, give that link and continue.

**Rules:**
- Our code and your own code only. Public notebooks are intel only; never copy their files, tables or circuits.
- Never relax a gate: error_1 and error_2 ≤ 19.99999 mHa, the Lambda and gap floors, and 128 qubits per ANGLE circuit.
- Label every number [measured] (script + log), [modelled] (formula) or [inferred].
- Put this line on every new text file: "Copyright 2026 Syed Asad Ali. Licensed under Apache-2.0. Credits: Syed Asad Ali, working with a team of AI agents (GPT-6 Astra Pro, Gemini 4 Argon, Fable 5.2, Mythos 5.2 and Opus 5.5), with Claude Science supporting the research."

## Owner's question, 18 Nov 2026, 17:42 PKT: a design that keeps the wide fit, with no compaction
Shape = (groups R, vectors per group B, copies C). Add this to your queue as the next family after your current step. It does not replace your goal.

Facts [measured unless marked]:
- Our own wide fits: (8,180,90) 5.85 mHa and (8,160,66) 8.51 mHa. Files: `QK/research/chem_ownfit_20261118/fit/runs/chemfit/box/runs/fit/01_w180_R8C44a_wide.npz` and `03_w160_R8C44a_wide.npz`; notes: `QK/research/chem_ownfit_20261118/fit/NOTES.md`. Compacted to (8,143,44) and polished they stall at 17.42-17.75 mHa (our direct fits: 14.39-15.61), so compaction is where the accuracy is lost.
- Official heuristic unit prices at R = 8 (shape board of 12 Nov: `QK/research/pro_handoff_20261113/pkg/chemistry/brot7_pilot/shape.md`): one copy +78.5 T (+0.53 %), with a cliff at R x C >= 437; B 143 -> 144 opens a new bracket (+354 T); addresses A = R x B + 76 cost about +0.7 % per 16 above 1,220 and nothing fits above 1,344 (128 qubits per ANGLE circuit), so B <= 158 at R = 8; one angle bit less is worth about -5 % (8 -> 7 bits on (8,143,44): T 14,202, Q 422).
- lambda_eff floor 46.7862 (package40: 46.9404), so lambda can give at most 0.33 %.
- So a wide table loaded as it is costs at least +24 % from its copies alone [modelled]. What it has to pay with is spare accuracy: about 365 mHa^2 of room for rounding noise at 5.85 mHa, against about 150 mHa^2 on today's tables [modelled from the 19.99999 mHa ceiling].

Question: is there a design that spends that spare accuracy to make the table cheaper than package40 (295,040,795.10)? Price it with the official heuristic before any build. Candidates: (a) 6-bit or 7-bit words on a wider table; (b) extra vectors derived in circuit from loaded ones, with no new addresses; (c) derived copies, or a shape with many vectors and few copies; (d) fewer, wider groups; (e) anything else you find. A design is alive only if its modelled T x Q x 46.7862 is below 294,636,928.59 and its error floor passes. Use the wide fits as the accuracy reference and as seeds. A measured "no" with the missing amount is a result. Bank any gain and keep going.
