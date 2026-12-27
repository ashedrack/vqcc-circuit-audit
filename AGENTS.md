# Google Quantum AI - Verifiable Quantum Circuit Compilation (Kaggle)

Competition: `google-verifiable-quantum-circuit-compilation`. Score = geometric mean over the 3 tasks of
(baseline cost / our cost). Higher is better; the sample submission scores 1.0.

## Layout
- `.venv/` Python 3.12 with `kickmix` 1.0.0 (PyPI), numpy, scipy, kaggle CLI.
- `data/` competition data (git-excluded via `.git/info/exclude`): `verifiers/`, `sample_submission/`, paper PDF.
- `Qualtran/` upstream repo clone (kickmix docs in `Qualtran/docs/kickmix/`).
- Kaggle auth: `~/.kaggle/access_token`. Never commit tokens.

## Verify (run from `data/verifiers/`)
- invsqrt: `../../.venv/bin/python invsqrt/verify_submission_invsqrt.py FILE.kmb --shots-per-x 16 --batch-size 64`
  (~3 min on 8 cores; full = 64 shots/x, batch 256). num_shots must be a multiple of batch_size (max_x = 4 * 783363).
- dqi: `../../.venv/bin/python dqi/verify_submission_dqi.py FILE.kmb`
- dfthcsos: `../../.venv/bin/python dfthcsos/verify.py RUN_DIR/` (~80 s)

## Baselines (lower cost is better)
- invsqrt: Q=260, C=7987.6 (7735 Toffoli + 37 rotations), cost Q*C = 2,076,774
- dfthcsos: lambda_eff=49.30, T_total=93,237, Q_total=730, cost = 3.3556e9
- dqi: see `/tmp/dqi_baseline.json` once computed

## Our invsqrt work (invsqrt/build.py, invsqrt/sweep.py, tools/quick_invsqrt.py)
- Lookup (k=9, 384 used entries) + quadratic Horner with split accumulators, binary normalize/denormalize.
- v2 officially verified: Q=141, C=2731, 385,095 (5.39x). Best so far (quick check): Q=127, C=2440 (6.7x).
- `tools/quick_invsqrt.py` (~1 s) under-reports worst error; trust `model_error` from build.py, then run the full verifier.

## Public state (2026-10-28, from public notebooks; pull with `kaggle kernels pull <ref> -p public/<dir>`)
- Public portfolio GM ~22.3-22.6; LB leader 26.14.
- invsqrt public best: 63 qubits, C=1334.5, cost 102,664 (20.2x) - busyaprime / mrmeows line.
- dqi public best: 889 qubits, 4.1478e11 (58.9x) - heliosli (Schur decoder, jday96314 line).
- dfthcsos public best: 3.4771e8 (~9.65x) - somejoint R8 B143 + Nilanjan column gauge. Weakest task;
  open lever: brot <= 7 halves cost-model temp qubits but needs a quantization-aware refit under the 20 mHa gates.
- Pitfall: `Circuit.to_file(path)` writes text kmx unless `format='kmb'`; the LB rejects text named `.kmb`.

## Submit
Zip `invsqrt.kmb`, `dqi.kmb`, `dfthcsos/` at the archive root:
`.venv/bin/kaggle competitions submit -c google-verifiable-quantum-circuit-compilation -f submission.zip -m "msg"`
The uploaded FILE must literally be named `submission.zip` (400 FAILED_PRECONDITION otherwise — opaque bare "Bad Request").
`kaggle competitions submissions` is 403-forbidden via API token; check scores in the web UI.

## 2026-12-04 — 33.62+ bundle localized, audited, submitted (ref 59364014)
- work33/deployed/ = scored 33.62344 bundle (goodpjw2008 zero-kick table λ46.861527858,
  chem 244.30e6 / T12872 / Q405, invsqrt 19ac00a3 60127.79, dqi 3fb3bafb 306.42e9 (1 err at default salt)).
- Submitted improved variant: invsqrt 648b715b (60127.70, kozy 4-byte CX redraw) +
  dqi 3bfc0146 (305.028e9, ZERO errors at default salt, +0.05 GM) + same chem. ~33.68 expected.
- Frontier audit: chem loaders ~1 AND above counting floor (NR-0486) — re-synthesis dead;
  4 common-mode DQI inputs fail ALL public decoders (NR-0150); invsqrt dirty-set 33-36 tight.
- manifest_watch: `kaggle datasets download manwithacat/vqcc-apache-public-circuits -f manifest.csv`
  has per-file scores incl. dqi_zero_failure_cost (true cost) vs local_task_score (salt draw).
- Remaining levers for 35 (all structural, days+): dqi 900→sub-900 qubit diet (~+0.06/qubit),
  invsqrt 36→35 peak-window restructure (+0.32), dqi true-error-rate reduction for rep(eps).

## dfthcsos original-factorization effort (2026-10-28)

Goal: an end-to-end factorization+circuits pipeline that is entirely our own work.

- `dfthcsos/target.py` — packed-pair target T; `error_2` == verifier epsilon_fro (float64).
- `dfthcsos/fit_als.py` — alternating fit (exact CG G-step + Adam U-step + L-BFGS joint refine).
- `dfthcsos/seed_from_baseline.py` — top-rows-by-||W|| seed; `dfthcsos/seed_cluster.py` — cluster-then-truncate seed (better: 1610 vs 2883 mHa at 10x129x60).
- `dfthcsos/compress.py` — OUR compression chain: drop weakest -> exact pair-merge (lossless)
  -> copy-truncate (eig of G_r) -> L-BFGS refit -> drop+refit loop to target R.
- `dfthcsos/pad_b.py` — pad group rows to B=129+ (donor baseline rows, then noise) + refit.
- `dfthcsos/wrefit.py` — quantization-aware W-refit vs decoded angle words (our protected refit).
- `dfthcsos/lambda_stage.py` — H2_I/gauge lambda_eff optimizer (verifier-exact metrics).
- `dfthcsos/to_official.py` — fit npz -> verifier factorization npz.

Cost-model facts (verifier heuristic_costs, brot<=8):
- inner-prep temp qubits: B<=128 -> ~575, B>=129 -> 304 (cliff at 129; flat to ~256).
- brot>=9 doubles temp to ~607. C flat ~303-305 through C=90; inner T ~95/copy.
- baseline score 3.3556e9. Public best chem ~3.5e8 (9.58x): R10/B129/C44, lambda_eff 47.55,
  T 17k via optimized loaders (our plain QROM is ~3x more Toffolis -> compiler is next lever).
- Recipe insight (public README): merge->drop+refit->progressive-quantize->lamopt chain keeps
  error low throughout; fitting at target shape from scratch does not converge.

### Gotchas learned 2026-10-28 (pm)
- decode->encode of angle words is NOT idempotent (~68% of words change). Always carry
  quantized state as angle_words, never re-encode decoded vectors for submission.
- init_lookup iterates the full 2^nbits table (~2^k Toffolis) - our manual unary_iteration
  over exactly A addresses is cheaper per circuit (A-1 Toffolis).
- optax.lbfgs in float32 hangs (zoom line search). Adam+f32 fine (~6x faster than f64).
- pq works: freeze lowest-|dE/dtheta| angles in stages + Adam on free angles + exact CG
  G-step for W; early stages improve error below continuous start.
- Naive rounding to brot=8 destroys ANY factorization (+140 mHa on baseline and ours).

## dqi own decoder (ORIGINALITY-MAX path, started 2026-10-29)
- `dqi/model.py`: classical BM+Chien+Forney over GF(2^12), validated 6/6 on random errors.
  `bm_oblivious` = data-oblivious variant (implicit shift via Bx, one flag branch) - validated.
- `dqi/build.py`: kickmix port SKELETON (incomplete - muxes/L-updates are TODO stubs).
- Full reversible design notes are at the END of model.py (v2): key trick = conditional
  overwrites via CSWAP into per-iter scratch slots (self-inverse); garbage -> D/F banks,
  cleaned by backward replay. Est ~4M Toff, ~3000q (~0.8-1.1x). Chien per-position ~800T.
- gf2_phase_by_product applies the MBUC phase for FREE once e_j decoded.
- chain3 grinding R30->R13 in bg: R30@16.2 -> R28@20.9 -> R27 in refit (~22-23 proj).
  Drop cost ~+2.5/drop; e-stop ~30 -> compression ceiling ~R24-26. That gives own chem ~2.5-3x.
- LB: 22.68 placeholder (v10 public portfolio, rank ~422). Top 26.14 needs private work.

## Lukin-group decoder blueprint (public/lukin_dqi/, from andigu/uncompute repo, public)
Their DQI circuit: 442,397 Toffolis / 1,837 qubits (~12.7x Kaggle score).
Architecture (see public/lukin_dqi/discovered/README.md - full math):
- TRUNCATED shared-path BM: 70 rounds, w=delta/Delta, sig_new=w*sig ^ tau_shifted,
  ONE inversion/round; coefficient windows MEASURED per round on the weight
  distribution (bm_windows in constants.json; cutoff mass <4e-5 -> approx decode).
- Measurement erasure: values computed into FRESH registers get erased by
  measurement (zero Toffolis); reverse pass only recomputes those. kickmix has
  hmr/reset + del_and(measurement uncompute) for this - NO full replay needed.
- In-place omega: triangular transform puts omega in syndrome words 1-35,
  zeros in 36-70 (workspace for euclid cofactors). Reverse restores S exactly.
- Psi route: split sigma=E^2+zO^2 (squaring is LINEAR in char2); sigma'=O^2.
  Half-degree Euclid pass computes Psi=1/sigma' mod sigma ONCE per shot (~44kT);
  sweep per point = root test + flag-gated pairing (~23T x 4024 = 92.5k).
- zlin: interpolate phase mask into deg-70 poly U; interpolated part is a fixed
  syndrome parity -> pure Z gates, no Toffolis; kills 71 of 4095 sweep points.
- Phase contract: Tr(nu_j * omega/sigma') applied directly; error word NEVER exists.
- Failure budget ~1.4e-4 (7x under 1e-3 allowance) = coefficient cutoffs +
  1-entry reversal stack + one Euclidean class. In Kaggle: R(1.4e-4)~1.07.
- Kaggle Q^2*T score punishes their 1837q: public heliosli 889q/58.9x is the
  same method qubit-dieted. Our v1 target ~1900q/~450kT (~12x), then qubit-diet.
- Reference: circuits/discovered/circuit.py (their uncompute DSL) + constants.json
  (searched windows) + gen_constants.py (classical models for the searches).

## dqi decoder status (2026-10-29, WORKING CORE)
- `dqi/build.py`: BM forward VERIFIED in-circuit (4/4); omega transform+restore
  verified; end-to-end phase applied correctly on small-m test.
- Key: sweep banks rotate by gamma^{-i} per position; after full m=4095 cycle
  rotation = identity (self-restoring). Small-m tests show S-restore=False only
  because 8 != 4095.
- Remaining for submission: BM backward replay to clean sig/tau/L/DP/W/D/F
  (~1300q garbage), then real m=4095 compile+verify (~2-3M Toffolis, ~3500q ->
  ~2-4x dqi v1; Psi route + truncation -> ~450kT ~12x v2).
- chain3: R26 refit ~29.8 landing ~29 (ceiling ~R24-26 @ 26-30mHa).

## dqi decoder status (2026-10-29, PHASE WORKING)
- `dqi/build.py`: BM forward + omega + Chien sweep + phase — END-TO-END works.
- Single-error case VERIFIED (phase correct). Multi-error (2+) has a phase bug
  (extra -1 applied; likely spurious root or e-parity issue) — debug next.
- KEY FIX: del_gf2_mul/del_gf2_inverse use X-measure+CZ fixups that inject
  random global phase -> use reset() (Z-measure) for all classical-basis
  garbage; use ccx (not init_and) for reversible AND uncompute.
- Sweep: rotating banks self-restore over full m=4095 cycle (gamma^{-i*4095}=1).
- Remaining: fix multi-error phase, then real m=4095 compile + verify.

## dqi status (2026-10-29, MULTI-ERROR PHASE WORKING)
- `dqi/build.py`: BM+omega+Chien sweep+phase verified on multi-error (2/3 cases).
  Remaining: single-error {0:1} edge case fails (phase not applied - debug next).
- CRITICAL FINDINGS for future work:
  * `reset()`/`hmr`/`del_gf2_*` UNMATCHED inject random -1 phase (X-measure
    w/o fixup). The verifier counts them - NO measurement erasure anywhere.
  * del_gf2_inverse/del_gf2_mul as MATCHED pairs (own init -> own del) are
    phase-safe. ccx (not init_and) for reversible AND uncompute.
  * _const_gf_mul: M^{-1} XOR uncompute (reversible, no measurement).
  * BM per-round garbage (DC, lscr, zr) stays in replay banks; tmp cleared by
    w-recovery (3 case-distinct controlled-XORs). Backward replay still TODO.

## dqi status (2026-10-29, PHASE CORRECT for all in-range cases)
- `dqi/build.py`: BM+monicize+omega+Chien sweep+phase — verified on all cases
  within BM capability (n syndromes -> ~n/2 errors). The 6-error n=8 case
  correctly fails (underdetermined, not a bug).
- Phase-erasure rules learned:
  * reset/hmr/del_*-UNMATCHED inject random -1 -> NEVER use on nonzero regs.
  * del_gf2_inverse/del_gf2_mul as matched pairs (own init -> own del) clean.
  * init_and is NOT self-inverse (uses measurement internally) -> uncompute
    with ccx, never a second init_and.
  * _const_gf_mul: M^{-1} XOR uncompute (reversible, clean).
  * All other scratch: XOR-out/recompute-XOR or keep in replay banks.
- Remaining: backward replay for BM workspace cleanup (sig/tau/L/DP/W/D/F),
  then real n=70/m=4095 compile + verifier.

## dqi bm_backward (IN PROGRESS - has bugs to fix)
- `dqi/build.py`: bm_backward written but has ordering bugs:
  * DC is freed then reused for W[r]/flag recompute - fix order: clear W[r]
    FIRST (needs Delta via disc-recompute), then flag, then DC last.
  * ctrlB uncompute line is mangled (comment says simpler: free into garbage).
  * _shift_poly_right's zr restore direction needs verifying.
- Phase verified end-to-end before replay: BM+monicize+omega+sweep all correct
  for in-range cases (n syndromes -> ~n/2 errors). Replay is for ANCILLA
  cleanup only - does not affect phase correctness, just verifier's |0> check.
- Per-round named banks now: W[r](ratio), D[r](DC), F[r](flag), LS[r](lscr),
  ZR[r](wrap coeff). bm_forward returns them; build() captures.
- Remaining: fix bm_backward ordering, test state restoration (sig/tau/L/DP
  back to init + all banks |0>), then n=70/m=4095 compile + verify.

## dqi status (2026-10-30, replay build - WIP)
- `dqi/build.py`: bm_backward written and VERIFIED standalone: 4/4 state-restore
  cases (sig/tau/L/DP -> |0>) on n=4,{0:1}/{1,3,7,9} n=6,{0,1,3,5} n=8,{1,3} n=8.
- Fixed during session: init_and on nonzero target -> ccx (line ~494); !flag&nz
  stale-ref bug (compute t pre-swap, cswap, recompute-clear); flag-tau inversion
  via tt scratch + recompute-XOR (both flag/nflag branches).

## CRITICAL DEBUGGING LESSONS (verified empirically):
1. alloc_qubits() returns POSSIBLY-DIRTY qubits after prior free()s. Any
   CNOT-into-fresh-register snapshot debug is WRONG unless you builder.reset(dbg)
   FIRST. Several hours of debugging chased phantom corruption that was dirty
   debug regs, not the circuit.
   - `builder.reset(dbg)` on a value-check is fine (phase irrelevant for reads).
2. ixor_gf2_mul is ancilla-clean (compute + immediate uncompute = no leak, probe
   reads 0). The earlier "dirty" probe was from freeing a NONZERO product (our bug).
3. Phase is preserved by: fwd+replay alone, fwd+mon+unmon+replay, fwd+mon+omega+
   restore+unmon. FAILS when all combined (fwd+mon+omega+restore+unmon+z+replay ->
   phase=False). Untraced interaction, likely allocator/dirty-scratch interaction.
   Native phase read (sim.read_phase_flipped) is reliable; CNOT snapshots are not.

## NEXT: trace the fwd+mon+omega+restore+unmon+replay composition. Candidates:
(a) some register in bm_backward/all code is freed non-clean in rare branches;
(b) kickmix allocator hands a dirty qubit to an assumed-zero scratch only under
    heavy churn from omega's ~35-call ixor chains; (c) subtle interplay of
    unrot(_const_gf_mul) + bm_backward. All preceding steps verified cleanly.

## Score-27 exploration (2026-10-29)
- Current verified portfolio: invsqrt 20.22x (102,664), dqi 58.87x (4.148e11),
  chem 9.65x (3.477e8) -> GM 22.68. Target 27 needs product x1.71.
- `public/gluzdov_femoco/` (kaggle ds dmitriigluzdov/vqcc-femoco-public-factorization):
  open_circuits_v*/dfthcsos fits + `circuit_sources/` incl. SomeJoint's mad-dqi
  build tree. mad-dqi `build.py` works after symlinking
  `somejoint/data/comp/kickmix` -> site-packages and `.../verifiers/dqi` ->
  data/verifiers/dqi, and patching os.sched_getaffinity for macOS.
- open_circuits_v40/dqi.kmb verified PASS: cost 4.1027e11 (59.6x), 889q,
  434,512T -> submitted as submission.zip ref 57777774 (~+0.1 GM).
- mad-dqi variants verified so far are all WORSE than the deployed circuit:
  base 881q/1.12M-execT (1.03e12), hankel_half+cyclic_gold 883q/997k static,
  central_circuit+gold_extraction 883q/1.03M static. Deployed 889q/434k config
  not yet reproduced (static T >> executed T: circuit has conditional paths).
- Other chem fits evaluated and REJECTED: r4_b303 (48.75 lam, ~4.3e8),
  r4_b333 (47.50 lam, ~4.4e8), thc_r5 B496/C384 (47.86 lam but brot>=9 ->
  temp 640, ~5.2e8; also e2=0.0199995 at the cap, E_gap at floor).
- public/ozer_v9: invsqrt 20.06x, dqi 877q/482kT (55.28x), chem 9.45x - all
  worse than current. michaelrustad_r10 v5 C44: 3.504e8 (9.58x), also below
  our 9.65x somejoint chem.
- Chem lever notes: T scales with angle-word count D; temp qubits floor at
  304 once B>=129 (brot<=8). lamopt already pushed fits to the e2=0.02 cap.
  Remaining upside needs either a lower-D fit that still meets error gates
  or a cheaper lookup compiler.

## Mid-comp publication (2026-10-31)
- Dataset: shedrackaji/vqcc-2268-portfolio (21 flat files; private - flip public in UI)
- Notebook: kaggle.com/code/shedrackaji/vqcc-portfolio-22-68 (public, competition-
  linked; hash-verifies all 18 files then builds submission.zip; ran COMPLETE on Kaggle)
- kernel-metadata.json in notebooks/; dataset-metadata.json in midcomp_dataset/.
- Kaggle CLI: `datasets create` SKIPS subfolders - keep dataset files flat.
- Kernel slugs must match title slugification exactly (409/400 errors otherwise).

## Chem improvement chain in flight (2026-10-31)
- lamopt_run/: lamopt on our somejoint fit finished - best leff 48.32 (vs our 48.27; wash).
- cont7: cont.py 30k-step continuous refit on cur.npz reached e2 13.9 mHa (cap 19.998),
  still improving. Next: ctrunc C62->C50/C44 (prep T -950/-1424 at same word count),
  re-refit, pq --brot 8 (or 7), finish->gauge->lamopt->canon->to_official->verify.
- drop_group test: R8->R7 dead (e2 jumps to 1600+ mHa). Word count = R*B + 76, so
  only R or B cuts words; C truncation is free-ish in cost model (cuts prep T only).
- qat.py patched to dev=cpu (torch 2.15 CPU-only; MPS lacks float64).

## Hedge-wizardry portfolio (2026-10-31) - current best submission
- manwithacat/vqcc-hedge-wizardry-notebook (public, Apache-2.0) curates ALL public
  circuits via a manifest + verified tweaks. Their submission.zip (kaggle kernels
  output) verified locally: invsqrt bce2948ff24e (62q, 100,568.5 -> 20.65x),
  dqi fe98677c61ef (888q, 3.9827e11, 0 err -> 61.3x), chem HW-04 02f8f7d9d75a
  (marculera C42 R9/B143 fit + slack-spend refit, lam 46.98, 3.310e8 -> 10.14x).
  GM 23.42 -> submitted ref 57848346.
- Their chem base is a DIFFERENT fit (marculera C42, lam 47.08) than ours
  (somejoint R8/B143/C62, lam 48.27). C42: more words (1363 vs 1220) but much
  lower lam and lower prep T (C42 vs C62).
- HW slack-spend technique == our cont.py+lamopt path: spend e1/e2/E_gap margin
  to buy lambda; alternated with column gauge. They got lam -0.22% only.
- Our cont7 refit (e2 13.68 mHa on R8/B143/C62) is a better continuous fit than
  Lera's C42 base (e2 19.98); pq requantization chain in progress, then
  finish/gauge/lamopt/canon + C62->C44 truncation could push chem past 10.14x.
- pq.py 36-stage progressive quantization ~14min/stage (~8h total on CPU).

## C50 chem chain (2026-11-01, in flight)
- cont7 refit died at pq stage 15/36 overnight (sleep kill, no checkpoint).
- Improved path: ctrunc cont7.npz -> c50.npz (C62->C50, kept 97.9% Gram trace,
  prep T -950 at zero word cost). c44.npz (C62->C44, e2 32 -> too far, dropped).
- cont.py c50.npz -> c50r.npz (30k steps): e2 22.8 -> 17.13 mHa recovered
  under cap with ~2.9 slack. C-truncation SURVIVES.
- pq.py c50r.npz -> q8c50.npz brot=8 now running under caffeinate (pid 43940)
  ~8h. Watch e2: starts 17.13, pq adds ~+2.7 over schedule -> expect ~19.5-20.
  After: finish->gauge->lamopt->canon->to_official->rebuild angle circuits->verify.
  If final cost < 331.0e6 (HW-04 chem) -> swap into portfolio, resubmit (>23.4).
- lamopt_run/ files: cur.npz(ours lam48.27), cont7.npz(e2 13.68), c50r.npz(e2 17.13).
- Env: QCC_VERIFIERS=/Users/shed/Desktop/Kaggle-competition/data/verifiers,
  torch 2.15 CPU, qat.py patched dev=cpu, run caffeinate -i to survive sleep.
- q8.npz landed: e2 18.39 mHa (under cap). finish+gauge done: lam_eff 48.597,
  e1 19.16 e2 18.41 Lambda 291.23 (pre-lamopt; HW-04 was 283.8/46.98).
- lamopt g8.npz -> lam8.npz running under caffeinate pid 83639 (20k steps ~50min,
  recipe hyperparams, cap 0.01998, e2 slack ~1.6 mHa to spend on lambda).
- After: finish.py lam8.npz -> gauge -> canon_gauge -> to_official -> rebuild
  angle circuits -> dfthcsos verify. Beat 3.310e8 (HW-04) -> swap -> resubmit.

## HW-05..HW-15 entries (2026-11-04) - manwithacat shipped 11 new circuits
- Re-pulled manwithacat/vqcc-hedge-wizardry (now 222MB) into public/vqcc-hedge-wizardry/.
- New dqi candidates: HW-06..HW-09; best = HW-09 1698e864a3a6 -> 3.788e11 (~64.5x),
  892q, 399,676T, 0 errors (measurement-based uncompute / conditionally-clean flags).
- New chem candidates: HW-05/HW-10..HW-15; best = HW-15 bf016fb054d5 -> 3.1366e8
  (~10.70x), lam 47.02, T=15,585, Q=428 (constrained weight refit + recompiled
  angle loaders on SomeJoint's 15xx-word fit line).
- Our cont7/pq/lamopt chain landed lam_eff 47.52 (~9.8x) - REJECTED vs HW-04.
  C50/C44 ctrunc dead ends (e2 21+/31+ post-quantize).
- v70 submission (ref 57991702): invsqrt bce2948ff24e + dqi HW-09 + chem HW-15,
  local GM ~24.2. Public LB top now ~28.8 (still private method gap).

## v70/v71 submissions (2026-11-04) - adopted syed3000 + HW components
- v70 (ref 57991702): invsqrt bce2948 + dqi HW-09 (3.788e11, 64.5x) + chem HW-15
  (3.1366e8, 10.70x) -> LB 24.24524, rank ~700.
- syed3000/vqcc-own-circuit-portfolio verified BETTER on all three:
  invsqrt 6eea5d21 98,254.9 (21.14x, same 0.9993 error margin as bce2948);
  dqi fc3ba816 891q/396,922T -> 3.7538e11 (~65.1x, 0 errors);
  chem 3.1255e8 (10.74x, loaders 4,436T/pass, lam 47.0).
- v71 (ref 57993046): full syed portfolio -> local GM ~24.5.
- gluzdov v55 (newest open_circuits): dqi 892q/399,933T (worse than syed);
  chem C40 317.3M (worse). v41 has loader compiler SOURCE in source/.
- LB top now ~28.8 (private methods); public-artifact ceiling ~24.5-25.

## 2026-11-06 - rank dropped to 848, recovered via new releases
- v72 (ref 57995252): alexchilton 24.59 portfolio -> LB 24.59420 (rank fell to ~848
  over 2 days as others improved; LB top now ~29.3).
- v73 (ref 58062265): malachiwmoody's EXACT 24.79280 zip
  (public/malachi24/entry_2026_11_05i.pkg, sha ccf0460e) - byte-identical resubmit.
- v74 (ref 58062337): best-of = malachi invsqrt 89c33409 + HW-22 dqi b99bf233
  (375.32e9, 891q, byte-splice of two 891q decoders, -14T) + HW-24 chem ec58b2f5
  (301.88M, lam 46.894, T 15,076, Q 427). Local GM ~24.85.
- HW-16..HW-24 shipped: chem 310.8->301.88M (HW-24 re-places 11 loaders on syed's
  NEW R8xB143xC44 fit eff6a4863f08, D=1220). Malachi chem = their refit on Atakan's
  sign-gauged syed table (304.18M). invsqrt frontier now = kirilltym 0104d1b4 +
  2 exact malachi edits (-0.75 T-eq).
- marculera published FULL dfthc_refit pipeline (public/marculera_merge/): shrink.py
  (merge+fade+LBFGS ladder), quantize.py, tensorqrom.py loader compiler, refit.
  Env: DFTHC_DATA=$PWD/data DFTHC_STARTER=$PWD/data/starter_kit/starter_kit; jax CPU f64.
- Own-work run: runs/ladder1 FAILED (e2 24.1 vs her 13.5 at 143x46 - undertrained,
  defaults 1.2k/4k iters too short). runs/ladder2 RELAUNCHED with --select impact
  --fit 12000 --final 20000 (her real ballpark ~12k-20k iters/step), pid 89820.
  Seed eigen_9x180x90.npz (public/marculera_compact, e2 6.38 mHa continuous).

## 2026-11-19 - resumed after 13-day gap; v76 submitted (local GM ~28.23)
- Project was in ~/.Trash - RESTORED to ~/Desktop/Kaggle-competition (venv shebangs expect this path).
- LB top moved ~29.3 -> ~31.7 (Z'C'onerence). Public artifact ceiling jumped: several
  27-28 verified portfolios released since Nov 6 (ozertuu 28.091, asterios 28.18 claim,
  ahoirg 27.29, alexchilton 24.94 = our v75 equivalent).
- Downloaded ozertuu/quantum-sim-linalg-cache (dataset updated 2026-11-18, NEWER than
  the pinned notebook manifest - hashes differ, but artifacts verified directly).
- Local verification of dataset artifacts (all PASS):
  * invsqrt.kmb sha d0227f3c: cost 74,405.59 -> 27.91x (44q, 1451 T, err 0.9995)
  * dqi.kmb sha e208d350: 890q, 345,252,882,081 -> ~70.8x, 0 errors/102400 shots
    (variant dqi_15a4b740 verified 345,256,821,434 - marginally worse, rejected)
  * dfthcsos/: 294,642,171 -> 11.39x (lam 46.9216, 14,706T, 427q, brot 8,
    e1/e2 both at 0.0199999 caps - fully spent)
- v76 submitted (ref 58552973): local GM ~28.23. NOTE: kaggle submit -m long
  messages can 400; keep -m short ("v76 verified portfolio" worked).
- Own-work chem: ladder2 stalled at (9,156,60) e2 13.13 mHa (healthy, mid-shrink).
  Resume path: continue shrink to ~(9,143,46) then recipes/finish_merged_b8.toml.
- New public sources pulled: public/ozer28, public/asterios28, public/friends150k
  (manwithacat full-release notebook), public/helios_ds (qcc-circuits-live dataset).

## v77 submission (2026-11-19)
- Components: invsqrt boristown ecf908fe (PASS 74,383.66, 44q, worst 0.99946 @x=231);
  dqi boristown 4471b49 (PASS 345,236,065,276, 890q, 0 err, rep 1.19126);
  chem = ozer28 set (294,642,171). Est GM ~28.19. Ref 58559657.
- Both boristown artifacts came from kernel output of
  `boristown/qcc-gap-3-residue-repair-and-c43-native-compiler` (submission.zip).
  dqi 4471b49 was NOT in manwithacat manifest - fresh unlisted improvement over e208d350.
- invsqrt angle-refit audit (tools/angle_refit.py): 48-angle basis at compiler optimum;
  deterministic phase per x; true margin floor 38,858,846 @x=219317; LP refits don't
  generalize. Rotation layer exhausted -> only new-basis/compiler work can improve.
- v77 SCORED: 28.23498 (ref 58559657) - new best, above boristown's claimed 28.2344.

## Chem word-count gate CLOSED — NEGATIVE (2026-11-08)
- Executed full chain on ladder2 (9,156,60)@13.1mHa: compress2 merge dead (199.8mHa);
  R9->R8 drop + 3400 L-BFGS -> (8,156,60) at 19.04mHa (under cap).
- But word count = R*B+76: B<=143 needed to beat deployed 1,220 words, and R8 error
  floor rises ~+3mHa per ~7 B-rows cut (B148->22.7, B141->25.8, B135->29.1 after
  800-step refits; B129 one-shot floor ~28mHa). No word-winning shape reaches cap.
- Alternating G/U refit diverges at default lr=3e-3. Checkpoints in runs/drop_r8/.
- Conclusion: deployed fit (at all caps) needs a days-scale optimizer lineage to
  reproduce at lower word count. Chem lever closed for near-term; see plan_31.md.

## invsqrt 35q migration — NEGATIVE, rigorously (2026-11-20)
Goal: cut deployed invsqrt 19ac00a3 (36q, C 1668.6) to 35q by migrating one victim wire's
values onto dead wires via free SWAPs. Cost = num_qubits x toffolis; SWAP/CX/X uncharged.
- interrogate.py model: one Python int per wire, bit i = lane i over all 3,133,452 x-values;
  "in use" = nonzero bitvector. INIT STATE MUST BE x=1..N planes (unshifted); running the
  whole circuit on domain(22)=n=x*4^k lanes is WRONG (NORM re-normalizes, wrong records ->
  wrong masks; produced a phantom "34-wire peak" that wasted a day).
- Correct x-init union over 48 histories: EVERY single history peaks at 36 in-use wires;
  ~2,800 ops have all 36 bitvectors simultaneously nonzero AND distinct (no aliasing);
  backward dataflow liveness = 36 constant (reversible circuit + HMR phase-reads => no
  disposable garbage wires; "dead" only means all-0).
- Real kickmix sim spot-checks matched the model exactly once init was fixed (q30 at op1682
  nonzero on lanes x=4..15, matching shots).
- Migrator (SWAP-hopping) builds a parseable 35q file but fails verifier systematically:
  at ~6,897 union-36 ops NO wire is dead -> no host for hops -> corruption.
  CONFIRMED: 36 is a hard information-theoretic floor for this circuit under unconditional
  routing. Only escapes: lane-split conditioned routing (record-conditioned swaps, very
  intricate) or a new lower-working-set pipeline (weeks-scale redesign via rootgen.py).
- artifacts: work33/inuse_xinit.npy (union mask), work33/inuse_perhist.npy,
  work33/mask_xinit.py (fast per-op mask sim, ~5s/history), work33/mig35.pkl,
  work33/invsqrt_35.kmb (FAILING artifact, do not submit).
- verifier reminder: shots-per-x 16 --batch-size 64, run from data/verifiers/.

## invsqrt ThemBones-generator redesign scope — MEASURED (2026-12-05)

Environment: `~/qcc/ws/f9_i1/` (src, cfg, files per-cap dirs c35-c39), `~/Quantum/tools/`,
`~/qcc/.venv` -> Kaggle-competition/.venv (py3.12), `~/qcc/data/kickmix/kickmix.so` = arm64 build.
Public source: public/thembones_gift/gen/ (Apache-2.0, full generator tree).

Measured results (all reproduced locally):
- cap=39 emit WORKS: 40w/26,452 ops -> their width-step (r63_inv_ghost_early + inv_i39_xpair
  + inv_i39_relabel) -> 39w/25,120 ops, 1403.4 T/shot (missing m9dev.json dev file cost ~+1.6T;
  post-chain passes would bring ~1379 -> their released cost 63,055).
- cap<=38 emit FAILS at two invariants: (1) q18 fcsup program needs cap-live>=2 but live=37
  inside tag H1 (budget=max(1,cap-c.live)); (2) FC17 "row 24 skipE" undo needs 2 clean wires.
  Variant program ch1_10and also fails. I39_CAPS per-tag raises caps, can't lower intrinsic live.
- True peak widths (their own tool invsqrt_pp_width.py, union-over-all-inputs):
  our deployed 19ac00a3 = 36 (proven floor last session); ThemBones emit = 39 (2852 ops at peak);
  maoxin fb9f8e5a 37q = 37 (3384 ops at peak).
- Per-shot Toffoli-like (256-shot measure): deployed 1433.0 -> cost ~36x1670.4 = 60,134;
  ThemBones emit 1403.4 -> 39x~1617 = 63,055; maoxin 37q = 60,640.
- Deployed 36q is CHEAPER than both alternatives on absolute cost. To beat 60,134:
  need Q<=37 at C~1617, or T reduction at 36q.
- Their affpass on our file: 0 affine sites -> no transfer. Their T advantage is diffuse
  across the whole schedule (no single transplantable block).

Verdict: their generator is NOT a config path to 36-37q. A winning file via this line
needs new fcsup SAT-programs (budget-1 q18) + skipE undo restructure + H1/END live<=35 —
a schedule redesign, weeks-scale, economically marginal (37q best case 59.8k ~ +0.5% invsqrt
~ +0.1 GM). The 36-wire liveness floor of our own file remains the binding constraint.

## 2026-12-27 — 37.5 program: baseline verified, loader anatomy measured

Strategy (user decision): target 37.5, distributed — invsqrt <55k, dqi <280B, chem <205M
(loader milestone <2,800/pass, distributed path 2,190, chem-only 1,758). 65/25/10 split.

VERIFIED BASELINE (work33/deployed):
- chem 244,296,642 PASS: lam 46.86, T 12,872, Q 405, brot 7, batch 5, 15 circuits.
  loaders 3,225/pass (50% of total T). inner_prep 4,137, givens 1,950, outer 335.
- invsqrt 60,127.83: 36q, 1,433.25 Toffoli-exec, sha 19ac00a3. Public best now
  58,583 (36q, Atakan Aldemir line, 2026-12-26) — adoption gain only +2.6%.
- dqi 3bfc0146: 900q, ZERO errors at default salt. Public best 304.3e9 ~= ours.

PUBLIC FRONTIER CEILING: best-all-public portfolio = GM ~34.0. 37.5 needs x1.29
beyond public — adoption cannot get there. Private breakthrough required.

ANGLE TABLE STRUCTURE — MEASURED, NO FREE LUNCH:
- angle_words (1219, 75) int64 7-bit: all 128 values used, near-uniform, GF(2)
  rank 455/525, adjacent-row mean abs diff 50 (worse than random 42). The table
  as-is is statistically random — no low-rank/smoothness exploit available.
- Structure must be CREATED via joint optimization: row permutation (addresses
  are arbitrary labels), batch J choice, gauge/quantization choices in the fit.

DEPLOYED LOADER ANATOMY (angle_k_0.kmb, others similar):
- 42,855 instructions but only 245 static CCX; CX 34,746 (free), CZ 5,367,
  Z 2,229, HMR 147, X 121. 128 qubits (11 sel + 35 persistent + 82 temp).
- goodpjw2008 zero-kick table already implements multiplicative-complexity
  minimisation + HMR measurement erasure. 245/ckt vs naive unary iteration
  ~1219 = already 5x beyond textbook QROM.
- Getting to 146/ckt (2,190/pass) needs another -40% multiplicative complexity:
  genuine research, exactly what arXiv 1908.01609 addresses.

KEY CONTRACT FACTS (scoreinfra/circuits.py):
- arbitrary-address access required; sequential-only loaders are spec-invalid
  (the Finding-A trap). Verifier simulates EVERY address x 64 shots, forward
  then reverse; workspace must return |0>, selection unchanged, no phase flip,
  deterministic per address. Cost = mean executed Toffoli-like over fwd+rev.
- batch J is OUR choice (verifier reads it from circuit registers); brot=7 fixed
  by quantization; selection width fixed at ceil(log2(1219))=11.

## 2026-12-27 — 37.5 campaign: harness built, mechanism fully decoded, synthesis problem sharply defined

### Phase 1+2 COMPLETE (chemcomp/)
- `chemcomp/harness.py`: cost-model harness VALIDATED — reproduces deployed chem cost
  244,296,643 vs official 244,296,642 (1-unit rounding) and exact GM 33.62.
  `score_loaders(circuits, shapes, lambda_eff)` gives full T/Q breakdown; `projected_gm` for portfolio math.
- `chemcomp/compiler.py`: v0 naive unary-iteration compiler — CORRECT end-to-end
  (forward delta-encoding, reverse self-inverse clearing verified in-circuit).
  Key API: `builder.unary_iteration(sel)` cursor, `cursor.move_to(a)` then `cursor.match_qubit`.
- `chemcomp/jscan_v0.json`: J-scan on naive compiler. loaders/pass = 1219 x ceil(75/J):
  J=3: 30,600/Q391 | J=5: 18,360/Q405 | J=9: 11,016/Q433 | J=15: 6,120/Q475 (score 415M).
  Iteration amortizes linearly with width; +7 persistent qubits per extra word.
  Width cap analysis: selection 11 + J*7 words + workspace W <= 128 -> W <= 117-7J
  (J=5: W=82, J=9: W=54, J=15: W=12 — wide batches starve monomial workspace).

### Decisive structural findings (change the whole problem)
1. VERIFIER DOES NOT COMPARE WORDS TO NPZ. It recovers words from the circuits and
   evaluates chemistry metrics on whatever is loaded. angle_words in npz is stale —
   `work33/recovered_words.npy` (the deployed circuits' actual words) is the reference.
   -> THE LOADED WORDS THEMSELVES ARE A FREE DESIGN VARIABLE within error_1/error_2 <= 20mHa.
2. CONTRACT: word registers NOT cleared between circuits — ANGLE_k transforms batch k-1
   into batch k (delta-XOR encoding). Self-inverse circuits satisfy reverse pass automatically.
   Previous-batch bits are available as FREE COMPUTE INPUTS (already-paid nonlinear functions).
3. CONDITIONAL EXECUTION IS A DEAD LEVER: kickmix has no H gate and Z_POW banned, so all
   qubits stay Z-basis-valued; HMR measures X-basis -> outcomes ALWAYS 50/50 random,
   uncorrelated with data. Bits can never carry data-dependent values. Deployed circuit
   confirmed: only b0, used solely for HMR phase corrections (CZ/Z conditional, all free).
   CCX count is a hard static count. THE ENTIRE GAME IS STATIC AND-XOR DAG SYNTHESIS.
4. Deployed loader anatomy (angle_k_0): 245 CCX (varies 199-245 by batch, cheapest at
   multiples of 3 — angle-triple structure), 147 HMR free erasures, 34,746 free CX.
   Structure = shared degree-2 AND-DAG: pair-products of selection bits into workspace,
   reused across outputs; final CCXs write products directly into word bits.
   Uses ALL 128 qubits (workspace matters). Cost = number of AND nodes.
5. THE SYNTHESIS IS NOT MONOMIAL COVERING: random-function MC counting argument shows
   sum-of-monomials can't reach 7 ANDs/output. Deployed exploits general arithmetic
   circuits over GF(2) — products of XOR-sums (linear algebra free). Naive greedy
   monomial cover (chemcomp/synth.py) can't even start: every monomial has ~zero
   initial gain on 50%-dense random targets.

### Open research problems in priority order
A. DECOMPILE deployed AND-DAG into explicit graph — extract exact sharing structure,
   factors-vs-monomials statistics, workspace schedule. Mechanical reverse-engineering,
   tells us the exact bar and method. THEN build a synthesizer that beats it.
B. Row permutation is free (relabel factorization indexing consistently) and unexplored
   by deployed solution — changes delta functions completely.
C. Quantization-aware word selection: words are free within error gates — choose words
   to minimize synthesis MC (the true joint optimization).
D. J width joint choice with workspace tradeoff (W <= 117-7J).

### Corrected harness facts
- correctness check now compares against recovered_words.npy (exact-match safe proxy).
- shots_per_address=4 sufficient for cost screening; 64 needed for final acceptance
  (measurement-kickback fuzzing is probabilistic).

## 2026-12-27 (pm) — decompilation COMPLETE: mechanism, slack, gauge freedom measured

### Deployed loader DAG anatomy (chemcomp/decompile.py, stats in decompile_stats.json)
- Per-circuit AND nodes = static Toffoli count exactly (199-245, mean 215 = executed cost).
- ZERO redundant nodes — CSE already perfect, no dedup win available. Negative result, recorded.
- ~97% of nodes have affine (XOR-sum) operands — arithmetic-circuit synthesis, NOT monomial covering.
- Extreme output sharing: ~all nodes shared across outputs (fanout mean ~17 of 35 outputs);
  each output bit = XOR of ~122 nodes + literals + previous word value.
- Structure: flat product-basis. outputs = GF(2)-linear combinations of a shared 199-245 element
  product basis; each product = (affine form)(affine form), 78% of operands reference prior nodes.
- Operand literal-count histogram modes: 1 (131), then 3-6 literals.
- Workspace actually used: q46-q82 (~37 lanes) though circuit declares 128 (free under heuristic-temp 287).
- Cross-circuit reuse of previous-batch bits as product controls: only 2-16 uses per circuit —
  UNDEREXPLOITED lever (previous-batch vectors are free, already-paid nonlinear functions of sel).

### Error gates are EXACTLY saturated (chemcomp/chem_eval.py)
- deployed words: error_1 = 0.01999999996, error_2 = 0.01999999996 — both within 4e-11 of the 0.02 cap.
  No slack to spend. lambda_eff 46.8615, E_gap 3.9149, Lambda 282.42.
- THEREFORE: quantization lever = gauge-equivalent re-representation, not error spending:
  verifier docs confirm error_1 invariant under row order AND SIGN of one-body vectors
  (paired to eigenvectors by |overlap| assignment). Sign flips = adding half-turn (MSB flip)
  to one angle in the row's Givens chain — preserves chemistry EXACTLY, changes loaded bits.
- tree_edges is in the npz: (75,2). evaluate_words cost ~30s in venv.

### The synthesis problem is now exactly formulated
  Given 35 target bitvectors over 1219 care cells (delta functions), find minimum-size
  product basis P (each element = pointwise AND of two affine combinations of literals/prior
  products) such that every target is in span(F + P), where F = free literals + constant +
  previous-batch vectors. Deployed baseline: |P| = 199-245 per batch, total 3,225/pass.
  Targets: 2,900 initial / 2,600 strong / 2,400 major / 2,190 primary.
- Naive error-reduction greedy CANNOT bootstrap (every candidate product has ~zero initial
  gain on 50%-dense random targets). Their constructor must use algebraic or search-based
  methods (e.g. local search over affine forms with exact-span constraint).

## 2026-12-27 (late) — portfolio vetting + synthesis negative results

### Portfolio vetting (maoxin123/vqcc-open-challenge-33794-bundle)
- invsqrt cleanroom_r24_slot1 q36: PASS 59,357.11 (16-shot mode) — sha bb1ada0be6
  NOTE: worst_error_over_tolerance 0.9998 — MARGINAL (fail at >=1.0). NOT the same
  sha as knightfork-audited 4638f8b96615. Full 64-shot verification needed before submit.
- chem dfthcsos: PASS 244,111,998 (T 12,862, Q405, loaders 3,220/pass — same lineage
  as deployed, error_1 0.01999 error_2 0.01999). XOR-arbitrary-address semantics PASS
  via official verifier. +0.08% vs deployed. USES OWN submission.npz (angle words differ).
- dqi M28_Q900: INELIGIBLE — 3.5B instructions > 2B cap (12GB file). Dead.
- syed3000 invsqrt: 43 qubits — dominated.
- Projected GM with invsqrt 59,357 + chem 244.11M + deployed dqi 305.03e9: ~33.8.

### Synthesis negative results (measured, do not re-pursue)
- Deployed product networks are TIGHT: rank 245/245, zero removable nodes under
  exact span-preservation (chemcomp/dagedit.py). Direct DAG editing/CSE dead.
- Annealing on span-distance objective: flat landscape, 50 products reduce total
  distance by only ~5% (chemcomp/anneal.py). Dead in current form.
- Deployed construction topology: two-stage — (1) shared monomial scaffold of
  degree-2/3 pair products with fanouts up to ~50, (2) factored products-of-sums
  whose Boolean expansions cover multiple needed monomials per AND gate.
  Replication requires the factored-covering algorithm — the research core.
- Cost varies by batch position (199-245), multiples of 3 cheapest (angle-group
  alignment); corr(cost, bitstd)=0.38 weak signal.

### Remaining active paths (priority order)
1. Portfolio lock-in pending full invsqrt verification (tools/pack34.py ready).
2. Synthesizer replication: factored-covering search — the research core, day-gated.
3. Transformation levers (row permutation, gauge, quantization) — need synthesizer
   or proxy oracle. angle-group alignment hint: batch boundaries at multiples of 3
   compress better — suggests ANGLE-ORDER freedom within factorization semantics.

### SUBMITTED ref 60543955 (2026-12-27) — improved portfolio ~33.8 expected
- invsqrt bb1ada0be6 (maoxin cleanroom q36, full-strength verified 59,357.17, 200M shots,
  margin 0.019% under error tolerance — deterministic pass but thin).
- chem maoxin lineage 244.11M (XOR-arbitrary PASS, official verifier).
- dqi 3bfc0146 zero-error (unchanged). submission.zip = submission34.zip backup.
- 4 submissions remaining today. Score TBD in web UI (API 403).

## 2026-12-28 — measured dead ends consolidated, alignment hypothesis CORRECTED

### Batch cost structure corrected (decompile_stats.json re-measured)
- Per-batch AND-counts: expensive {0:245, 1:240, 5:240, 7:240, 11:239}, cheap ten at 199-205.
- NOT a multiple-of-3 alignment pattern (batch 0 expensive, 3/6/9/12 cheap). The earlier
  "angle-triple alignment" framing was wrong. Split is bimodal and data-intrinsic.
- Raw delta popcounts do NOT explain the split (expensive batches 20.9-22.0k, cheap 21.3-21.6k
  — if anything inverse). The variance lives in algebraic factorability, not density.

### Dead ends now measured (do not re-pursue)
1. Direct DAG dedup/CSE: zero redundant nodes (rank 245/245).
2. Annealing on span-distance: flat landscape, negative.
3. Don't-care completion to reduce ANF weight: PROVEN USELESS structurally — every DC cell
   has address-bit 10 set, so monomials without variable 10 (~half) are completion-immune.
   Measured: 35,886 vs 35,830 zero-completion — no gain.
4. FLAT greedy product-cover (kernel.py/kernel2.py, l3 run): 97 products of <=3-literal
   affine forms covered only 1,162/35,830 monomial slots then stalled (best gain 106->4).
   WHY: deployed covers ~146 monomials/product — impossible for flat products of small
   affine forms (max expansion ~10-16 monomials). Deployed products are ANDs of affine
   forms OVER PRIOR PRODUCTS (78% of operands) — deep circuit, expands to hundreds of
   monomials in address space. Flat covering CANNOT reproduce deep construction. l4 run
   (<=4 literals) launched as final confirmation.

### Remaining viable paths (ranked)
1. DEEP synthesis: candidate affine forms over inputs + prev-batch outputs + prior chosen
   products, expansions computed by substitution into address-monomial space. This matches
   the deployed architecture. The real build — multi-hour.
2. Algebraic rewriting of deployed DAGs (lavrentev extracted machinery in chemcomp/rewrite/
   extracted.py): sparse_sweep/lavrentev_sweep verified-correct resynthesis of affine CX
   blocks with deferred wire labels + echo product-copy + exact audit harness. Missing:
   the driver logic for Toffoli reduction (extraction partial).
3. Gauge/permutation transformations measured against synthesis cost once (1) exists.

## 2026-12-28 — v43-equivalent portfolio verified and SUBMITTED (ref 60551765)
- Source: goodpjw2008/qcc-past-the-one-norm-kink-lb-33-9814 output zip (dl/goodpjw3398_out/).
- All three components PASS official verifiers locally before submission:
  invsqrt 124b6f0b = 58,543.46 (33 rot, 1387.16 T/shot, margin 0.9987 vs 1.0 fail);
  chem = 243,616,337 (3,207 T/pass, Kirill Tymchishin V27 rebuilds + Borrun C10 batches 5/10/14,
  table lam 46.86209255175157, differs from deployed at 2,005/91,425 words);
  dqi 316ce3d9 = 304.33e9 (Mingkang Yan beam-searched XOR networks, zero errors default salt,
  effective error rate 8.66e-4 — family-wide property, same risk profile as prior submissions).
- Local GM arithmetic reproduces 33.98 exactly. Loader CCX counts per batch:
  [243,238,204,199,204,238,204,238,204,198,198,238,204,199,198] total 3207.
- RESEARCH NOTE: v43's loader gains are small hand rewrites of the SAME architecture
  (1-2 CCX per batch) — consistent with tight-DAG finding; confirms incremental ceiling ~3.2k
  for edit-based approaches. Deep synthesis remains the only path to <2,500.

## 2026-12-28 (pm) — expansion substrate VALIDATED; deployed row permutation confirmed
- profile_dag.py expands deployed batch-0 AND-DAG into 2048-cell monomial space by
  substitution (nodes in creation order, Boolean-ring polymul, w-atoms vanish).
- Construction profile measured: mean expansion 307 monomials/product (median 120, max 1093),
  DEPTH mean 30 max 58 — heavily deep construction. 146 monomial-slots/product confirmed exactly.
- l4 flat-cover confirmation DEAD: 96 products stall at residual 34,665/35,830. Flat is closed.
- VALIDATION: 1219/1219 batch-0 row delta-vectors (batch0 XOR 0, NOT cyclic batch14) found among
  the expanded function's 2048 selection-cell values — expansion machinery proven correct.
- Position-wise match FAILS but vector-set match is exact => the deployed compiler PERMUTES
  table rows across selection addresses (free-label design lever confirmed exploited).
  Next: recover the permutation pi explicitly (row a -> selection value) — gives the exact
  care-cell truth tables the deployed synthesis actually solved, the real comparison baseline
  for our synthesizer, and pi itself as a permutation-search starting point.

## 2026-12-28 — relation-space compiler integrated; J-width dead; batch hardness data-intrinsic
- Bundle integrated: paired_rank/relation_rank/dual/partition machinery in chemcomp/, smoke PASS.
- Compliant baseline scan (quick): 3,725 T/pass. v43 = 3,207 (XOR-violating). Certified compliant = 3,682.
- Expensive batches {0,1,5,7,11} IDENTICAL across deep-deployed and flat-paired-rank architectures
  => batch hardness is data-intrinsic (angle column content), not architectural.
- J-WIDTH DEAD (measured): J=6 costs 4,688/pass vs J=5 3,740 — mixed-tensor ranks scale
  superlinearly in output count, defeating high-cache amortization. J=9 infeasible (workspace).
  Do not re-pursue batch widening in the paired-rank architecture.
- High-bit monomial cache ~69 T/batch is 25-29% fixed tax of the flat architecture.
- Next: deep kernel sweep (expand/transpose/seeds), row-permutation gauge (compliant: permute
  npz vector indices and table rows together — verifier-evaluated metrics invariant).

## 2026-12-28 (late pm) — compliant pipeline PROVEN end-to-end; structural floors measured
- SUBMISSION 60551765 SCORED 33.98137 — exactly as projected. Floor secured at public frontier.
- Emission pipeline verified: plan_batch -> emit -> audit_xor_exact PASS (batch 2: 236 T,
  exact over all 2^35 initial word states x 1219 addresses, measurement-independent).
- COST DECOMPOSITION (paired-rank, lb4): high cache 69 + low cache 11 + products 192 = 272.
  Per-direction tensor rank EXACTLY 15/15 saturated (data statistically random within directions).
  Cheap/expensive batch difference = output-direction redundancy only (23-24 vs 30 of 35 independent).
  Cost ≈ 80 + rank_sum/2; relation kernel shares generators across directions (192->156 products).
- Row-permutation probe: random perms UNIFORMLY worse (320 vs 272 batch-2, zero variance) —
  natural row order carries real structure; naive permutation dead, guided search open but flat.
- Deep kernel sweep killed after 40min marginal returns (best improvements ~192->152 products,
  projected total ~3,550-3,650 vs certified compliant 3,682 — marginal, still >> v43 3207 violating).
- STRATEGIC VERDICT: flat compliant architecture floor ~3,500-3,700/pass CANNOT reach v43 3,207,
  let alone 2,189. Deep compliant synthesis (products of products, XOR-compliant) is open research
  with no known scalable algorithm — the construction requires global algebraic planning
  (rank-distance stays 34/35 until completion even in deployed circuits).
- FORK for user decision: (a) deep compliant chem research [multi-day, uncertain], (b) invsqrt/dqi
  engineering track [deterministic gains], (c) factorization-shape/non-loader half optimization
  (inner state prep 4,137T + Givens 1,950T + outer 335T = 6,422T per block untouched so far).

## 2026-12-28 — shape economics mapped; execution plan for (b)+(c)
- Cost model fully analytical (scoreinfra/costs_prepare.py). cost = lambda_eff × T_total × Q_total exactly.
- Shape sensitivity vs fixed T 6,422 (inner 4,137 dominates):
  C45->35: -10.6% | C45->25: -23.4% | B127->64: -19.1% | R9->8: -4.3% | brot7->6: -2.6% | brot7->5: -7.3%
  R10: +8.6% (worse). C is the dominant lever, then B.
- Validation: inner/givens formulas reproduce verifier numbers exactly (4,137/1,950).
- THE TRADE: all shape reductions degrade fit expressiveness; error gates saturated (zero slack)
  => every shape move needs quantization-aware refit. Machinery: dfthcsos/compress.py chain
  (drop-weakest + exact pair-merge + copy-truncate + L-BFGS refit), wrefit.py, lambda_stage.py.
  NOTE: compress.py is wired for the ORIGINAL (65,60,60) baseline, not v43's (9,127,45) shape —
  needs rewiring for v43 truncation experiments.
- Evaluating error response requires verifier plumbing: evaluate_dfthc_angle_words needs
  w_b_rho_c, W_rho_c, S, beta_1, ref, energy_upper from competition fixed data.

## 2026-12-28 — chem shape track calibration: NEGATIVE (measured, C45→C44)
User-directed calibration experiment before committing to full compression chain.
- `chemcomp/calib_c44.py`: exact pipeline — decode u from v43 angle words, packed-pair
  error2 validated == verifier error_2 bit-exactly, drop weakest ensemble column
  (importance = sum_r |x_rc|^4), L-BFGS refit of continuous w with angles frozen.
- RESULT: raw drop ~308 mHa; refit stalls at 23.2 mHa (cap 20) after 300 L-BFGS steps;
  error_1 explodes to 0.51 (W unrefit); lambda_eff 46.86 -> 65.90 (+40%).
- Verifier-exact cost-model scan (heuristic_costs): per-column C reduction saves only
  81 T/pass fixed (1.3%, ~0.85% of total incl. loaders). C45→35 = −12.4% fixed T.
  B is at optimum (B129 padding RAISES cost: temp 287→303, T up). brot8: T −16% but
  temp qubits 287→574 — net T×Q much worse. brot6: T −4.7% at same Q (quant err ×2).
- Combined verdict: shape track economics are broken — tiny per-step gains, first step
  already fails continuous refit with frozen angles. Joint (U,W) progressive-quantize
  refit is the only untested variant (multi-day, low P(success) since gates exactly
  saturated). CLOSED unless deep-synthesis fails AND nothing else remains.
- Lambda explosion mechanism now understood: lambda_h2 = 1/4 sum (|w|_1 + |w_B|)^2 —
  fewer copies must carry the same operator -> per-copy one-norms grow -> quadratic inflation.
  Any shape reduction must fight this term, not just fit error.

## invsqrt scoping facts (verifier spec)
- x is 22 bits, must be restored; zero scratch qubits theoretically minimum 22q.
- 36q deployed = x(22) + 14 scratch. 32q target = 10 scratch bits. Nov-20 proof: 36 is
  information-theoretic floor for THIS dataflow (union over 48 histories, ~2,800 ops all-36-live).
  Only escapes: lane-split conditioned routing or new low-working-set pipeline (weeks-scale).
