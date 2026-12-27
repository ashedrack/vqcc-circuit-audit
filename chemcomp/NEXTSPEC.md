# Factored-covering synthesizer — build spec (next work block)

## Problem (exact, per batch k)
Inputs: 11 selection bits. Care cells: addresses 0..1218 (don't cares: rest).
Targets: 35 residual delta-bit vectors (1219-dim), affine parts already free.
Output: minimum-count network of AND nodes, each = (affine form)·(affine form)
over literals/prior nodes, such that outputs match targets on all care cells.
Verification: exact truth-table equivalence on cares + kickmix boundary contract.

## Reference points (measured)
- deployed per-batch: 199-245 nodes (batch0: 245), total 3220-3225/pass
- naive v0 unary iteration: 1224/batch
- targets: 230 first improvement / 200 strong / 175 major / 146 primary

## Algorithm: greedy kernel extraction over GF(2) with don't-care completion
1. Compute exact ANF of each target on care cells (Möbius transform over 11 vars;
   don't-care cells free — initial completion = zeros, optimize later).
2. Candidate generation: products of affine forms (literals + constant). Score each
   candidate by exact-cover accounting: expansion monomials hitting uncovered target
   monomials (+) vs extraneous monomials (-, cancellable later at amortized cost).
3. Greedy loop with exact re-verification; multi-start + local mutations.
4. Workspace-aware scheduling + measurement-erasure emission (decompile.py has the
   reverse-engineered emission pattern: HMR + conditional CZ/Z corrections).
5. Emit kickmix circuits, verify with chemcomp/harness.score_loaders, iterate.

## Milestones (user six-hour gate)
- hour 1-2: ANF + greedy kernel loop on batch 0, any exact solution (even 400 nodes)
- hour 3-4: match deployed 245 on batch 0
- hour 5-6: first reduction below 245, or pivot per user gate

## Never-retry list (measured dead)
- CSE/dedup on deployed DAG: zero redundant nodes, rank tight (dagedit.py)
- annealing span-distance: flat landscape (anneal.py)
- monomial error-reduction greedy: zero initial gain, cannot bootstrap (synth.py)
- conditional execution cost exploits: impossible in kickmix (no data-dependent bits)
