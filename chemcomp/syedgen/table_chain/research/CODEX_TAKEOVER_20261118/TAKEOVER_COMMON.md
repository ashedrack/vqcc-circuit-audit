# Local takeover of three ChatGPT Pro tasks by Codex: common rules (read first)

Copyright 2026 Syed Asad Ali. Licensed under Apache-2.0. Credits: Syed Asad Ali, working with a team of AI agents (GPT-6 Astra Pro, Gemini 4 Argon, Fable 5.2, Mythos 5.2 and Opus 5.5), with Claude Science supporting the research.

Written 18 Nov 2026 by the coordinator session. QK = `/Users/asad.ali/Quantum-Kaggle`. Three long-running tasks ran in ChatGPT Pro chats (Linux sandboxes) and stopped when that account's limit ran out. Each saved a checkpoint zip shortly before stopping; the chat's messages after that checkpoint are summarised in your task file. You continue one of them on this Mac. Work on your own; do not wait for approval between steps.

## 0. Keep going (added 18 Nov, 16:55 PKT; this overrides any wording below that sounds like a finite job)
- Your task file names a **persistent goal**. Set it as your goal and do not stop until it is reached or the owner stops you.
- Do not end your turn to report, to summarise, or to wait for the coordinator. When a step finishes or an idea closes, write it down (NOTES, REPORT, the ledger) and start the next one at once. Requests to the coordinator are asynchronous: file them and keep working.
- When you run out of listed ideas, make new ones from the measurements you have (largest cost first) and test them the cheapest decisive way.
- **Bank every gain.** The moment anything is proven better than what we have today, however small, package it and hand it over (a request in `REQUESTS_FOR_COORDINATOR.md`, or a finished package where your task file says so), so that we can build on it and submit. Never hold a small improvement back to bundle it with a bigger one. Then continue toward the goal.
- A closed idea is a result, not a stopping point. The only reasons to stop are: the goal is met, the owner says stop, or a hard rule in section 4 would be broken.

## 1. Where things are
- Your task file: `TASK_PRO2_DQI_ARCH.md`, `TASK_PRO3_CHEM_ARCH.md`, `TASK_PRO4_DQI_EXACT.md` or `TASK_PRO5_FUSION.md` (new lane, 18 Nov) in this folder.
- Your work folder: `pro2_dqi_arch/`, `pro3_chem_arch/`, `pro4_dqi_exact/` or `pro5_fusion/` here. Work only there.
- The checkpoint zips: `downloads/` here (hash-checked by the coordinator; treat as read-only).
- The original kit of each task (the files the chat was started with): named in your task file, under `QK/research/FRESH_CHATS_20261118/` and `QK/research/FRESH_CHATS_20261117/`. Read-only.
- The chat's original brief is quoted in your task file. Where it says "Library", read "the `checkpoints/` folder inside your work folder". Where it says "sandbox memory limit", read the Mac limits below.

## 2. Restore
1. Check the SHA-256 of your checkpoint against your task file. Unpack it inside your work folder, never elsewhere.
2. Read its RESUME and ledger before anything else. Reproduce one small saved result to prove the restore.
3. The kits were built for Linux: the official `kickmix.so`, the manylinux wheels and the pinned post-pass binaries do NOT run on this Mac. Do not try to make them run.

## 3. What runs on this Mac and what does not
- Python: native arm64 only, `arch -arm64 QK/.venv/bin/python` (3.13.7; numpy, scipy, sympy). If you need another package, make your own venv inside your work folder with `arch -arm64 /Library/Frameworks/Python.framework/Versions/3.13/bin/python3.13 -m venv <dir>`; never install into a shared venv.
- kickmix on the Mac: `PYTHONPATH=QK/local_team/dqi_arch/mac_runtime` (a macOS build of the same API). The Rust verifier: `QK/tools/kme.sh {dqi|dfthcsos} <circuit or dir> --salt <s> --threads 1`. Official verifiers (Python): `QK/data/competition/verifiers`. Your own earlier local DQI setup: `QK/research/codex_local_dqi_20261113/` (its NOTES and RESUME say what worked here).
- Fine on the Mac: algebra and scalar checks, component circuits and their exact checks, counting censuses, small exhaustive tests, ledgers.
- NOT on the Mac: a full decoder build, the official 102,400-shot verification, the post-pass chain, anything that must be byte-identical with the official Linux build, any job over about 30 minutes or 6 GB. For those, append a request to `REQUESTS_FOR_COORDINATOR.md` in your work folder: the exact commands, every input with its sha256, the expected outputs. The coordinator runs it on a Linux Colab VM and puts the results in `coordinator_results/` in your work folder. Keep working on something else meanwhile.

## 4. Hard rules
1. **Mac limits.** At most 1 core for your task (set OMP, BLAS and VECLIB threads to 1), `nice -n 10`, one job at a time, memory under 6 GB (set RLIMIT_AS in workers where you can). No Colab, no cloud, no GPU.
2. **No Kaggle.** Run no `kaggle` command. Submit, push and publish nothing. Build no stacks; touch nothing under `QK/artifacts/`.
3. **Your folder only.** Never edit or delete files outside your work folder. Copy any script you want to change into it first. Do not contact or instruct other agents.
   Never read, list or search outside `QK` either: no `~/Downloads`, `~/Library`, `~/Desktop`, `~/Documents`, no home or root scans, no `mdfind`. A macOS privacy dialog would block you until someone clicks it. Everything you need is under `QK`; if something seems to live elsewhere, write a `FOR COORDINATOR:` line in your NOTES instead. No `sudo`, no `rm` on variable paths (make a new folder instead of deleting), no `git push`.
4. **Own code only.** Our code and your own. Public notebooks are intel only: never copy their code, tables or circuits, and never use a public file as a base, start point or target.
5. Never relax a verifier gate or a builder check. If a check blocks you, explain why and propose an equally strict replacement.
6. Label every number [measured] (script + log), [modelled] (formula) or [inferred]. Put the copyright line above on every new text file.

## 5. Records
- `NOTES.md` in your work folder as you go, with times from `date` (PKT).
- Every 60 minutes, and before every long job, save `checkpoints/<task>_checkpoint_<UTC>.zip` (sources, RESUME.md, ledger, key logs; no circuits) with its SHA-256, and add five plain lines to `REPORT.md`: what you tried, the best measured result, the gain or gap, the next step, any blocker.
- The coordinator reads `REPORT.md` and `REQUESTS_FOR_COORDINATOR.md`; write there what it needs to know.
