# Copyright 2026 Syed Asad Ali. Licensed under Apache-2.0. Credits: Syed Asad Ali, working with a team of AI agents (GPT-6 Astra Pro, Gemini 4 Argon, Fable 5.2, Mythos 5.2 and Opus 5.5), with Claude Science supporting the research.
#!/usr/bin/env python3
# Copyright 2026 Syed Asad Ali. Apache-2.0. Credits: Opus and Astra.
"""Run one heavy child at a time with a 3 GiB address-space cap.

Use --light for small concurrent GF(2) planning with the same memory cap.
The advisory lock is inherited through exec and released even on failure.
"""
import fcntl
import os
import resource
import sys
from pathlib import Path

args = sys.argv[1:]
light = bool(args and args[0] == '--light')
if light:
    args.pop(0)
if not args:
    raise SystemExit('Usage: memguard.py [--light] COMMAND [ARGS...]')
for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[key] = '1'
resource.setrlimit(resource.RLIMIT_AS, (3 << 30, 3 << 30))
if not light:
    lock_path = Path(__file__).resolve().parents[1] / 'heavy.lock'
    fd = os.open(lock_path, os.O_CREAT | os.O_RDWR, 0o600)
    fcntl.flock(fd, fcntl.LOCK_EX)
    os.set_inheritable(fd, True)
os.execvpe(args[0], args, os.environ)
