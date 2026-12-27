# Copyright 2026 Syed Asad Ali. Licensed under Apache-2.0. Credits: Syed Asad Ali, working with a team of AI agents (GPT-6 Astra Pro, Gemini 4 Argon, Fable 5.2, Mythos 5.2 and Opus 5.5), with Claude Science supporting the research.
"""Run a single task on Darwin, attempt RLIMIT_AS, log full child peak RSS and enforce a resident ceiling."""
import argparse
import ctypes
import json
import os
import resource
import signal
import subprocess
import sys
import time
from pathlib import Path

CREDIT = "Copyright 2026 Syed Asad Ali. Licensed under Apache-2.0. Credits: Syed Asad Ali, working with a team of AI agents (GPT-6 Astra Pro, Gemini 4 Argon, Fable 5.2, Mythos 5.2 and Opus 5.5), with Claude Science supporting the research."
p = argparse.ArgumentParser()
p.add_argument("log", type=Path)
p.add_argument("cap_mib", type=int)
p.add_argument("estimate_mib", type=int)
p.add_argument("seconds", type=float)
p.add_argument("cmd", nargs=argparse.REMAINDER)
a = p.parse_args()
assert sys.platform == "darwin" and os.uname().machine == "arm64" and a.estimate_mib < a.cap_mib <= 4096
assert not a.log.exists() and 0 < a.seconds <= 1790
for k in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","VECLIB_MAXIMUM_THREADS","MKL_NUM_THREADS","RAYON_NUM_THREADS"):
    assert os.environ[k] == "1"
cap = a.cap_mib * 2**20
# Use native Darwin resource usage for the supervised PID without scanning the host.
proc = ctypes.CDLL("/usr/lib/libproc.dylib", use_errno=True)
def resident(pid):
    buf = ctypes.create_string_buffer(256)
    # PROC_PIDTASKINFO returns virtual and resident sizes as adjacent uint64 fields.
    n = proc.proc_pidinfo(pid, 4, 0, buf, len(buf))
    return int.from_bytes(buf.raw[8:16], "little") if n >= 16 else 0

try:
    resource.setrlimit(resource.RLIMIT_AS, (cap, cap))
    address_limit = "installed"
except (ValueError, OSError) as exc:
    address_limit = str(exc)
with a.log.open("x") as log:
    print(CREDIT, file=log)
    print(json.dumps({"label":"[modelled] limits and estimate","cap_mib":a.cap_mib,
          "estimate_mib":a.estimate_mib,"timeout_s":a.seconds,"RLIMIT_AS":address_limit,
          "argv":a.cmd}), file=log, flush=True)
    start = time.monotonic()
    child = subprocess.Popen(a.cmd, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    peak = 0
    why = None
    while child.poll() is None:
        peak = max(peak, resident(child.pid))
        if peak >= cap or time.monotonic() - start >= a.seconds:
            why = "resident cap" if peak >= cap else "time cap"
            os.killpg(child.pid, signal.SIGKILL)
            break
        time.sleep(.04)
    code = child.wait()
    peak = max(peak,resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss)
    footer = {"label":"[measured]","status":code,"seconds":time.monotonic()-start,
              "peak_mib":peak/2**20,"stop":why}
    print(json.dumps(footer), file=log)
    print(a.log, footer)
sys.exit(int(bool(code or why or peak >= cap)))
