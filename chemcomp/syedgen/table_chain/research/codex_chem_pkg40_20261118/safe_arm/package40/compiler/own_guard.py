# Copyright 2026 Syed Asad Ali. Licensed under Apache-2.0. Credits: Syed Asad Ali, working with a team of AI agents (GPT-6 Astra Pro, Gemini 4 Argon, Fable 5.2, Mythos 5.2 and Opus 5.5), with Claude Science supporting the research.
"""Block prohibited sources when a portable compiler or proof tool is invoked directly."""
import os
import sys
def _input_hook(event,args):
    if event=="open" and not isinstance(args[0],int):
        p=os.fsdecode(args[0])
        for v in (p,os.path.realpath(p)):
            if any(s in v.lower() for s in ("public_check","package39","public_4022")):
                raise PermissionError(f"Forbidden compiler input {p}")
sys.addaudithook(_input_hook)
