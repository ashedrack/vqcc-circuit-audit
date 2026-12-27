# Copyright 2026 Syed Asad Ali. Licensed under Apache-2.0. Credits: Syed Asad Ali, working with a team of AI agents (GPT-6 Astra Pro, Gemini 4 Argon, Fable 5.2, Mythos 5.2 and Opus 5.5), with Claude Science supporting the research.
"""Read only sealed own packages when setting the next bank threshold."""
from common import PKG,own
import json
def current():
    value=295040795.10
    n=44
    while (PKG.parent/f"package{n}").is_dir():
        rec=json.loads(own(PKG.parent/f"package{n}/verification_summary.json").read_text())
        assert rec["status"]=="PASS" and rec["conditions"]==list(range(1,8))
        value=min(value,float(rec["score"]));n+=1
    return value
