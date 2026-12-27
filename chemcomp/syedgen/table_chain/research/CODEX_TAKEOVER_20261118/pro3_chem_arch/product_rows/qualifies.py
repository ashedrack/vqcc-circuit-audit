# Copyright 2026 Syed Asad Ali. Licensed under Apache-2.0. Credits: Syed Asad Ali, working with a team of AI agents (GPT-6 Astra Pro, Gemini 4 Argon, Fable 5.2, Mythos 5.2 and Opus 5.5), with Claude Science supporting the research.
"""Return success only if the pinned full physical file meets the current seven-condition bank's price."""
from design import *
from incumbent import current
def main():
    safe_job();tag,lab=sys.argv[1:];src=own(DIR/"compiled"/tag/(lab+"_physics.json"))
    if not src.is_file():return 1
    m=json.loads(src.read_text());val=m["score_at_measured_TQ"];assert sha(src.with_name(lab+".npz"))==m["candidate_sha"]
    print("[modelled] price before formal verification",val,"[measured] current bank",current(),"caps",m["physical_caps"],flush=True)
    return 0 if m["physical_caps"] and val<current() else 1
if __name__=="__main__":raise SystemExit(main())
