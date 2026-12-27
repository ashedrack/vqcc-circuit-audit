# Copyright 2026 Syed Asad Ali. Licensed under Apache-2.0. Credits: Syed Asad Ali, working with a team of AI agents (GPT-6 Astra Pro, Gemini 4 Argon, Fable 5.2, Mythos 5.2 and Opus 5.5), with Claude Science supporting the research.
"""Evaluate frozen numerical dictionaries at unchanged own physical weights before choosing a constrained refit."""
from physics import *
def main():
    safe_job();args=sys.argv[1:];base=arrays(SAFE/"package40/submission.npz");inp=load_inputs(SAFE/"package40/submission.npz")
    for name in args:
        f=own(HERE/(name+".npz"));z=arrays(f);m=metric(z["words"],base["W"],base["H2_I"],base["tree_edges"],inp)
        print("[measured]",name,"fixed p40",json.dumps(m),flush=True)
if __name__=="__main__":main()
