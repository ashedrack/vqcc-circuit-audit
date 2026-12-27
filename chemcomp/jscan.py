"""Phase 2: J-scan on the v0 compiler — total chemistry cost vs batch width.
Iteration cost amortizes across fewer circuits as J grows; persistent qubits
grow linearly. Net effect measured by the harness."""
import sys, os, json, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from compiler import load_angle_table, compile_family_v0
from harness import score_loaders, projected_gm

table = load_angle_table()
shapes = (76, 9, 127, 45)
lam = 46.861527858019585

results = {}
for J in [3, 5, 7, 9, 15]:
    t0 = time.time()
    circuits = compile_family_v0(table, J=J)
    res = score_loaders(circuits, shapes, lam, shots_per_address=4, verbose=False)
    gm, _ = projected_gm(res["score"])
    res["gm"] = gm
    res["compile_plus_score_secs"] = round(time.time() - t0, 1)
    results[J] = res
    print(f"J={J:2d} ({len(circuits):2d} ckts): score {res['score']:>13,.0f} | "
          f"T {res['T_total']:>7,.0f} Q {res['Q_total']} | loaders {res['angles_toffoli_per_pass']:>7,.0f}/pass | "
          f"GM {gm:.2f} | cap ok: {res['within_cap']}")

json.dump(results, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "jscan_v0.json"), "w"), indent=1)
print("\nsaved jscan_v0.json")
