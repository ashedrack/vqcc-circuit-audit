"""Chemistry cost-model harness — reproduces the official verifier's score
arithmetic for candidate ANGLE_k circuit families, with the factorization
metrics (lambda_eff, error gates) cached separately since they do not change
when only the loader circuits change.

Validation target: reproduces 244,296,642 on the deployed family exactly.

Usage:
    from chemcomp.harness import score_loaders, load_deployed_metrics
    res = score_loaders(circuits, inputs, metrics)
"""
import sys, os, json
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "data", "verifiers"))

from dfthcsos.scoreinfra.circuits import (
    recover_words_from_circuits, register_layout, load_circuits)
from dfthcsos.scoreinfra.costs_prepare import SpinFreeData_V1
import dfthcsos.verify as V

METRICS_CACHE = os.path.join(ROOT, "chemcomp", "deployed_metrics.json")


def load_factorization(npz_path=None):
    """The deployed factorization as SubmissionInputs-like object."""
    npz_path = npz_path or os.path.join(ROOT, "work33", "deployed", "dfthcsos", "submission.npz")
    return np.load(npz_path)


def compute_metrics_once(npz_path=None, out_path=None):
    """Compute lambda_eff + error gates for the deployed factorization.
    Expensive — run once, cache. Returns dict."""
    out_path = out_path or METRICS_CACHE
    if os.path.exists(out_path):
        return json.load(open(out_path))
    z = load_factorization(npz_path)
    # use the verifier's own evaluation path
    inputs = V.load_submission_inputs(npz_path) if hasattr(V, "load_submission_inputs") else None
    if inputs is None:
        raise RuntimeError("need verifier input loader — check verify.py API")
    metrics = V.evaluate_factorization(inputs) if hasattr(V, "evaluate_factorization") else None
    if metrics is None:
        raise RuntimeError("check verify.py metrics API")
    out = {k: float(v) if np.isscalar(v) else v for k, v in metrics.items()}
    json.dump(out, open(out_path, "w"), indent=1)
    return out


def heuristic_costs(num_orbitals, rank_r, bases_b, ensemble_c, brot):
    model = SpinFreeData_V1(R=int(rank_r), B=int(bases_b), C=int(ensemble_c),
                            N=int(num_orbitals), chi=V.KEEP_BITS, beta=int(brot))
    oq = model.outer_state_prep_qubit_cost()
    iq = model.inner_state_prep_qubit_cost()
    return {
        "outer_t": int(model.outer_state_prep()),
        "inner_t": int(model.inner_state_prep()),
        "givens_t": int(model.givens_rotations()),
        "persistent": int(oq["persistent"]) + int(iq["persistent"]),
        "temporary": max(int(oq["temporary"]), int(iq["temporary"])),
        "toffoli": int(model.outer_state_prep()) + int(model.inner_state_prep()) + int(model.givens_rotations()),
    }


def score_loaders(circuits, shapes, lambda_eff, *, shots_per_address=8, seed=0,
                  num_angles=75, verbose=True):
    """Full cost-model evaluation of an ANGLE_k family.

    circuits: sequence of km.Circuit (or a run_dir path loadable by load_circuits)
    shapes:   (num_orbitals, rank_r, bases_b, ensemble_c) from the factorization
    lambda_eff: cached factorization normalisation
    shots_per_address: shots for the executed-Toffoli measurement — fewer than
        the verifier's 64 is fine for COST (mean converges fast); use 64 for
        final acceptance since correctness checking needs it.
    """
    if isinstance(circuits, (str, os.PathLike)):
        circuits = load_circuits(circuits)
    circuits = tuple(circuits)
    n, r, b, cnum = shapes
    num_vectors = int(n) + int(r) * int(b)

    words, layout, toffoli = recover_words_from_circuits(
        circuits, num_vectors=num_vectors, num_angles=num_angles,
        shots_per_address=shots_per_address, seed=seed)
    expected = np.load(os.path.join(ROOT, "work33", "recovered_words.npy")).astype(np.int64)
    nbad = int((words[:, :num_angles] != expected[:, :num_angles]).sum())
    correct = nbad == 0
    brot = layout.brot
    J = layout.batch_size
    aqubits = max(int(cc.num_qubits) for cc in circuits)

    heur = heuristic_costs(n, r, b, cnum, brot)
    angles_persistent = J * brot
    angles_temp = aqubits - len(layout.selection) - angles_persistent
    persistent = heur["persistent"] + angles_persistent
    temporary = max(heur["temporary"], angles_temp)
    q_total = persistent + temporary
    t_total = toffoli + heur["toffoli"]
    score = float(lambda_eff) * float(t_total) * int(q_total)

    out = {
        "score": score,
        "lambda_eff": float(lambda_eff),
        "T_total": float(t_total),
        "Q_total": int(q_total),
        "angles_toffoli": float(toffoli),
        "angles_toffoli_per_pass": float(toffoli) / 2,
        "heuristic_toffoli": heur["toffoli"],
        "batch_J": J, "brot": brot,
        "angles_qubits": aqubits,
        "angles_persistent": angles_persistent,
        "angles_temporary": angles_temp,
        "temp_slack": heur["temporary"] - angles_temp,
        "within_cap": aqubits <= V.QUBIT_CAP,
        "correct": correct,
        "word_mismatches": nbad,
    }
    if verbose:
        print(f"score {score:,.0f} | lam {lambda_eff:.4f} x T {t_total:,.0f} x Q {q_total}"
              f" | loaders {toffoli/2:,.0f}/pass | J={J} brot={brot} | temp slack {out['temp_slack']}")
    return out


def projected_gm(chem_score, invsqrt_cost=60127.83, dqi_cost=305.028e9):
    """Projected competition GM if this chem score is combined with the
    given invsqrt/dqi costs. Baselines: invsqrt 2,076,774; dqi ~2.443e13; chem 3.3556e9."""
    rx = 2076774.0 / invsqrt_cost
    rd = 2.443e13 / dqi_cost
    rc = 3.3556e9 / chem_score
    return (rx * rd * rc) ** (1 / 3), {"invsqrt": rx, "dqi": rd, "chem": rc}


if __name__ == "__main__":
    # validation: reproduce the deployed score
    z = load_factorization()
    r, b, cnum = z["W"].shape
    n = z["U"].shape[1] if "U" in z else 76
    shapes = (76, r, b, cnum)
    print("shapes:", shapes, "angle_words:", z["angle_words"].shape)

    # deployed metrics: lambda_eff verified at 46.861527858019585
    lam = 46.861527858019585
    circuits = []
    import kickmix as km
    for k in range(15):
        circuits.append(km.Circuit.from_file(
            os.path.join(ROOT, "work33", "deployed", "dfthcsos", f"angle_k_{k}.kmb"), format="kmb"))
    res = score_loaders(circuits, shapes, lam, shots_per_address=8)
    print("\nvalidation target: 244,296,642 — got", f"{res['score']:,.0f}")
    gm, parts = projected_gm(res["score"])
    print(f"projected GM with current invsqrt/dqi: {gm:.2f} {parts}")
