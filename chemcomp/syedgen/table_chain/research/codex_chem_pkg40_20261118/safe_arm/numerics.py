# Copyright 2026 Syed Asad Ali. Licensed under Apache-2.0. Credits: Syed Asad Ali, working with a team of AI agents (GPT-6 Astra Pro, Gemini 4 Argon, Fable 5.2, Mythos 5.2 and Opus 5.5), with Claude Science supporting the research.
from local import ARM, PKG, check_base, own
import json
import numpy as np
from scipy.linalg import solve_triangular
from dfthcsos.scoreinfra import dfthc_math as M
from dfthcsos.verify import load_inputs
from schur import lambda_slack_breakdown

def baseline_data():
    with np.load(check_base(), allow_pickle=False) as base:
        return {k: base[k] for k in base.files}

def reference():
    inp = load_inputs(check_base())
    i, j = np.triu_indices(inp.S.shape[0])
    scale = np.where(i == j, 1., np.sqrt(2.))
    diag = (i == j).astype(float)
    s = inp.S[i, j]
    target = inp.ref["tei"][i[:, None], j[:, None], i, j]
    target = (target + .5 * (s[:, None] * diag + diag[:, None] * s)) * scale[:, None] * scale
    return inp, target

def two_vectors(words, edges):
    u = M.reconstruct_u_vectors(np.asarray(words[76:], dtype=float) / 128, edges).reshape(8, 143, 76)
    return u / np.linalg.norm(u, axis=-1, keepdims=True)

def pack_vectors(u):
    i, j = np.triu_indices(u.shape[-1])
    return u[..., i] * u[..., j] * np.where(i == j, 1., np.sqrt(2.))

def metric(label, inp, words, edges, w, h):
    m = lambda_slack_breakdown(words, w, h, edges, inp.ref, inp.S, inp.beta_1)
    assert all(np.isfinite(x) for x in m.values())
    print("[measured]", label, json.dumps(m, sort_keys=True), flush=True)
    return m

def cap_ok(m):
    return (m["error_1_mHa"] <= 19.99999 and m["error_2_mHa"] <= 19.99999
            and m["e2_sq_mHa2"] <= 400 and m["E_gap"] > 3.914898
            and m["Lambda"] > 49 and m["gap_in_domain"])

def pure_floor(u, initial, target, limit=400):
    """Alternating exact rank-C PSD fits in whitened block coordinates. Report the explicit residual norm."""
    p = np.ascontiguousarray(pack_vectors(u))
    chol = np.linalg.cholesky(p @ p.transpose(0, 2, 1))
    b = np.stack([solve_triangular(l, a, lower=True) for l, a in zip(chol, p)])
    dim, block_size, count = initial.shape
    c = chol.transpose(0, 2, 1) @ initial
    flat = b.reshape(dim * block_size, -1)
    gram = (flat @ flat.T).reshape(dim, block_size, dim, block_size).transpose(0, 2, 1, 3).copy()
    self_target = (b @ target) @ b.transpose(0, 2, 1)
    def residual():
        f = (c.transpose(0, 2, 1) @ b).reshape(dim * count, -1)
        diff = f.T @ f - target
        return float(np.sum(diff * diff) * 1e6)
    previous = residual()
    print("[measured] floor_start_mHa2", previous, flush=True)
    for it in range(1, limit + 1):
        for r in range(dim):
            others = [s for s in range(dim) if s != r]
            projected = (gram[r, others] @ c[others]).transpose(1, 0, 2).reshape(block_size, -1)
            rhs = self_target[r] - projected @ projected.T
            val, vec = np.linalg.eigh((rhs + rhs.T) * .5)
            c[r] = vec[:, -count:] * np.sqrt(np.maximum(0, val[-count:]))
        if it % 20 == 0:
            value = residual()
            print("[measured] floor_sweeps", it, "mHa2", value, "gain_since_checkpoint_mHa2", previous - value, flush=True)
            if abs(previous - value) < 0.000001:
                break
            previous = value
    weight = np.stack([solve_triangular(l.T, block, lower=False) for l, block in zip(chol, c)])
    f = (weight.transpose(0, 2, 1) @ p).reshape(dim * count, -1)
    diff = f.T @ f - target
    floor = float(np.sum(diff * diff) * 1e6)
    print("[measured] pure_floor", json.dumps({"sweeps":it,"floor_mHa2":floor,"floor_mHa":np.sqrt(floor),
          "room_to_400_mHa2":400-floor, "room_to_owner_cap_mHa2":19.99999**2-floor}), flush=True)
    return weight, floor

def save_stage(name, original, words, w, h):
    path = own(ARM / (name + ".npz"))
    assert path.parent == ARM
    np.savez(path, **dict(original, W=w, H2_I=h, angle_words=np.asarray(words, dtype=original["angle_words"].dtype)))
    return path
