# Copyright 2026 Syed Asad Ali. Licensed under Apache-2.0. Credits: Syed Asad Ali, working with a team of AI agents (GPT-6 Astra Pro, Gemini 4 Argon, Fable 5.2, Mythos 5.2 and Opus 5.5), with Claude Science supporting the research.
"""Pure-array actual-group PSD relaxation and finite-leakage witness.

No file I/O, chemistry loading, word choice, native fit or rank truncation.
The caller owns persistence, time charging and all physical interpretation.
"""
from __future__ import annotations

import hashlib
import json
import math
import numpy as np

CREDIT = "Copyright 2026 Syed Asad Ali. Licensed under Apache-2.0. Credits: Syed Asad Ali, working with a team of AI agents (GPT-6 Astra Pro, Gemini 4 Argon, Fable 5.2, Mythos 5.2 and Opus 5.5), with Claude Science supporting the research."
EPS = np.finfo(np.float64).eps
POLICY = {"rank_ratio": 1e-10, "qr_relative": 1e-10,
          "symmetry_eps": 512, "adopt_eps": 1024,
          "psd_eps": 1024, "cancellation_eps": 4096,
          "sweep_relative": 1e-9, "row_block": 128}


class NumericalUnresolved(RuntimeError):
    pass


def sym(x):
    return (x + x.T) * 0.5


def array_hash(x):
    h = hashlib.sha256()
    h.update(str(x.dtype).encode())
    h.update(json.dumps(list(x.shape)).encode())
    for row in x:
        h.update(np.ascontiguousarray(row).tobytes())
    return h.hexdigest()


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True,
                         separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def _real(x, name, ndim=2):
    if not isinstance(x, np.ndarray) or x.dtype != np.float64 or x.ndim != ndim:
        raise ValueError(f"{name} must be a real float64 array of rank {ndim}")
    for first in range(0, len(x), POLICY["row_block"]):
        if not np.isfinite(x[first:first + POLICY["row_block"]]).all():
            raise ValueError(f"{name} contains a nonfinite value")
    return x


def _scalars(native, sweeps, source_id, implementation_id):
    if isinstance(native, (bool, np.bool_)) or not math.isfinite(float(native)) or float(native) <= 0:
        raise ValueError("positive finite native envelope required")
    if not isinstance(sweeps, int) or isinstance(sweeps, bool) or sweeps <= 0:
        raise ValueError("positive integer sweep count required")
    if not isinstance(source_id, str) or not source_id:
        raise ValueError("nonempty source identity required")
    if not isinstance(implementation_id, str) or not implementation_id:
        raise ValueError("nonempty implementation identity required")


def _binding(model):
    _scalars(model["native"], model["sweeps"], model["source_id"], model["implementation_id"])
    return _digest({"schema": 1, "target": array_hash(model["T"]),
                    "groups": [array_hash(a) for a in model["A"]],
                    "native": float(model["native"]), "sweeps": model["sweeps"],
                    "source_id": model["source_id"],
                    "implementation_id": model["implementation_id"], "policy": POLICY})


def _target_block(model, first, last):
    t = model["T"]
    return (t[first:last] + t[:, first:last].T) * 0.5


def prepare(T, groups, native, sweeps, source_id, implementation_id):
    """Admit full-rank groups; retain exact supplied rows without dropping any."""
    _scalars(native, sweeps, source_id, implementation_id)
    T = _real(T, "target")
    if T.shape[0] != T.shape[1] or not len(T):
        raise ValueError("nonempty square target required")
    if not isinstance(groups, (tuple, list)) or not groups:
        raise ValueError("nonempty ordered group list required")
    A = [_real(a, f"group {r}") for r, a in enumerate(groups)]
    if any(a.shape[1] != len(T) or not len(a) or len(a) > len(T) for a in A):
        raise ValueError("group dimensions do not fit target")
    model = {"T": T, "A": A, "native": float(native), "sweeps": sweeps,
             "source_id": source_id, "implementation_id": implementation_id,
             "Q": [], "H": [], "C": [], "Ci": [], "Cih": [],
             "S": [], "overlap": {}, "admission": []}
    norm2, asym2 = 0.0, 0.0
    for first in range(0, len(T), POLICY["row_block"]):
        last = min(len(T), first + POLICY["row_block"])
        block = _target_block(model, first, last)
        delta = T[first:last] - T[:, first:last].T
        norm2 += float(np.einsum("ij,ij->", block, block))
        asym2 += float(np.einsum("ij,ij->", delta, delta))
    if math.sqrt(asym2) > POLICY["symmetry_eps"] * EPS * max(1.0, math.sqrt(norm2)):
        raise ValueError("target symmetry admission failed")
    model["tnorm2"] = norm2
    for a in A:
        qt, triangular = np.linalg.qr(a.T, mode="reduced")
        signs = np.where(np.diag(triangular) < 0.0, -1.0, 1.0)
        q = (qt * signs).T.copy()
        h = (signs[:, None] * triangular).T.copy()
        singular = np.linalg.svd(h, compute_uv=False)
        if not len(singular) or singular[-1] <= POLICY["rank_ratio"] * singular[0]:
            raise NumericalUnresolved("local group fails full-rank admission")
        c = sym(q @ q.T)
        orth = float(np.linalg.norm(c - np.eye(len(a))))
        reconstruction = float(np.linalg.norm(a - h @ q)) / max(1.0, float(np.linalg.norm(a)))
        if orth > POLICY["qr_relative"] or reconstruction > POLICY["qr_relative"]:
            raise NumericalUnresolved("local QR reconstruction or isometry admission failed")
        values, vectors = np.linalg.eigh(c)
        if values[0] <= 0.5 or values[-1] >= 1.5:
            raise NumericalUnresolved("local actual Gram is not resolved")
        ci = sym((vectors * (1.0 / values)) @ vectors.T)
        cih = sym((vectors * (1.0 / np.sqrt(values))) @ vectors.T)
        model["Q"].append(q)
        model["H"].append(h)
        model["C"].append(c)
        model["Ci"].append(ci)
        model["Cih"].append(cih)
        model["S"].append(sym((q @ T) @ q.T))
        model["admission"].append({"rank_ratio": float(singular[-1] / singular[0]),
                                    "orthogonality": orth,
                                    "reconstruction_relative": reconstruction})
    for r, q in enumerate(model["Q"]):
        for s in range(r + 1, len(A)):
            model["overlap"][(r, s)] = q @ model["Q"][s].T
    model["binding"] = _binding(model)
    return model


def _overlap(model, r, s):
    if r == s:
        return model["C"][r]
    if r < s:
        return model["overlap"][(r, s)]
    return model["overlap"][(s, r)].T


def _seal(state):
    return _digest({k: ([array_hash(x) for x in v] if k == "K" else v)
                    for k, v in state.items() if k != "seal"})


def initial_state(model):
    if _binding(model) != model["binding"]:
        raise ValueError("model inputs changed after admission")
    state = {"schema": 1, "binding": model["binding"], "cursor": 0,
             "K": [np.zeros((len(a), len(a)), dtype=np.float64) for a in model["A"]],
             "objective": model["tnorm2"], "history": []}
    state["seal"] = _seal(state)
    return state


def validate_state(model, state):
    if _binding(model) != model["binding"]:
        raise ValueError("model inputs or declared settings changed")
    if not isinstance(state, dict) or set(state) != {"schema", "binding", "cursor", "K", "objective", "history", "seal"}:
        raise ValueError("state structure differs")
    if state["schema"] != 1 or state["binding"] != model["binding"]:
        raise ValueError("state source/input/implementation binding differs")
    cursor = state["cursor"]
    if not isinstance(cursor, int) or isinstance(cursor, bool) or not 0 <= cursor <= len(model["A"]) * model["sweeps"]:
        raise ValueError("state cursor differs")
    if not isinstance(state["K"], list) or len(state["K"]) != len(model["A"]):
        raise ValueError("state block count differs")
    for r, k in enumerate(state["K"]):
        _real(k, "state coefficient")
        if k.shape != (len(model["A"][r]),) * 2:
            raise ValueError("state block shape differs")
    if not isinstance(state["history"], list) or len(state["history"]) != cursor or not math.isfinite(state["objective"]):
        raise ValueError("state history or objective differs")
    if state["seal"] != _seal(state):
        raise ValueError("state seal differs")


def compressed_residual(model, blocks, r, omit_self=False):
    z = model["S"][r].copy()
    for s, k in enumerate(blocks):
        if omit_self and s == r:
            continue
        m = _overlap(model, r, s)
        z -= (m @ k) @ m.T
    return sym(z)


def positive_part(matrix):
    if not np.isfinite(matrix).all():
        raise NumericalUnresolved("nonfinite PSD projection input")
    values, vectors = np.linalg.eigh(sym(matrix))
    result = sym((vectors * np.maximum(values, 0.0)) @ vectors.T)
    if not np.isfinite(result).all():
        raise NumericalUnresolved("nonfinite PSD projection result")
    return result


def _block_objective(k, c, z):
    kc = k @ c
    return float(np.einsum("ij,ji->", kc, kc) - 2.0 * np.einsum("ij,ij->", k, z))


def small_loss(model, blocks):
    linear, quadratic = 0.0, 0.0
    for r, k in enumerate(blocks):
        linear += float(np.einsum("ij,ij->", k, model["S"][r]))
        kc = k @ model["C"][r]
        quadratic += float(np.einsum("ij,ji->", kc, kc))
        for s in range(r + 1, len(blocks)):
            m = _overlap(model, r, s)
            quadratic += 2.0 * float(np.einsum("ij,ij->", (k @ m) @ blocks[s], m))
    value = model["tnorm2"] - 2.0 * linear + quadratic
    scale = 1.0 + model["tnorm2"] + 2.0 * abs(linear) + abs(quadratic)
    if not all(math.isfinite(x) for x in (linear, quadratic, value, scale)):
        raise NumericalUnresolved("nonfinite small-form residual contraction")
    if value < -POLICY["cancellation_eps"] * EPS * scale:
        raise NumericalUnresolved("small-form residual is significantly negative")
    return max(0.0, value)


def run(model, state=None, max_blocks=None, commit=None):
    """Advance fixed-order blocks; commit failures propagate before local adoption."""
    if state is None:
        state = initial_state(model)
    validate_state(model, state)
    if max_blocks is not None and (not isinstance(max_blocks, int) or isinstance(max_blocks, bool) or max_blocks < 0):
        raise ValueError("nonnegative block transport limit required")
    count = len(model["A"])
    end = count * model["sweeps"]
    stop = end if max_blocks is None else min(end, state["cursor"] + max_blocks)
    solves = 0
    while state["cursor"] < stop:
        cursor = state["cursor"]
        r = cursor % count
        z = compressed_residual(model, state["K"], r, omit_self=True)
        cih = model["Cih"][r]
        candidate = sym(cih @ positive_part(cih @ z @ cih) @ cih)
        solves += 1
        old = _block_objective(state["K"][r], model["C"][r], z)
        new = _block_objective(candidate, model["C"][r], z)
        if not math.isfinite(old) or not math.isfinite(new):
            raise NumericalUnresolved("nonfinite local block objective")
        margin = POLICY["adopt_eps"] * EPS * max(1.0, model["tnorm2"], abs(old), abs(new))
        accepted = bool(new < old - margin)
        delta = new - old if accepted else 0.0
        blocks = list(state["K"])
        if accepted:
            blocks[r] = candidate
        objective = state["objective"] + delta
        audit_delta = None
        if (cursor + 1) % count == 0:
            direct = small_loss(model, blocks)
            audit_delta = direct - objective
            if abs(audit_delta) > POLICY["sweep_relative"] * max(1.0, model["tnorm2"]):
                raise NumericalUnresolved("accumulated objective differs from sweep audit")
            objective = direct
        if not math.isfinite(objective):
            raise NumericalUnresolved("nonfinite block objective")
        item = {"step": cursor + 1, "group": r, "sweep": cursor // count,
                "accepted": accepted, "old_block": old, "candidate_block": new,
                "delta": delta, "objective": objective, "sweep_audit_delta": audit_delta}
        proposed = {"schema": 1, "binding": model["binding"], "cursor": cursor + 1,
                    "K": blocks, "objective": objective,
                    "history": state["history"] + [item]}
        proposed["seal"] = _seal(proposed)
        if commit is not None:
            commit(proposed)
        state = proposed
    return state, {"block_solves": solves, "complete": state["cursor"] == end}


def actual_factors(model, blocks):
    """Return W on actual supplied A, establishing allowed-group PSD support."""
    factors = []
    for h, k in zip(model["H"], blocks):
        values, vectors = np.linalg.eigh(sym(k))
        margin = POLICY["psd_eps"] * EPS * max(1.0, float(np.max(np.abs(values))))
        if values[0] < -margin:
            raise NumericalUnresolved("coefficient block is not numerically PSD")
        f = np.sqrt(np.maximum(values, 0.0))[:, None] * vectors.T
        factors.append(np.linalg.solve(h.T, f.T).T)
    return factors


def primal_audit(model, state):
    validate_state(model, state)
    factors = actual_factors(model, state["K"])
    original_loss, q_loss, discrepancy2 = 0.0, 0.0, 0.0
    d = len(model["T"])
    for first in range(0, d, POLICY["row_block"]):
        last = min(d, first + POLICY["row_block"])
        actual = np.zeros((last - first, d), dtype=np.float64)
        ideal = np.zeros_like(actual)
        for a, w, q, k in zip(model["A"], factors, model["Q"], state["K"]):
            x = w @ a
            actual += x[:, first:last].T @ x
            del x
            ideal += q[:, first:last].T @ (k @ q)
        target = _target_block(model, first, last)
        error = target - actual
        original_loss += float(np.einsum("ij,ij->", error, error))
        error = target - ideal
        q_loss += float(np.einsum("ij,ij->", error, error))
        error = actual - ideal
        discrepancy2 += float(np.einsum("ij,ij->", error, error))
    if not all(math.isfinite(x) for x in (original_loss, q_loss, discrepancy2)):
        raise NumericalUnresolved("nonfinite actual-support residual audit")
    return {"actual_group_factors": factors, "original_loss": original_loss,
            "q_form_loss": q_loss, "small_form_loss": small_loss(model, state["K"]),
            "support_reconstruction_difference": math.sqrt(discrepancy2)}


def witness_audit(model, coefficients):
    """Audit Y=T−sum Q^T coefficients Q, including actual-A spectral leakage."""
    d = len(model["T"])
    qvalue, norm2 = 0.0, 0.0
    for first in range(0, d, POLICY["row_block"]):
        last = min(d, first + POLICY["row_block"])
        target = _target_block(model, first, last)
        y = target.copy()
        for qr, kr in zip(model["Q"], coefficients):
            y -= qr[:, first:last].T @ (kr @ qr)
        qvalue += float(np.einsum("ij,ij->", y, target))
        norm2 += float(np.einsum("ij,ij->", y, y))
    gamma = 0.0
    maxima = []
    for a in model["A"]:
        compressed = sym((a @ model["T"]) @ a.T)
        for qr, kr in zip(model["Q"], coefficients):
            m = a @ qr.T
            compressed -= (m @ kr) @ m.T
        maximum = float(np.linalg.eigvalsh(sym(compressed))[-1])
        if not math.isfinite(maximum):
            raise NumericalUnresolved("nonfinite actual-group spectral leakage")
        maxima.append(maximum)
        gamma = max(gamma, maximum)
    if not all(math.isfinite(x) for x in (qvalue, norm2, gamma)):
        raise NumericalUnresolved("nonfinite witness contraction")
    norm = math.sqrt(max(0.0, norm2))
    numerator = qvalue - 4.0 * model["native"] * gamma
    if not math.isfinite(numerator):
        raise NumericalUnresolved("nonfinite leakage-corrected numerator")
    bound = 0.0 if norm == 0.0 else max(0.0, numerator) / norm
    return {"q": qvalue, "norm": norm, "gamma": gamma,
            "group_max_eigenvalues": maxima, "native_corrected_numerator": numerator,
            "bound": bound}


def polar_witness(model, state):
    validate_state(model, state)
    coefficients = []
    for r, k in enumerate(state["K"]):
        p = positive_part(compressed_residual(model, state["K"], r))
        ci = model["Ci"][r]
        coefficients.append(sym(k + ci @ p @ ci))
    report = witness_audit(model, coefficients)
    report["coefficients"] = coefficients
    return report
