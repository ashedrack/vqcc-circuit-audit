# Copyright 2026 Syed Asad Ali. Licensed under Apache-2.0. Credits: Syed Asad Ali, working with a team of AI agents (GPT-6 Astra Pro, Gemini 4 Argon, Fable 5.2, Mythos 5.2 and Opus 5.5), with Claude Science supporting the research.
"""Exact small harmonic forms for integer projector-span replacements.

Pure arrays only. The caller owns the original target, cache identity, full-Q
quality, discrete trajectory and independent forward admission. No file or
physical source is opened here.
"""
from __future__ import annotations

from functools import lru_cache
import numpy as np

CREDIT = "Copyright 2026 Syed Asad Ali. Licensed under Apache-2.0. Credits: Syed Asad Ali, working with a team of AI agents (GPT-6 Astra Pro, Gemini 4 Argon, Fable 5.2, Mythos 5.2 and Opus 5.5), with Claude Science supporting the research."
EPS = np.finfo(np.float64).eps
GRAM_FLOOR = 1e-12
TIE_ULPS = 128.0
_PHASE = np.arange(128, dtype=np.float64) * (np.pi / 64.0)
_COS = np.cos(_PHASE)
_SIN = np.sin(_PHASE)


def _finite(value, name, ndim):
    raw = np.asarray(value)
    if np.iscomplexobj(raw):
        raise ValueError(f"{name}: real values required")
    out = np.asarray(raw, dtype=np.float64)
    if out.ndim != ndim or not out.size or not np.all(np.isfinite(out)):
        raise ValueError(f"{name}: finite nonempty {ndim}-dimensional array required")
    return out


def _integers(value, name, ndim, lower, upper):
    raw = np.asarray(value)
    if (raw.ndim != ndim or not raw.size
            or not np.issubdtype(raw.dtype, np.integer)
            or np.any(raw < lower) or np.any(raw > upper)):
        raise ValueError(f"{name}: integer array in [{lower},{upper}] required")
    return raw.astype(np.int64, copy=False)


@lru_cache(maxsize=75)
def _layout(n):
    if not isinstance(n, (int, np.integer)) or not 2 <= n <= 76:
        raise ValueError("2 through76 orbitals required")
    i, j = np.triu_indices(int(n))
    scale = np.where(i == j, 1.0, np.sqrt(2.0))
    return i, j, scale


def pack(matrices):
    raw = np.asarray(matrices)
    if np.iscomplexobj(raw):
        raise ValueError("real orbital matrices required")
    matrices = np.asarray(raw, dtype=np.float64)
    if (matrices.ndim < 2 or matrices.shape[-1] != matrices.shape[-2]
            or not np.all(np.isfinite(matrices))):
        raise ValueError("finite square orbital matrices required")
    i, j, scale = _layout(matrices.shape[-1])
    return matrices[..., i, j] * scale


def pack_projectors(vectors):
    raw = np.asarray(vectors)
    if np.iscomplexobj(raw):
        raise ValueError("real orbital vectors required")
    vectors = np.asarray(raw, dtype=np.float64)
    if vectors.ndim < 1 or not np.all(np.isfinite(vectors)):
        raise ValueError("finite orbital vectors required")
    i, j, scale = _layout(vectors.shape[-1])
    return vectors[..., i] * vectors[..., j] * scale


def validate_tree(edges, n):
    edges = _integers(edges, "tree", 2, 0, n - 1)
    if edges.shape != (n - 1, 2):
        raise ValueError("tree must have n-1 ordered parent-child edges")
    seen = {0}
    for p, c in edges:
        p, c = int(p), int(c)
        if p not in seen or c in seen:
            raise ValueError("tree must introduce each child from zero once")
        seen.add(c)
    if len(seen) != n:
        raise ValueError("tree does not cover every orbital")
    return edges


def decode_words(words, edges, *, normalize=True):
    raw = np.asarray(words)
    if raw.ndim not in (1, 2):
        raise ValueError("one or several word rows required")
    words = _integers(raw, "words", raw.ndim, 0, 127)
    n = words.shape[-1] + 1
    _layout(n)
    edges = validate_tree(edges, n)
    out = np.zeros(words.shape[:-1] + (n,), dtype=np.float64)
    out[..., 0] = 1.0
    for k, (p, c) in enumerate(edges):
        left, right = out[..., p].copy(), out[..., c].copy()
        co, si = _COS[words[..., k]], _SIN[words[..., k]]
        out[..., p] = co * left - si * right
        out[..., c] = si * left + co * right
    if normalize:
        norms = np.linalg.norm(out, axis=-1)
        if np.any(norms == 0) or not np.all(np.isfinite(norms)):
            raise ArithmeticError("invalid unitary decoder norm")
        out = out / norms[..., None]
    return out


def suffix_columns(words, edges):
    words = _integers(words, "word rows", 2, 0, 127)
    rows, angles = words.shape
    n = angles + 1
    edges = validate_tree(edges, n)
    parent = np.empty((rows, angles, n), dtype=np.float64)
    child = np.empty_like(parent)
    for row in range(rows):
        suffix = np.eye(n)
        for k in range(angles - 1, -1, -1):
            p, c = edges[k]
            vp, vc = suffix[:, p].copy(), suffix[:, c].copy()
            parent[row, k], child[row, k] = vp, vc
            co, si = _COS[words[row, k]], _SIN[words[row, k]]
            suffix[:, p] = co * vp + si * vc
            suffix[:, c] = -si * vp + co * vc
    return parent, child


def projector_basis(vector, parent_amplitude, suffix_parent, suffix_child, theta):
    vector = _finite(vector, "vector", 1)
    vp = _finite(suffix_parent, "suffix parent", 1)
    vc = _finite(suffix_child, "suffix child", 1)
    if vp.shape != vector.shape or vc.shape != vector.shape:
        raise ValueError("suffix/vector shape disagreement")
    a, theta = float(parent_amplitude), float(theta)
    if not np.isfinite(a) or not np.isfinite(theta):
        raise ValueError("finite amplitude and angle required")
    w = vector - a * (np.cos(theta) * vp + np.sin(theta) * vc)
    aa = a * a
    matrices = np.empty((5, len(vector), len(vector)), dtype=np.float64)
    matrices[0] = np.outer(w, w) + (aa / 2.0) * (np.outer(vp, vp) + np.outer(vc, vc))
    matrices[1] = a * (np.outer(w, vp) + np.outer(vp, w))
    matrices[2] = a * (np.outer(w, vc) + np.outer(vc, w))
    matrices[3] = (aa / 2.0) * (np.outer(vp, vp) - np.outer(vc, vc))
    matrices[4] = (aa / 2.0) * (np.outer(vp, vc) + np.outer(vc, vp))
    return pack(matrices)


def coordinate_basis(words, edges, column, *, suffix=None):
    """Convenience basis builder; production may provide cached suffix columns."""
    words = _integers(words, "word rows", 2, 0, 127)
    if len(words) not in (1, 2):
        raise ValueError("one or two represented rows required")
    n = words.shape[1] + 1
    edges = validate_tree(edges, n)
    if not isinstance(column, (int, np.integer)) or not 0 <= column < n - 1:
        raise ValueError("valid tree-angle column required")
    if suffix is None:
        vp, vc = suffix_columns(words, edges)
    else:
        if not isinstance(suffix, (tuple, list)) or len(suffix) != 2:
            raise ValueError("parent/child suffix pair required")
        vp, vc = (_finite(x, "suffix", 3) for x in suffix)
        if vp.shape != (len(words), n - 1, n) or vc.shape != vp.shape:
            raise ValueError("wrong suffix shapes")
    prefix = np.zeros((len(words), n), dtype=np.float64)
    prefix[:, 0] = 1.0
    for k, (p, c) in enumerate(edges[:column]):
        left, right = prefix[:, p].copy(), prefix[:, c].copy()
        co, si = _COS[words[:, k]], _SIN[words[:, k]]
        prefix[:, p] = co * left - si * right
        prefix[:, c] = si * left + co * right
    vectors = decode_words(words, edges, normalize=False)
    p, c = edges[column]
    if np.any(prefix[:, c] != 0):
        raise ArithmeticError("tree child was not zero before introduction")
    return np.concatenate([
        projector_basis(vectors[r], prefix[r, p], vp[r, column], vc[r, column],
                        _PHASE[words[r, column]])
        for r in range(len(words))], axis=0)


def helper_parity(words):
    words = np.asarray(words)
    return ((words >> 6) ^ ((words >> 5) & 1)).astype(np.uint8)


def legal_word_grid(helpers, xor_masks=None):
    helpers = _integers(helpers, "helpers", 1, 0, 1)
    if len(helpers) not in (1, 2):
        raise ValueError("one or two helpers required")
    if xor_masks is None:
        masks = np.zeros(len(helpers), dtype=np.int64)
    else:
        masks = _integers(xor_masks, "XOR masks", 1, 0, 127)
    if masks.shape != helpers.shape or masks[0] != 0:
        raise ValueError("matching masks and an unmasked first row required")
    base = np.arange(128, dtype=np.int64)
    base = base[helper_parity(base) == helpers[0]]
    words = base[:, None] ^ masks[None, :]
    if len(base) != 64 or not np.all(helper_parity(words) == helpers[None, :]):
        raise ValueError("partner mask does not implement the declared helper")
    return words.astype(np.uint8)


def harmonic_coefficients(words):
    words = _integers(words, "candidate words", 2, 0, 127)
    count, rows = words.shape
    if rows not in (1, 2) or not 1 <= count <= 64:
        raise ValueError("one through64 candidates, one or two rows required")
    angles = _PHASE[words]
    harmonics = np.stack((np.ones_like(angles), np.cos(angles), np.sin(angles),
                          np.cos(2.0 * angles), np.sin(2.0 * angles)), axis=-1)
    result = np.zeros((count, rows, 5 * rows), dtype=np.float64)
    for row in range(rows):
        result[:, row, 5 * row:5 * row + 5] = harmonics[:, row]
    return result


def make_context(Q, QT, removed, removed_T, moment):
    Q, QT = _finite(Q, "Q", 2), _finite(QT, "QT", 2)
    L, LT = _finite(removed, "removed", 2), _finite(removed_T, "removed_T", 2)
    u = _finite(moment, "moment", 1)
    if (Q.shape != QT.shape or Q.shape[0] > Q.shape[1]
            or L.shape != LT.shape or L.shape[1] != Q.shape[1]
            or len(L) not in (1, 2) or len(L) > len(Q) or u.shape != (Q.shape[1],)):
        raise ValueError("orthogonal-context shapes disagree")
    coordinates = L @ Q.T
    orth = float(np.linalg.norm(L @ L.T - np.eye(len(L))))
    membership = float(np.linalg.norm(coordinates @ Q - L))
    target_defect = float(np.linalg.norm(coordinates @ QT - LT))
    if orth > 1e-10 or membership > 1e-8 * max(1.0, float(np.linalg.norm(L))):
        raise ValueError("removed directions are not orthonormal members of Q")
    if target_defect > 1e-8 * max(1.0, float(np.linalg.norm(LT))):
        raise ValueError("removed target products disagree with QT")
    return dict(Q=Q, QT=QT, removed=L, removed_T=LT, moment=u,
                removed_coordinates=coordinates,
                diagnostics=dict(removed_orthogonality=orth,
                                 removed_membership=membership,
                                 removed_target_defect=target_defect))


def residual_forms(B, BT, context):
    B, BT = _finite(B, "basis", 2), _finite(BT, "basis target", 2)
    Q, QT, L, LT = (context[x] for x in ("Q", "QT", "removed", "removed_T"))
    if B.shape != BT.shape or B.shape[1] != Q.shape[1] or len(B) > 10:
        raise ValueError("thin basis/target shapes disagree")
    # Fixed cache integration policy: the same two linear residualization
    # passes act on the rows and their actual target products. Coefficients
    # come from R before either array is changed in the current pass.
    R, RT = B.copy(), BT.copy()
    for _ in range(2):
        bq, bl = R @ Q.T, R @ L.T
        R = R - bq @ Q + bl @ L
        RT = RT - bq @ QT + bl @ LT
    coupling = RT @ Q.T - (RT @ L.T) @ context["removed_coordinates"]
    N = RT @ R.T
    return dict(S=R @ R.T, N=(N + N.T) * 0.5,
                J=coupling @ coupling.T, r=R @ context["moment"],
                raw=B @ B.T, removed_count=len(L))


def _small_forms(forms):
    S, N, J, raw = (_finite(forms[k], k, 2) for k in ("S", "N", "J", "raw"))
    r = _finite(forms["r"], "r", 1)
    size = len(S)
    if any(x.shape != (size, size) for x in (S, N, J, raw)) or r.shape != (size,):
        raise ValueError("small-form shapes disagree")
    for name, x in zip(("S", "N", "J", "raw"), (S, N, J, raw)):
        if np.linalg.norm(x - x.T) > 1e-10 * max(1.0, float(np.linalg.norm(x))):
            raise ValueError(f"{name}: symmetric small form required")
    return S, N, J, raw, r


def score_candidates(forms, coefficients, *, eta=100.0, gram_floor=GRAM_FLOOR):
    coefficients = _finite(coefficients, "coefficients", 3)
    S, N, J, raw, r = _small_forms(forms)
    count, rows, size = coefficients.shape
    eta, gram_floor = float(eta), float(gram_floor)
    if (rows not in (1, 2) or rows != forms["removed_count"]
            or not 1 <= count <= 64 or size != len(S)
            or not np.isfinite(eta) or eta < 0
            or gram_floor != GRAM_FLOOR):
        raise ValueError("candidate dimensions, nonnegative eta and fixed rank guard required")
    gains = np.full(count, -np.inf)
    valid = np.zeros(count, dtype=bool)
    minimum = np.full(count, np.nan)
    maximum = np.full(count, np.nan)
    raw_norm2 = np.zeros((count, rows))
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        if rows == 1:
            c = coefficients[:, 0]
            raw_norm2[:, 0] = np.einsum("ni,ij,nj->n", c, raw, c)
            s = np.einsum("ni,ij,nj->n", c, S, c)
            nonzero = raw_norm2[:, 0] > 0.0
            minimum[nonzero] = s[nonzero] / raw_norm2[nonzero, 0]
            maximum[nonzero] = minimum[nonzero]
            valid = nonzero & (minimum > gram_floor * np.maximum(1.0, maximum))
            n = np.einsum("ni,ij,nj->n", c[valid], N, c[valid])
            j = np.einsum("ni,ij,nj->n", c[valid], J, c[valid])
            moment = c[valid] @ r
            gains[valid] = 2.0 * j / s[valid] + (n / s[valid]) ** 2 + eta * moment ** 2 / s[valid]
        else:
            for k, C in enumerate(coefficients):
                raw_norm2[k] = np.diag(C @ raw @ C.T)
                if np.any(raw_norm2[k] <= 0.0):
                    continue
                C = C / np.sqrt(raw_norm2[k])[:, None]
                M = C @ S @ C.T
                M = (M + M.T) * 0.5
                eig = np.linalg.eigvalsh(M)
                minimum[k], maximum[k] = eig[0], eig[-1]
                if eig[0] <= gram_floor * max(1.0, float(eig[-1])):
                    continue
                lower = np.linalg.cholesky(M)
                n, j, moment = C @ N @ C.T, C @ J @ C.T, C @ r
                nw = np.linalg.solve(lower, np.linalg.solve(lower, n).T).T
                jw = np.linalg.solve(lower, np.linalg.solve(lower, j).T).T
                mw = np.linalg.solve(lower, moment)
                gains[k] = 2.0 * np.trace(jw) + np.sum(nw * nw) + eta * (mw @ mw)
                valid[k] = True
    if not np.all(np.isfinite(gains[valid])):
        raise FloatingPointError("nonfinite candidate capture")
    return dict(gains=gains, valid=valid, normalized_gram_min=minimum,
                normalized_gram_max=maximum, raw_norm_squared=raw_norm2,
                eta=eta, gram_floor=gram_floor)


def select_candidate(scores, incumbent_index, candidate_words, current_objective):
    words = _integers(candidate_words, "candidate words", 2, 0, 127)
    gains, valid = np.asarray(scores["gains"]), np.asarray(scores["valid"])
    objective = float(current_objective)
    if (gains.shape != (len(words),) or valid.shape != gains.shape or valid.dtype != bool
            or not isinstance(incumbent_index, (int, np.integer))
            or not 0 <= incumbent_index < len(words)
            or not np.isfinite(objective) or objective < 0):
        raise ValueError("invalid candidate selection inputs")
    old = int(incumbent_index)
    if not valid[old] or not np.isfinite(gains[old]):
        raise ArithmeticError("incumbent fails the fixed full-rank condition")
    if not np.all(np.isfinite(gains[valid])):
        raise FloatingPointError("nonfinite admissible score")
    best_gain = float(np.max(gains[valid]))
    old_gain = float(gains[old])
    tolerance = TIE_ULPS * EPS * max(1.0, abs(old_gain), abs(best_gain), abs(objective))
    if best_gain <= old_gain + tolerance:
        chosen = old
    else:
        tied = np.flatnonzero(valid & (gains >= best_gain - tolerance))
        chosen = min(map(int, tied), key=lambda k: tuple(map(int, words[k])))
        if gains[chosen] <= old_gain + tolerance:
            chosen = old
    improvement = float(gains[chosen] - old_gain)
    return dict(index=chosen, incumbent_index=old, accepted=chosen != old,
                improvement=improvement, incumbent_gain=old_gain,
                selected_gain=float(gains[chosen]), tie_guard=tolerance,
                valid_count=int(np.count_nonzero(valid)))


def projector_gain(P, PT, context, *, eta=100.0, gram_floor=GRAM_FLOOR):
    P, PT = _finite(P, "projector rows", 2), _finite(PT, "projector target", 2)
    if len(P) != len(context["removed"]) or P.shape != PT.shape:
        raise ValueError("one projector per removed direction required")
    forms = residual_forms(P, PT, context)
    scores = score_candidates(forms, np.eye(len(P))[None, :, :], eta=eta, gram_floor=gram_floor)
    if not scores["valid"][0]:
        raise ArithmeticError("direct candidate fails the fixed full-rank condition")
    return float(scores["gains"][0]), {
        key: value[0].copy() if isinstance(value[0], np.ndarray) else value[0].item()
        for key, value in scores.items() if isinstance(value, np.ndarray)}


def linear_grid_scores(B, gradient_rows, candidate_words):
    """Return negative linear objective values; larger means a better proposal.

    Subtract the incumbent value to obtain predicted gain. This is a ranking
    heuristic only and is never a finite-step acceptance certificate.
    """
    B = _finite(B, "basis", 2)
    gradients = _finite(gradient_rows, "gradient rows", 2)
    C = harmonic_coefficients(candidate_words)
    if B.shape != (5 * len(gradients), gradients.shape[1]) or C.shape[1] != len(gradients):
        raise ValueError("harmonic/gradient shapes disagree")
    contractions = B @ gradients.T
    return -np.einsum("nrb,br->n", C, contractions)
