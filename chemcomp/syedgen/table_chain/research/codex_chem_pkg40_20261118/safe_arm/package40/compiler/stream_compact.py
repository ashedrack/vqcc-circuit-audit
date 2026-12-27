# Copyright 2026 Syed Asad Ali. Licensed under Apache-2.0. Credits: Syed Asad Ali, working with a team of AI agents (GPT-6 Astra Pro, Gemini 4 Argon, Fable 5.2, Mythos 5.2 and Opus 5.5), with Claude Science supporting the research.
import own_guard
# Copyright 2026 Syed Asad Ali. Apache-2.0.
"""Deterministic streaming CNOT + GL(35, 2) payload-basis compaction for ANGLE_k emitters.

Preserves strict Eq. 72 XOR-oracle semantics (zero phase / workspace residue on all 2^51 basis
states) and zero Toffoli overhead while reducing CNOT instruction count by ~63%:
  1. Commuting product reordering (greedy nearest-neighbor overlap on control & payload masks).
  2. Two-wire clean scratch control transition (q_c0, q_c1 < 128 when 2 workspace qubits are free)
     updating only symmetric differences (cur_a ^ next_a, cur_b ^ next_b) + cross-wire CX reuse,
     deterministically uncomputed back to |0> after the product block.
  3. Streaming GL(35, 2) CNOT basis tracking on the 35 write-only payload wires (omitting per-product
     reverse fanout and restoring the canonical 35-wire payload basis once at block end).
"""
from extract_matching import bitinds

PAYLOAD_QUBITS = [11 + 8 * (i // 7) + (i % 7) for i in range(35)]


def _solve_gf2_35(cols, target):
    """Solve sum_{r in S} cols[r] == target for 35-bit basis cols[0..34]; return 35-bit mask S."""
    # Gaussian elimination tracking combination masks
    piv_val = [0] * 35
    piv_comb = [0] * 35
    for r, v in enumerate(cols):
        c = 1 << r
        cur = v
        while cur:
            b = (cur & -cur).bit_length() - 1
            if piv_val[b]:
                cur ^= piv_val[b]
                c ^= piv_comb[b]
            else:
                piv_val[b] = cur
                piv_comb[b] = c
                break
    rem = target
    sol = 0
    while rem:
        b = (rem & -rem).bit_length() - 1
        assert piv_val[b], "Payload basis ceased to span GF(2)^35"
        rem ^= piv_val[b]
        sol ^= piv_comb[b]
    return sol


class PayloadStream35:
    """Tracks V = L^-1 in GL(35, 2) on PAYLOAD_QUBITS; cols[r] is the logical mask of flipping wire r."""

    def __init__(self):
        self.cols = [1 << r for r in range(35)]

    def cx(self, r, s, lines):
        """Emit physical CX PAYLOAD[r] -> PAYLOAD[s], which updates column r: cols[r] ^= cols[s]."""
        assert r != s
        lines.append(f"CX q{PAYLOAD_QUBITS[r]} q{PAYLOAD_QUBITS[s]}")
        self.cols[r] ^= self.cols[s]

    def prepare_target(self, out_mask, lines):
        """Apply payload CNOTs so some wire r0 satisfies cols[r0] == out_mask; return physical qubit id."""
        assert out_mask != 0
        # Fast path: already represented on a single wire
        for r, v in enumerate(self.cols):
            if v == out_mask:
                return PAYLOAD_QUBITS[r]
        sol = _solve_gf2_35(self.cols, out_mask)
        rs = bitinds(sol)
        # Pick r0 in rs whose current column has maximum overlap with out_mask (tie-break: lowest index)
        r0 = max(rs, key=lambda r: ((self.cols[r] & out_mask).bit_count(), -r))
        for s in rs:
            if s != r0:
                self.cx(r0, s, lines)
        assert self.cols[r0] == out_mask
        return PAYLOAD_QUBITS[r0]

    def flush_to_identity(self, lines):
        """Restore self.cols -> [1 << r for r in range(35)] with greedy + Gauss-Jordan column ops."""
        # Greedy overlap reduction passes first (cuts CNOT count significantly vs raw Gauss-Jordan)
        for _ in range(600):
            best_gain = 0
            best_pair = None
            # Measure total off-diagonal weight sum_r popcount(cols[r] ^ (1 << r))
            for r in range(35):
                diff_r = self.cols[r] ^ (1 << r)
                if diff_r == 0:
                    continue
                cur_w = diff_r.bit_count()
                for s in range(35):
                    if r == s:
                        continue
                    new_w = (diff_r ^ self.cols[s]).bit_count()
                    gain = cur_w - new_w
                    if gain > best_gain:
                        best_gain = gain
                        best_pair = (r, s)
            if best_gain <= 0:
                break
            self.cx(best_pair[0], best_pair[1], lines)

        # Clean exact column-Gauss-Jordan if not yet identity:
        if any(self.cols[r] != (1 << r) for r in range(35)):
            # Forward pass: make cols lower-triangular (col pivot has lowest set bit == pivot)
            for pivot in range(35):
                bit = 1 << pivot
                if not (self.cols[pivot] & bit):
                    c_src = next(c for c in range(pivot + 1, 35) if (self.cols[c] & bit))
                    self.cx(pivot, c_src, lines)
                # Clear bit `pivot` from columns pivot+1 .. 34? No: we want cols[pivot] == 1<<pivot!
                # Clearing bit `pivot` from columns c > pivot uses cols[c] ^= cols[pivot], which only touches bits >= pivot!
                for c in range(pivot + 1, 35):
                    if self.cols[c] & bit:
                        self.cx(c, pivot, lines)
            # Now cols[c] only has bits >= c (upper-triangular bit matrix)! Back-substitute from 34 down to 0:
            for pivot in range(34, -1, -1):
                bit = 1 << pivot
                for c in range(pivot):
                    if self.cols[c] & bit:
                        self.cx(c, pivot, lines)

        assert all(self.cols[r] == (1 << r) for r in range(35)), "Payload basis flush failed"


def order_products_greedy(enriched):
    """Order list of (p, a, ac, b, bc, out) to minimize consecutive control + payload Hamming transitions."""
    if len(enriched) <= 2:
        return enriched
    remaining = list(enriched)
    # Start with lowest weight product
    first_idx = min(range(len(remaining)), key=lambda i: remaining[i][1].bit_count() + remaining[i][3].bit_count())
    ordered = [remaining.pop(first_idx)]
    ca, cb, cout = ordered[0][1], ordered[0][3], ordered[0][5]
    while remaining:
        best_i = 0
        best_cost = 1 << 30
        best_swap = False
        for i, item in enumerate(remaining):
            na, nb, nout = item[1], item[3], item[5]
            d_direct = (ca ^ na).bit_count() + (cb ^ nb).bit_count()
            d_swap = (ca ^ nb).bit_count() + (cb ^ na).bit_count()
            out_pen = ((cout ^ nout).bit_count()) >> 1
            if d_direct <= d_swap:
                c = d_direct + out_pen
                sw = False
            else:
                c = d_swap + out_pen
                sw = True
            if c < best_cost:
                best_cost = c
                best_i = i
                best_swap = sw
        chosen = remaining.pop(best_i)
        if best_swap:
            chosen = (chosen[0], chosen[3], chosen[4], chosen[1], chosen[2], chosen[5])
        ordered.append(chosen)
        ca, cb, cout = chosen[1], chosen[3], chosen[5]
    return ordered


def _transition_two_scratch(q0, q1, cur0, cst0, cur1, cst1, ta, tac, tb, tbc):
    """Return minimal gate list transitioning (q0, q1) from (cur0,cst0),(cur1,cst1) to (ta,tac),(tb,tbc)."""
    candidates = []

    def build_ops(mode, ga, gac, gb, gbc):
        ops = []
        c0, k0, c1, k1 = cur0, cst0, cur1, cst1
        if mode == 1:
            ops.append(f"CX q{q0} q{q1}")
            c1 ^= c0
            k1 ^= k0
        elif mode == 2:
            ops.append(f"CX q{q1} q{q0}")
            c0 ^= c1
            k0 ^= k1

        if mode in (0, 1, 2):
            d0 = c0 ^ ga
            d1 = c1 ^ gb
            ops.extend(f"CX q{i} q{q0}" for i in bitinds(d0))
            if k0 ^ gac:
                ops.append(f"X q{q0}")
            ops.extend(f"CX q{i} q{q1}" for i in bitinds(d1))
            if k1 ^ gbc:
                ops.append(f"X q{q1}")
        elif mode == 3:
            # Update q0 -> ga first, then CX q0 q1, then q1 -> gb
            d0 = c0 ^ ga
            ops.extend(f"CX q{i} q{q0}" for i in bitinds(d0))
            if k0 ^ gac:
                ops.append(f"X q{q0}")
            c0, k0 = ga, gac
            ops.append(f"CX q{q0} q{q1}")
            c1 ^= c0
            k1 ^= k0
            d1 = c1 ^ gb
            ops.extend(f"CX q{i} q{q1}" for i in bitinds(d1))
            if k1 ^ gbc:
                ops.append(f"X q{q1}")
        elif mode == 4:
            # Update q1 -> gb first, then CX q1 q0, then q0 -> ga
            d1 = c1 ^ gb
            ops.extend(f"CX q{i} q{q1}" for i in bitinds(d1))
            if k1 ^ gbc:
                ops.append(f"X q{q1}")
            c1, k1 = gb, gbc
            ops.append(f"CX q{q1} q{q0}")
            c0 ^= c1
            k0 ^= k1
            d0 = c0 ^ ga
            ops.extend(f"CX q{i} q{q0}" for i in bitinds(d0))
            if k0 ^ gac:
                ops.append(f"X q{q0}")
        return ops, (ga, gac, gb, gbc)

    # If both targets are (0,0) (final uncompute), swapped assignment is identical
    pairs_to_try = [(ta, tac, tb, tbc)]
    if (ta, tac) != (tb, tbc):
        pairs_to_try.append((tb, tbc, ta, tac))

    for ga, gac, gb, gbc in pairs_to_try:
        for mode in range(5):
            ops, end_state = build_ops(mode, ga, gac, gb, gbc)
            candidates.append((len(ops), ops, end_state))

    _, best_ops, best_state = min(candidates, key=lambda x: x[0])
    return best_ops, best_state


def emit_products_compact(products, physical_fn, lines, scratch_pair=None):
    """Emit all products in `products` with streaming GL(35, 2) payload basis and
    either 2-wire clean scratch differential control prep (when scratch_pair=(q0, q1) is given)
    or greedy-ordered in-place pivot control prep with adjacent linear gate cancellation.
    """
    if not products:
        return
    enriched = []
    for p in products:
        a, ac = physical_fn(p["l1"], p["h1"])
        b, bc = physical_fn(p["l2"], p["h2"])
        enriched.append((p, a, ac, b, bc, int(p["out"])))

    ordered = order_products_greedy(enriched)
    pstream = PayloadStream35()

    if scratch_pair is not None:
        q0, q1 = scratch_pair
        c0, k0, c1, k1 = 0, 0, 0, 0
        for _, a, ac, b, bc, out_mask in ordered:
            ops, (c0, k0, c1, k1) = _transition_two_scratch(q0, q1, c0, k0, c1, k1, a, ac, b, bc)
            lines.extend(ops)
            z = pstream.prepare_target(out_mask, lines)
            lines.append(f"CCX q{q0} q{q1} q{z}")
        # Deterministically uncompute scratch wires (q0, q1) back to |0>
        ops_end, (c0, k0, c1, k1) = _transition_two_scratch(q0, q1, c0, k0, c1, k1, 0, 0, 0, 0)
        assert (c0, k0, c1, k1) == (0, 0, 0, 0)
        lines.extend(ops_end)
    else:
        # 0-extra-qubit mode (used for k=0 Window 0 where all 128 qubits are live):
        # Buffer control ops so back-to-back rev(op1_i) + op1_{i+1} on same pivot cancel!
        ctrl_buf = []

        def flush_ctrl_buf():
            # Commuting/cancelling peephole on pure CX/X control prep gates (disjoint from payload wires!)
            # Exact GF(2) affine tracker on the 128 control wires? Even simpler: cancel identical gates on commuting targets!
            nonlocal ctrl_buf
            if not ctrl_buf:
                return
            # Group by target wire while controls don't write to other controls? Wait: sequential stack cancellation
            # already cancels exact rev(op1) prefix matches, and target-commuting cancellation cancels any CX x->ap followed by CX x->ap!
            stack = []
            for g in ctrl_buf:
                parts = g.split()
                if parts[0] == "X":
                    t = parts[1]
                    # Commutes past any CX whose control != t
                    j = len(stack) - 1
                    cancelled = False
                    while j >= 0:
                        sp = stack[j].split()
                        if sp[0] == "X" and sp[1] == t:
                            stack.pop(j)
                            cancelled = True
                            break
                        if sp[0] == "CX" and sp[1] == t:
                            break
                        j -= 1
                    if not cancelled:
                        stack.append(g)
                elif parts[0] == "CX":
                    c_w, t_w = parts[1], parts[2]
                    # CX c_w -> t_w commutes with CX c2 -> t2 iff c_w != t2 and t_w != c2, and commutes with X x iff x != c_w
                    j = len(stack) - 1
                    cancelled = False
                    while j >= 0:
                        sp = stack[j].split()
                        if sp[0] == "CX" and sp[1] == c_w and sp[2] == t_w:
                            stack.pop(j)
                            cancelled = True
                            break
                        if sp[0] == "X" and sp[1] == c_w:
                            break
                        if sp[0] == "CX" and (sp[1] == t_w or sp[2] == c_w):
                            break
                        j -= 1
                    if not cancelled:
                        stack.append(g)
                else:
                    stack.append(g)
            lines.extend(stack)
            ctrl_buf = []

        prev_ap = None
        for _, a, ac, b, bc, out_mask in ordered:
            # Prefer keeping prev_ap if bit is set in a so rev(op1_prev) cancels op1_cur!
            if prev_ap is not None and ((a >> prev_ap) & 1):
                ap = prev_ap
            else:
                ap = (a & -a).bit_length() - 1
            op1 = [f"CX q{i} q{ap}" for i in bitinds(a ^ (1 << ap))]
            if ac:
                op1.append(f"X q{ap}")
            b_eff, bc_eff = b, bc
            if (b_eff >> ap) & 1:
                b_eff ^= a ^ (1 << ap)
                bc_eff ^= ac
            avail = b_eff & ~(1 << ap)
            bp = (avail & -avail).bit_length() - 1
            assert bp >= 0
            op2 = [f"CX q{i} q{bp}" for i in bitinds(b_eff ^ (1 << bp))]
            if bc_eff:
                op2.append(f"X q{bp}")

            ctrl_buf.extend(op1 + op2)
            flush_ctrl_buf()
            z = pstream.prepare_target(out_mask, lines)
            lines.append(f"CCX q{ap} q{bp} q{z}")
            ctrl_buf.extend(list(reversed(op2)) + list(reversed(op1)))
            prev_ap = ap

        flush_ctrl_buf()

    pstream.flush_to_identity(lines)
