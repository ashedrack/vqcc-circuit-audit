"""Decompile a deployed ANGLE_k circuit into an explicit AND-XOR DAG.

Symbolic execution over GF(2):
  - each qubit holds an affine expression: XOR of {const, atom literals, AND-node ids}
  - atoms: x0..x10 (selection bits) and w<j>_<b> (initial word-register contents,
    i.e. previous-batch bits — free inputs)
  - CCX a b t: creates node n = product(expr_a, expr_b); expr_t ^= {n}
  - CX a t: expr_t ^= expr_a   |   X t: expr_t ^= 1
  - CZ/Z/NEG: phase corrections — free, recorded but not part of the value DAG
  - HMR q b: measurement-erasure — records end-of-life for q, expr reset to zero
  - R q: reset assertion
Output: nodes list, per-output final expressions, lifetime stats, redundancy stats.
"""
import sys, os, json
from collections import Counter

class Expr:
    __slots__ = ("const", "atoms", "nodes")
    def __init__(self, const=0, atoms=frozenset(), nodes=frozenset()):
        self.const, self.atoms, self.nodes = const, atoms, nodes
    def xor(self, other):
        return Expr(self.const ^ other.const,
                    self.atoms ^ other.atoms,
                    self.nodes ^ other.nodes)
    def key(self):
        return (self.const, self.atoms, self.nodes)
    def __repr__(self):
        parts = []
        if self.const: parts.append("1")
        parts += sorted(self.atoms)
        parts += [f"n{n}" for n in sorted(self.nodes)]
        return "^".join(parts) if parts else "0"


def decompile(k, base="work33/deployed/dfthcsos"):
    import kickmix as km
    c = km.Circuit.from_file(f"{base}/angle_k_{k}.kmb", format="kmb")
    txt = str(c)
    return decompile_text(txt, nq=c.num_qubits)


def decompile_text(txt, nq=128):
    lines = [l.strip() for l in txt.splitlines() if l.strip()]
    # register map: q0-10 selection (x), words at q11.. in groups of 7
    def atom_of(q):
        if q <= 10:
            return f"x{q}"
        widx = (q - 11) // 7
        bit = (q - 11) % 7
        if widx < 5:
            return f"w{widx}_{bit}"
        return None  # workspace
    exprs = {}
    for q in range(nq):
        a = atom_of(q)
        exprs[q] = Expr(0, frozenset([a]) if a else frozenset())
    nodes = []           # (operand_a_expr_key, operand_b_expr_key, operands_repr)
    node_exprs = []      # store expr keys for analysis
    seen = {}            # expr-pair -> node id (dedup detection only)
    redundant = 0
    births = {}          # qubit -> instr index of last becoming-nonzero-ish (approx)
    deaths = {}
    hmr_count = 0
    cz_cond = 0
    ccx_targets_in_words = 0
    ccx_controls_using_words = 0
    first_use = {}
    last_use = {}

    def touch(q, i):
        if q not in first_use: first_use[q] = i
        last_use[q] = i

    for i, line in enumerate(lines):
        parts = line.split()
        op = parts[0]
        if op in ("REGISTER", "APPEND_TO_REGISTER", "INFO_TAG", "DEBUG_PRINT"):
            continue
        qs = []
        for p in parts[1:]:
            if p.startswith("q"):
                qs.append(int(p[1:]))
            if p == "if":
                break
        if op == "CCX" and len(qs) >= 3:
            a, b, t = qs[0], qs[1], qs[2]
            ea, eb = exprs[a], exprs[b]
            nid = len(nodes)
            nodes.append((ea.key(), eb.key()))
            seen_key = (ea.key(), eb.key())
            if seen_key in seen:
                redundant += 1
            else:
                seen[seen_key] = nid
            exprs[t] = exprs[t].xor(Expr(0, frozenset(), frozenset([nid])))
            if t >= 11 and t <= 45: ccx_targets_in_words += 1
            if a >= 11 and a <= 45 or b >= 11 and b <= 45: ccx_controls_using_words += 1
            for q in (a, b, t): touch(q, i)
        elif op == "CX" and len(qs) >= 2:
            a, t = qs[0], qs[1]
            exprs[t] = exprs[t].xor(exprs[a])
            for q in (a, t): touch(q, i)
        elif op == "X" and len(qs) >= 1:
            t = qs[0]
            exprs[t] = exprs[t].xor(Expr(1))
            touch(t, i)
        elif op == "CZ" or op == "Z" or op == "NEG":
            cz_cond += 1
        elif op == "HMR" and len(qs) >= 1:
            q = qs[0]
            deaths[q] = i
            exprs[q] = Expr()
            hmr_count += 1
            touch(q, i)
        elif op == "R" and len(qs) >= 1:
            exprs[qs[0]] = Expr()
        elif op in ("PUSH_CONDITION", "POP_CONDITION", "BIT_INVERT", "BIT_STORE0", "BIT_STORE1", "SWAP", "CSWAP", "CCZ"):
            if op in ("SWAP", "CSWAP"):
                pass  # rare; flag if hit
                print(f"  WARNING: {op} at line {i} — decompiler does not model it")
        # else ignore

    # outputs: word qubits 11..45
    outputs = {}
    for q in range(11, 46):
        outputs[q] = exprs[q]
    # stats
    nodecount = len(nodes)
    # operand type analysis: affine (has const/atoms xor) vs plain monomial (single atom/node)
    def classify(ek):
        const, atoms, ns = ek
        terms = len(atoms) + len(ns)
        if terms == 1 and const == 0:
            return "simple"     # product of plain atoms/nodes — monomial-style
        return "affine"         # product of XOR-sums — arithmetic-circuit style
    affine_ops = sum(1 for (ka, kb) in nodes if classify(ka) == "affine" or classify(kb) == "affine")
    # output node usage / sharing
    used = Counter()
    for q, e in outputs.items():
        for n in e.nodes:
            used[n] += 1
    shared = sum(1 for n, c in used.items() if c > 1)
    out_nodes = len(used)
    # lifetime of workspace qubits (birth=first non-HMR use, death=HMR)
    lifespans = []
    for q, d in deaths.items():
        if q in first_use and q > 45:
            lifespans.append(d - first_use[q])
    peak_ws = len(set(last_use) ) and max((q for q in last_use if q > 45), default=45) - 45
    stats = {
        "circuit": None,
        "and_nodes": nodecount,
        "redundant_nodes": redundant,
        "affine_operand_nodes": affine_ops,
        "simple_operand_nodes": nodecount - affine_ops,
        "outputs_covering_nodes": out_nodes,
        "shared_output_nodes": shared,
        "hmr_erasures": hmr_count,
        "phase_corr_ops": cz_cond,
        "ccx_direct_to_word": ccx_targets_in_words,
        "ccx_with_word_controls": ccx_controls_using_words,
        "max_workspace_qubit": int(peak_ws),
        "output_exprs": {str(q): repr(e) for q, e in list(outputs.items())[:3]},
    }
    return stats, nodes, outputs


if __name__ == "__main__":
    all_stats = []
    for k in range(15):
        stats, nodes, outputs = decompile(k)
        stats["circuit"] = k
        all_stats.append(stats)
        print(f"k={k}: nodes {stats['and_nodes']} redundant {stats['redundant_nodes']} "
              f"affine-ops {stats['affine_operand_nodes']} simple {stats['simple_operand_nodes']} "
              f"shared-out-nodes {stats['shared_output_nodes']}/{stats['outputs_covering_nodes']} "
              f"word-ctrl {stats['ccx_with_word_controls']} direct-to-word {stats['ccx_direct_to_word']} "
              f"maxws q{stats['max_workspace_qubit']}")
    json.dump(all_stats, open("chemcomp/decompile_stats.json", "w"), indent=1)
    print("\nsaved chemcomp/decompile_stats.json")
