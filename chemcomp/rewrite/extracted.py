# ---- cell 3: echo ----
def echo(t, d, a, b):
    # The two CNOTs let us copy a product, even with an unknown old target.
    d ^= t
    t ^= a & b
    d ^= t
    return t, d


from itertools import product

for t, d, a, b in product((0, 1), repeat=4):
    p = a & b
    assert echo(t, d, a, b) == (t ^ p, d ^ p)
print("One product, two updates  ·  16/16 inputs agree")
print("Example with a dirty first target")
print("t = 1, d = 0, a = b = 1   →   t, d =", echo(1, 0, 1, 1))

# ---- cell 39: instructions ----
def instructions(path):
    circuit = km.Circuit.from_file(str(path), format="kmb")
    buf = io.BytesIO()
    circuit.to_file(buf, format="kmx")
    return buf.getvalue().decode().splitlines()


def as_circuit(lines):
    buf = io.BytesIO(("\n".join(lines) + "\n").encode())
    return km.Circuit.from_file(buf, format="kmx")


def qubits(line):
    return [int(x[1:]) for x in line.split() if x.startswith("q")]


def pieces(lines):
    block = []
    for line in lines:
        if line.startswith(("CX ", "X ")) and " if " not in line:
            block.append(line)
        else:
            if block:
                yield block
                block = []
            yield line
    if block:
        yield block

# ---- cell 41: affine ----
WIDTH = 128
OFFSET = 1 << WIDTH


def affine(lines, labels):
    rows = [1 << p for p in labels]
    for line in lines:
        if line.startswith("X "):
            (target,) = qubits(line)
            rows[target] ^= OFFSET
        else:
            assert line.startswith("CX ")
            control, target = qubits(line)
            rows[target] ^= rows[control]
    return rows

# ---- cell 43: sparse_sweep ----
def sparse_sweep(matrix):
    rows = matrix.copy()
    todo = set(range(WIDTH))
    undo = []
    for i, row in enumerate(rows):
        if row & OFFSET:
            rows[i] ^= OFFSET
            undo.append((i,))
    while todo:
        p = min(todo, key=lambda i: (rows[i].bit_count(), i))
        todo.remove(p)
        bit = rows[p] & -rows[p]
        assert bit
        for other, value in enumerate(rows):
            if other != p and value & bit:
                rows[other] ^= rows[p]
                undo.append((p, other))
    labels = [r.bit_length() - 1 for r in rows]
    assert sorted(labels) == list(range(WIDTH))
    assert all(r == 1 << i for r, i in zip(rows, labels))
    program = []
    for op in reversed(undo):
        gate = "CX" if len(op) == 2 else "X"
        program.append(gate + "".join(f" q{labels[i]}" for i in op))
    return labels, program

# ---- cell 45: lavrentev_sweep ----
def mapped(line, labels):
    return re.sub(r"\bq(\d+)\b", lambda m: f"q{labels[int(m[1])]}", line)


def lavrentev_sweep(lines, threshold=20):
    """Sparse affine blocks with deferred wire labels. Vladislav Lavrentev, lightningv08."""
    physical = list(range(WIDTH))
    labels = physical.copy()
    output, changes = [], []
    for item in pieces(lines):
        if isinstance(item, str):
            output.append(mapped(item, labels))
            continue
        if len(item) >= threshold:
            wanted = affine(item, labels)
            after, short = sparse_sweep(wanted)
            if len(short) < len(item):
                actual = affine(short, physical)
                assert [actual[j] for j in after] == wanted
                changes.append((len(item), len(short)))
                labels = after
                output.extend(short)
                continue
        output.extend(mapped(line, labels) for line in item)

    # Pay for one final permutation, even for the clean scratch space.
    for i in physical:
        if labels[i] != i:
            j = labels.index(i)
            output.append(f"SWAP q{i} q{labels[i]}")
            labels[i], labels[j] = labels[j], labels[i]
    assert labels == physical
    return output, changes

# ---- cell 47: batch ----
def packed(bits):
    return int.from_bytes(np.packbits(bits, bitorder="little").tobytes(), "little")


def batch(k, words):
    if k < 0:
        return [0] * 35
    return [packed((col >> bit) & 1)
            for col in words[:, 5*k:5*k+5].T for bit in range(7)]


def boundary(k, words):
    n = len(words)
    addr = np.tile(np.arange(n), 2)
    select = [packed((addr >> i) & 1) for i in range(11)]
    left, right = batch(k - 1, words), batch(k, words)

    def state(a, b):
        return select + [u | (v << n) for u, v in zip(a, b)] + [0] * (WIDTH - 46)

    return state(left, right), state(right, left)

# ---- cell 49: audit ----
def audit(lines, k, words, drop_phase=False):
    q, wanted = boundary(k, words)
    ones = (1 << (2 * len(words))) - 1
    phase, measurements = [], {}
    skipped = False
    for line in lines[52:]:
        op, *args = line.split()
        wire = qubits(line)
        if op in ("Z", "CZ"):
            assert args[-2] == "if" and len(wire) == (1 if op == "Z" else 2)
            term = q[wire[0]] & q[wire[-1]]
            if drop_phase and not skipped and term:
                skipped = True
                continue
            phase[measurements[args[-1]]] ^= term
            continue
        assert "if" not in args
        if op == "HMR":
            measurements[args[1]] = len(phase)
            phase.append(q[wire[0]])
            q[wire[0]] = 0
        elif op == "CCX":
            a, b, t = wire
            q[t] ^= q[a] & q[b]
        elif op == "CX":
            a, t = wire
            q[t] ^= q[a]
        elif op == "X":
            q[wire[0]] ^= ones
        elif op == "SWAP":
            a, b = wire
            q[a], q[b] = q[b], q[a]
        else:
            raise ValueError(line)
    assert q == wanted
    bad = 0
    for term in phase:
        bad |= term
    return len(phase), bad.bit_count()