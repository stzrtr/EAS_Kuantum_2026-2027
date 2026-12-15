"""Algoritma Shor dua-register untuk ECDLP pada E(GF(17)): y^2 = x^3 + 9x + 1.

Bagian A : referensi ideal N = 42 (perhitungan matriks/FFT, BUKAN sirkuit).
Bagian B : sirkuit qubit N = 2^9 = 512 (QFT manual + oracle reversibel), Qiskit Aer.

Pakai:  pip install qiskit qiskit-aer matplotlib
        python ecdlp_shor.py
"""
import json, math, os, time
import numpy as np
from qiskit import QuantumCircuit, QuantumRegister, ClassicalRegister, transpile
from qiskit.circuit.library import MCXGate
from qiskit.quantum_info import Operator
from qiskit_aer import AerSimulator

# ---------------------------------------------------------------- kurva eliptik
p, a, b = 17, 9, 1
O = None                                   # titik di tak hingga

def add(P1, P2):
    if P1 is O: return P2
    if P2 is O: return P1
    (x1, y1), (x2, y2) = P1, P2
    if x1 == x2 and (y1 + y2) % p == 0: return O
    if P1 == P2: lam = (3 * x1 * x1 + a) * pow(2 * y1, -1, p) % p
    else:        lam = (y2 - y1) * pow(x2 - x1, -1, p) % p
    x3 = (lam * lam - x1 - x2) % p
    return (x3, (lam * (x1 - x3) - y1) % p)

def mul(k, Pt):
    R = O
    for _ in range(k): R = add(R, Pt)
    return R

# Penyandian titik: indeks 0 = O, sisanya urut koordinat (tidak memakai log diskret)
POINTS = [O] + [(x, y) for x in range(p) for y in range(p)
                if (y * y - x**3 - a * x - b) % p == 0]
INDEX = {pt: i for i, pt in enumerate(POINTS)}
P = (0, 1)
r = next(n for n in range(1, 100) if mul(n, P) is O)
assert len(POINTS) == 21 and r == 21

n = 9                                      # qubit per register kontrol
N = 2 ** n                                 # 512 >= r^2 = 441
T = 5                                      # qubit register titik
SHOTS = 2048

# ------------------------------------------------------------------ QFT manual
def qft(m):
    """QFT m qubit dari gerbang H, CP, SWAP (urutan bit Qiskit: qubit 0 = LSB)."""
    qc = QuantumCircuit(m, name="QFT")
    for j in reversed(range(m)):
        qc.h(j)
        for k in reversed(range(j)):
            qc.cp(math.pi / 2 ** (j - k), k, j)
    for i in range(m // 2):
        qc.swap(i, m - 1 - i)
    return qc

def test_qft(max_m=9):
    errs = {}
    for m in range(1, max_m + 1):
        M = 2 ** m
        jk = np.outer(np.arange(M), np.arange(M)) % M
        F = np.exp(2j * np.pi * jk / M) / np.sqrt(M)
        errs[m] = float(np.max(np.abs(Operator(qft(m)).data - F)))
        assert errs[m] < 1e-9
    return errs

# -------------------------------------------------------------- oracle reversibel
def permutation(S):
    """Peta indeks titik R -> R + S; indeks 21..31 (tak terpakai) tetap."""
    f = list(range(2 ** T))
    for i, R in enumerate(POINTS):
        f[i] = INDEX[add(R, S)]
    return f

def synthesize(f):
    """Sintesis berbasis transformasi (Miller-Maslov-Dueck): daftar (kontrol, target)."""
    g, gates = list(f), []
    def apply(ctrl, t):
        gates.append((ctrl, t))
        for i in range(len(g)):
            if g[i] & ctrl == ctrl: g[i] ^= 1 << t
    for x in range(len(g)):
        for t in range(T):                 # nyalakan bit yang kurang
            if x >> t & 1 and not g[x] >> t & 1: apply(g[x], t)
        for t in range(T):                 # matikan bit yang berlebih
            if g[x] >> t & 1 and not x >> t & 1: apply(x, t)
    assert g == list(range(len(g)))
    gates.reverse()
    for x in range(len(f)):                # uji seluruh masukan basis
        y = x
        for ctrl, t in gates:
            if y & ctrl == ctrl: y ^= 1 << t
        assert y == f[x]
    return gates

def controlled_add(qc, control, target, S):
    """Terapkan +S pada register titik jika qubit kontrol bernilai 1."""
    for ctrl, t in synthesize(permutation(S)):
        cs = [control] + [target[i] for i in range(T) if ctrl >> i & 1]
        qc.append(MCXGate(len(cs)), cs + [target[t]])

def build_circuit(Q):
    """Sirkuit Shor-ECDLP. Masukan hanya titik publik P dan Q."""
    k, l, R = QuantumRegister(n, "k"), QuantumRegister(n, "l"), QuantumRegister(T, "R")
    ck, cl = ClassicalRegister(n, "ck"), ClassicalRegister(n, "cl")
    qc = QuantumCircuit(k, l, R, ck, cl)
    qc.h(k); qc.h(l)
    S = P
    for i in range(n):
        controlled_add(qc, k[i], R, S); S = add(S, S)
    S = Q
    for i in range(n):
        controlled_add(qc, l[i], R, S); S = add(S, S)
    qc.compose(qft(n), k, inplace=True)
    qc.compose(qft(n), l, inplace=True)
    return qc

# --------------------------------------------------- distribusi dan pascaproses
def exact_distribution(m, M):
    """P[y_k, y_l] eksak untuk ukuran register M (dipakai sebagai pembanding)."""
    K, L = np.meshgrid(np.arange(M), np.arange(M), indexing="ij")
    S = (K + m * L) % r
    prob = np.zeros((M, M))
    for c in range(r):
        prob += np.abs(np.fft.ifft2((S == c).astype(float))) ** 2
    return prob / prob.sum()

def candidate_qubit(yk, yl):
    ak = round(yk * r / N) % r
    bl = round(yl * r / N) % r
    if math.gcd(ak, r) != 1: return None
    return bl * pow(ak, -1, r) % r

def candidate_ideal(yk, yl):
    if math.gcd(yk, r) != 1: return None
    return yl * pow(yk, -1, r) % r

def tally(samples, m, rule):
    hit = miss = fail = 0
    cands = {}
    for (yk, yl), c in samples:
        mc = rule(yk, yl)
        if mc is None: fail += c; continue
        cands[mc] = cands.get(mc, 0) + c
        if mc == m: hit += c
        else: miss += c
    # kandidat diuji dari yang paling sering sampai [m']P = Q
    Q = mul(m, P)
    found = next((c for c in sorted(cands, key=cands.get, reverse=True)
                  if mul(c, P) == Q), None)
    return dict(hit=hit, miss=miss, fail=fail, found=found)

def theory(prob, m, rule):
    valid = hit = 0.0
    for yk in range(prob.shape[0]):
        for yl in np.nonzero(prob[yk] > 1e-15)[0]:
            mc = rule(yk, int(yl))
            if mc is not None:
                valid += prob[yk, yl]
                if mc == m: hit += prob[yk, yl]
    return float(valid), float(hit)

# ------------------------------------------------------------------- eksperimen
def ideal_reference():
    rng = np.random.default_rng(54321)
    M, rows = 42, []
    for m in range(1, 21):
        prob = exact_distribution(m, M)
        flat = prob.ravel().copy()
        flat[flat < 1e-12] = 0; flat /= flat.sum()
        idx = rng.choice(M * M, size=SHOTS, p=flat)
        res = tally([(divmod(int(i), M), 1) for i in idx], m, candidate_ideal)
        v, h = theory(prob, m, candidate_ideal)
        rows.append(dict(m=m, Q=mul(m, P), Pvalid=v, Phit=h, **res))
    return rows

def circuit_experiment():
    sim = AerSimulator(method="statevector", seed_simulator=12345)
    # hasil tiap kunci disimpan agar run yang terputus bisa dilanjutkan
    path = "circuit_rows.json"
    rows = json.load(open(path)) if os.path.exists(path) else []
    for m in range(len(rows) + 1, 21):
        t0 = time.time()
        qc = build_circuit(mul(m, P))
        ctrl = list(range(2 * n))
        qc.save_probabilities(ctrl)
        qc.measure(ctrl, ctrl)
        result = sim.run(transpile(qc, sim, optimization_level=0), shots=SHOTS).result()
        assert result.success
        probs = np.asarray(result.data()["probabilities"])     # indeks = yk + N*yl
        counts = result.get_counts()                           # kunci = "cl ck"
        samples = [((int(s.split()[1], 2), int(s.split()[0], 2)), c)
                   for s, c in counts.items()]
        exact = exact_distribution(m, N)
        err = float(np.max(np.abs(probs - exact.T.ravel())))
        assert err < 1e-9
        v, h = theory(exact, m, candidate_qubit)
        res = tally(samples, m, candidate_qubit)

        full = build_circuit(mul(m, P))
        full.measure(ctrl, ctrl)
        low = transpile(full, basis_gates=["rz", "sx", "x", "cx"],
                        optimization_level=1, seed_transpiler=1)
        ops = low.count_ops()
        mcx = sum(1 for i in full.data
                  if i.operation.num_qubits >= 2 and i.operation.name not in
                  ("h", "cp", "swap", "barrier", "measure"))
        rows.append(dict(m=m, Q=mul(m, P), Pvalid=v, Phit=h, err=err, mcx=mcx,
                         qubits=low.num_qubits, cx=int(ops.get("cx", 0)),
                         G=int(sum(c for g, c in ops.items() if g != "measure")),
                         FD=low.depth(), **res))
        if m == 5:
            np.save("probs_m5.npy", probs.reshape(N, N).T)
        json.dump(rows, open(path, "w"))
        print(rows[-1], f"{time.time() - t0:.0f}s", flush=True)
    return rows

if __name__ == "__main__":
    qft_err = test_qft()
    print("Uji QFT (galat maks):", qft_err)
    ideal = ideal_reference()
    print("Referensi ideal N=42 selesai:", [(x["m"], x["hit"]) for x in ideal])
    circ = circuit_experiment()
    json.dump(dict(qft_err=qft_err, ideal=ideal, circuit=circ),
              open("results.json", "w"))
