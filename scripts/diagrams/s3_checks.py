# FIMLoc — Forensic-Integrity-Aware Multimodal Learning Framework for Robust Detection and Evidence
# Localization of Obfuscated and Polymorphic Malware (International Journal of Machine Learning and Cybernetics)
# Author: Rijvan Beg, Department of Computer Science and Engineering, SRM University-AP, Amaravati-522240,
# Andhra Pradesh, India (rijvan.beg@gmail.com) · Licence: MIT · https://github.com/rijvan123/fimloc
"""S3: symbolic (SymPy) and numerical checks of Eqs. (1)-(20) of the FIMLoc model.
Every check prints PASS/FAIL; the log is written to logs/s3_checks.log. Synthetic values only."""
import hashlib, json, math, sys
import numpy as np, sympy as sp
log = []
def check(name, ok, detail=""):
    log.append(f"{'PASS' if ok else 'FAIL'}  {name}" + (f"  [{detail}]" if detail else "")); print(log[-1])

# ---- Eq. (3): integrity score g = a * sigma(w.iota + b)
t = sp.symbols('t', real=True)
sig = 1 / (1 + sp.exp(-t))
check("Eq3 sigma' = sigma(1-sigma) > 0 (monotone in each indicator weight direction)",
      sp.simplify(sp.diff(sig, t) - sig * (1 - sig)) == 0)
check("Eq3 a_m = 0 gives g_m = 0", (0 * sig).simplify() == 0)

# ---- Eq. (4): logistic calibration loss; gradient wrt b equals (g - r)
r, b, u = sp.symbols('r b u', real=True)
g = 1 / (1 + sp.exp(-(u + b)))
Lint = -(r * sp.log(g) + (1 - r) * sp.log(1 - g))
check("Eq4 dL_int/db = g - r", sp.simplify(sp.diff(Lint, b) - (g - r)) == 0)
check("Eq4 L_int convex in b (second derivative = g(1-g) >= 0)", sp.simplify(sp.diff(Lint, b, 2) - g * (1 - g)) == 0)

# ---- Eq. (5): integrity-gated attention
s1, s2, s3, beta = sp.symbols('s1 s2 s3 beta', real=True)
g1, g2, g3 = sp.symbols('g1 g2 g3', positive=True)
S_ = [s1, s2, s3]; G = [g1, g2, g3]
den = sum(sp.exp(si + beta * sp.log(gi)) for si, gi in zip(S_, G))
alpha = [sp.exp(si + beta * sp.log(gi)) / den for si, gi in zip(S_, G)]
den2 = sum(gi**beta * sp.exp(si) for si, gi in zip(S_, G))
check("Eq5 softmax(s + beta log g) == g^beta e^s / sum (product form)",
      all(sp.simplify(alpha[i] - G[i]**beta * sp.exp(S_[i]) / den2) == 0 for i in range(3)))
check("Eq5 weights sum to 1", sp.simplify(sum(alpha) - 1) == 0)
check("Eq5 beta = 0 reduces to ungated attention",
      all(sp.simplify(alpha[i].subs(beta, 0) - sp.exp(S_[i]) / sum(sp.exp(x) for x in S_)) == 0 for i in range(3)))
check("Eq5 equal integrity scores leave attention unchanged",
      all(sp.simplify(alpha[i].subs({g2: g1, g3: g1}) - sp.exp(S_[i]) / sum(sp.exp(x) for x in S_)) == 0 for i in range(3)))
d = sp.diff(alpha[0], g1) * g1  # d alpha_1 / d log g1
check("Eq5 d alpha_m / d log g_m = beta alpha_m (1 - alpha_m)", sp.simplify(d - beta * alpha[0] * (1 - alpha[0])) == 0)
lim = sp.limit((g1**beta * sp.exp(s1) / (g1**beta * sp.exp(s1) + g2**beta * sp.exp(s2))).subs(beta, 1), g1, 0)
check("Eq5 g_m -> 0 drives alpha_m -> 0 (missing or untrusted modality excluded)", lim == 0)

# ---- Eq. (6): convex combination
h = np.random.default_rng(0).standard_normal((3, 4)); a = np.array([.2, .5, .3])
z = (a[:, None] * h).sum(0)
check("Eq6 z lies in the convex hull of h_m (coordinate bounds)", np.all(z <= h.max(0) + 1e-12) and np.all(z >= h.min(0) - 1e-12))

# ---- Eq. (8): integrity-weighted InfoNCE
def infonce(U, V, w, tau=0.1):
    Sm = U @ V.T / tau; Sm = Sm - Sm.max(1, keepdims=True)
    lp = Sm - np.log(np.exp(Sm).sum(1, keepdims=True))
    return -(w * np.diag(lp)).sum() / w.sum()
rng = np.random.default_rng(1); U = rng.standard_normal((8, 5)); V = U + 0.1 * rng.standard_normal((8, 5))
U /= np.linalg.norm(U, axis=1, keepdims=True); V /= np.linalg.norm(V, axis=1, keepdims=True)
w1 = np.ones(8)
Sm = U @ V.T / 0.1
std = -np.mean(np.diag(Sm) - np.log(np.exp(Sm).sum(1)))
check("Eq8 unit weights reduce to standard InfoNCE", abs(infonce(U, V, w1) - std) < 1e-9)
check("Eq8 loss >= 0", infonce(U, V, rng.uniform(0.1, 1, 8)) >= 0)
w0 = w1.copy(); w0[0] = 0
Sm0 = U @ V.T / 0.1; lp0 = Sm0 - np.log(np.exp(Sm0).sum(1, keepdims=True))
check("Eq8 a pair with zero integrity weight adds no anchor term (it stays a negative for the others)",
      abs(infonce(U, V, w0) - (-np.diag(lp0)[1:].mean())) < 1e-9)

# ---- Eq. (9): supervised contrastive over variant clusters; positives exclude own cluster
fam = np.array([0, 0, 0, 1, 1, 1]); clu = np.array([0, 0, 1, 2, 3, 3])
P = [[j for j in range(6) if j != i and fam[j] == fam[i] and clu[j] != clu[i]] for i in range(6)]
check("Eq9 positives are same family, different variant cluster", P[0] == [2] and P[2] == [0, 1] and P[4] == [3])

# ---- Eq. (10)-(11): gradient reversal equals minimax sign
th, ph, lam = sp.symbols('theta phi lambda3', real=True)
Lobf = (ph * th - 1)**2   # toy adversary loss
Ltot_enc = -lam * Lobf    # encoder sees -lambda3 L_obf
grl_grad = -lam * sp.diff(Lobf, th)
check("Eq10-11 GRL gradient on encoder equals d(-lambda3 L_obf)/d theta", sp.simplify(sp.diff(Ltot_enc, th) - grl_grad) == 0)

# ---- Eq. (12): integrated gradients completeness and region aggregation
w = np.array([0.7, -1.2, 0.4, 2.0]); x = np.array([1.0, 0.5, -0.3, 0.8]); x0 = np.zeros(4)
F = lambda v: 1 / (1 + np.exp(-(v @ w)))
dF = lambda v: F(v) * (1 - F(v)) * w
steps = 2000; ts = (np.arange(steps) + 0.5) / steps
ig = (x - x0) * np.mean([dF(x0 + t_ * (x - x0)) for t_ in ts], axis=0)
check("Eq12 IG completeness: sum attributions = F(x) - F(x')", abs(ig.sum() - (F(x) - F(x0))) < 1e-6,
      f"diff {abs(ig.sum() - (F(x) - F(x0))):.2e}")
reg = {"r1": [0, 1], "r2": [2, 3]}
e = {k: np.abs(ig[v]).sum() for k, v in reg.items()}
check("Eq12 region relevance = sum of absolute attributions in the region", abs(sum(e.values()) - np.abs(ig).sum()) < 1e-12)

# ---- Eq. (13)-(14): split-conformal evidence set coverage (simulation, exchangeable data)
def simulate(n=500, alpha=0.1, reps=20000, R=40, kgt=3, drift=0.0, seed=0):
    rng = np.random.default_rng(seed); cov = []
    def draw(shift):
        rel = rng.uniform(size=R)                          # relevance (rank-normalised)
        gt = rng.choice(R, kgt, replace=False)
        rel[gt] = np.clip(rel[gt] + rng.normal(0.3 - shift, 0.2, kgt), 0, 1)  # informative map
        return rel, gt
    for _ in range(reps // 20):
        cal = [draw(0.0) for _ in range(n)]
        s = np.sort([rel[gt].min() for rel, gt in cal])
        k = math.floor((n + 1) * alpha)
        qhat = -np.inf if k == 0 else s[k - 1]
        cov.append(np.mean([np.all(r_[g_] >= qhat) for r_, g_ in (draw(drift) for _ in range(20))]))
    cov = np.array(cov)
    return cov.mean(), cov.std(ddof=1) / math.sqrt(len(cov))  # s.e. over calibration sets
for n, al in [(100, 0.1), (500, 0.1), (500, 0.05), (1000, 0.2)]:
    c, se = simulate(n, al, seed=n)
    exact = 1 - math.floor((n + 1) * al) / (n + 1)
    check(f"Eq14 empirical coverage >= 1-alpha within Monte Carlo error (n={n}, alpha={al}); ties make it conservative",
          c >= 1 - al - 3 * se,
          f"empirical {c:.4f} (MC s.e. {se:.4f}); exact {exact:.4f}; nominal {1-al:.2f}; upper bound {1-al+1/(n+1):.4f}")
c, _ = simulate(500, 0.1, drift=0.25, seed=7)
check("Eq14 under simulated drift coverage is not guaranteed (expected to fall below 1-alpha)", c < 0.9,
      f"empirical {c:.4f} with shifted test distribution")
# exact finite-sample bound: 1 - floor((n+1)alpha)/(n+1) >= 1 - alpha for all n, alpha grid
ok = all(1 - math.floor((n + 1) * al) / (n + 1) >= 1 - al - 1e-12 for n in range(1, 2001) for al in np.linspace(0.01, 0.5, 50))
check("Eq14 1 - floor((n+1)alpha)/(n+1) >= 1 - alpha on grid n<=2000", ok)
# equivalence: R* subset Gamma  <=>  min e(R*) >= qhat
rngq = np.random.default_rng(3); ok = True
for _ in range(2000):
    rel = rngq.uniform(size=10); gt = rngq.choice(10, 3, replace=False); q = rngq.uniform()
    ok &= (set(gt) <= set(np.where(rel >= q)[0])) == (rel[gt].min() >= q)
check("Eq13 R* subset of Gamma(x) iff s(x) = min_{r in R*} e(r) >= qhat", bool(ok))

# ---- Eq. (15): hash chain detects tampering
def chain(entries, h0):
    hs = [h0]
    for e_ in entries:
        hs.append(hashlib.sha256((json.dumps(e_, sort_keys=True, separators=(",", ":")) + hs[-1]).encode()).hexdigest())
    return hs
E = [{"i": i, "verdict": i % 2, "g": [0.9, 0.2]} for i in range(50)]
h0 = hashlib.sha256(b"FIMLoc-genesis|model-hash").hexdigest()
H1 = chain(E, h0); E2 = [dict(x) for x in E]; E2[17]["verdict"] = 1 - E2[17]["verdict"]; H2 = chain(E2, h0)
first = next(i for i in range(len(H1)) if H1[i] != H2[i])
check("Eq15 editing entry 17 changes h_18 and every later head", first == 18 and all(H1[i] != H2[i] for i in range(18, 51)))
check("Eq15 untouched prefix replays identically", H1[:18] == H2[:18])

# ---- Eq. (17): precision/recall at k
top = [3, 7, 1, 9]; Rs = {1, 2, 3}
check("Eq17 P@4 = 2/4 and R@4 = 2/3", len(set(top) & Rs) / 4 == 0.5 and abs(len(set(top) & Rs) / len(Rs) - 2 / 3) < 1e-12)

# ---- Eq. (18): deletion/insertion AUC (trapezoid on fractions)
f = np.array([1.0, 0.6, 0.3, 0.1, 0.0]); tt = np.linspace(0, 1, 5)
check("Eq18 deletion AUC by trapezoid rule", abs(np.trapezoid(f, tt) - 0.375) < 1e-12)

# ---- Eq. (19): base-rate-adjusted precision from Bayes
TPR, FPR, pi = sp.symbols('TPR FPR pi', positive=True)
prec = TPR * pi / (TPR * pi + FPR * (1 - pi))
# from confusion counts with N samples
N = sp.symbols('N', positive=True)
TP = TPR * pi * N; FP = FPR * (1 - pi) * N
check("Eq19 precision = TP/(TP+FP) at base rate pi", sp.simplify(TP / (TP + FP) - prec) == 0)
vals = {TPR: sp.Rational(95, 100), FPR: sp.Rational(1, 100), pi: sp.Rational(1, 100)}
check("Eq19 example TPR .95, FPR .01, pi .01 gives precision ~ 0.49", abs(float(prec.subs(vals)) - 0.0095 / 0.0194) < 1e-12,
      f"{float(prec.subs(vals)):.4f}")

# ---- Eq. (20): ECE
def ece(conf, corr, edges):
    out = 0.0
    for lo_, hi_ in zip(edges[:-1], edges[1:]):
        m = (conf > lo_) & (conf <= hi_)
        if m.any(): out += m.mean() * abs(corr[m].mean() - conf[m].mean())
    return out
edges = np.linspace(0, 1, 11)
cal = (np.array([.75] * 4 + [.25] * 4), np.array([1, 1, 1, 0, 1, 0, 0, 0]))
over = (np.array([.95] * 4), np.array([1, 0, 1, 0]))
check("Eq20 ECE = 0 for a calibrated toy and 0.45 for an over-confident toy",
      abs(ece(*cal, edges)) < 1e-12 and abs(ece(*over, edges) - 0.45) < 1e-12)

n_fail = sum(l.startswith("FAIL") for l in log)
open(sys.argv[1], "w").write("\n".join(log) + f"\n\n{len(log)} checks, {n_fail} failed\n")
print(f"{len(log)} checks, {n_fail} failed")
