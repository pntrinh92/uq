"""More numerical checks (2026-12-15), numpy only.
T5  the OU kernel keeps the mean and covariance of ANY law with those moments (heavy-tailed, skewed, mixture), while
    noise-only / friction-only change them;
T6  KL contraction KL(nu K || pi) <= a^2 KL(nu || pi) for NON-Gaussian nu (1-D and 2-D quadrature on a grid);
T7  first law: W = sum_k [U_k(c_k-) - U_{k-1}(c_{k-1}+)] equals U_K(c_K) - U_0(c_0) + sum_k Q_k path by path;
T8  linear response: E[Q | c] = -(s^2/2) L U(c) + O(s^4) for a non-quadratic potential (Gaussian-mixture U), L the
    OU generator L f = tr(S grad^2 f) - (c - mu) . grad f;
T9  continuous time is needed for state-dependent noise: with rate D(w) = 1 + k softplus(|w|^2 - d), the discrete
    Gaussian kernel with frozen D moves N(0, I); the SDE with the Ito term grad D keeps it (error -> 0 with the step).
"""
import numpy as np
rng = np.random.default_rng(1)

print("T5  OU keeps mean / covariance of non-Gaussian laws (d = 6, 2e6 samples, a = 0.7)")
d, n, a = 6, 2_000_000, 0.7
for name, x in [("student-t(3)", rng.standard_t(3, size=(n, d)) @ rng.normal(size=(d, d))),
                ("skewed (exp)", rng.exponential(size=(n, d)) @ rng.normal(size=(d, d)) + 2),
                ("mixture", np.where(rng.uniform(size=(n, 1)) < 0.3, rng.normal(size=(n, d)) + 4, rng.normal(size=(n, d)) * 0.5))]:
    m, S = x.mean(0), np.cov(x.T); L = np.linalg.cholesky(S); xi = rng.normal(size=x.shape) @ L.T
    for kn, y in [("OU", m + a * (x - m) + np.sqrt(1 - a * a) * xi), ("noise only", x + np.sqrt(1 - a * a) * xi), ("friction only", m + a * (x - m))]:
        print(f"    {name:13s} {kn:13s} |mean change| {np.abs(y.mean(0) - m).max():.4f}   max |cov change| / max|cov| {np.abs(np.cov(y.T) - S).max() / np.abs(S).max():.4f}")

print("T6  KL(nu K || pi) / KL(nu || pi) for non-Gaussian nu (grid quadrature), bound a^2")
g = np.linspace(-12, 12, 2401); h = g[1] - g[0]; pi = np.exp(-g ** 2 / 2) / np.sqrt(2 * np.pi)
def kernel(a): return np.exp(-(g[None, :] - a * g[:, None]) ** 2 / (2 * (1 - a * a))) / np.sqrt(2 * np.pi * (1 - a * a))   # K[x, y]
kl = lambda p: np.sum(p * np.log(np.maximum(p, 1e-300) / pi)) * h
for a in (0.9, 0.7, 0.5):
    K = kernel(a); worst = 0
    for nu in [0.5 * np.exp(-(g - 3) ** 2 / 0.5) / np.sqrt(0.5 * np.pi) + 0.5 * np.exp(-(g + 1) ** 2 / 0.2) / np.sqrt(0.2 * np.pi),
               np.where(np.abs(g - 2) < 1, 0.5, 0), np.exp(-np.abs(g - 4)) / 2, np.exp(-(g - 6) ** 2 / 8) / np.sqrt(8 * np.pi)]:
        nu = nu / (nu.sum() * h); nuK = (nu[:, None] * K).sum(0) * h; worst = max(worst, kl(nuK) / kl(nu))
    print(f"    a = {a}: worst ratio {worst:.4f}  <= a^2 = {a*a:.4f}: {worst <= a * a + 1e-9}")

print("T7  first law path by path (random potentials, 1000 paths, 11 steps)")
dd = 5; Ks = 11; mus = rng.normal(size=(Ks + 1, dd)); Ss = [np.diag(rng.uniform(0.5, 2, dd)) for _ in range(Ks + 1)]
U = lambda k, c: 0.5 * (((c - mus[k]) @ np.linalg.inv(Ss[k])) * (c - mus[k])).sum(-1)
c = np.tile(rng.normal(size=dd), (1000, 1)); c0 = c.copy(); W = 0; Q = 0; Uprev = U(0, c)
for k in range(1, Ks + 1):
    cm = c + np.tanh(c @ rng.normal(size=(dd, dd))) + rng.normal(size=dd)          # a deterministic "block"
    W = W + U(k, cm) - Uprev
    if k < Ks: s = 0.6; cp = mus[k] + np.sqrt(1 - s * s) * (cm - mus[k]) + s * rng.normal(size=cm.shape) @ np.sqrt(Ss[k]); Q = Q + U(k, cm) - U(k, cp); c = cp; Uprev = U(k, cp)
    else: c = cm
print(f"    max |W - (U_K(c_K) - U_0(c_0) + Q)| over paths = {np.abs(W - (U(Ks, c) - U(0, c0) + Q)).max():.2e}")

print("T8  linear response of the heat for a mixture potential (d = 4): MC E[Q|c] vs -(s^2/2) L U(c)")
d4 = 4; M = rng.normal(size=(3, d4)) * 2; Wc = np.diag(rng.uniform(0.5, 1.5, d4)); Wi = np.linalg.inv(Wc)
X = (M[rng.integers(0, 3, 400000)] + rng.normal(size=(400000, d4)) @ np.sqrt(Wc)); mu4, S4 = X.mean(0), np.cov(X.T); L4 = np.linalg.cholesky(S4)
def Um(c):
    q = -0.5 * ((((c[..., None, :] - M) @ Wi) * (c[..., None, :] - M)).sum(-1)); mx = q.max(-1, keepdims=True); return -(mx[..., 0] + np.log(np.exp(q - mx).sum(-1)))
def LU(c, e=1e-3):
    gr = np.array([(Um(c + e * v) - Um(c - e * v)) / (2 * e) for v in np.eye(d4)])
    H = np.array([[(Um(c + e * u + e * v) - Um(c + e * u - e * v) - Um(c - e * u + e * v) + Um(c - e * u - e * v)) / (4 * e * e) for v in np.eye(d4)] for u in np.eye(d4)])
    return np.trace(S4 @ H) - (c - mu4) @ gr
for s in (0.1, 0.2, 0.4):
    for c in (mu4 + 0.5, M[0] + 1.5, mu4 + 4):
        cp = mu4 + np.sqrt(1 - s * s) * (c - mu4) + s * rng.normal(size=(2_000_000, d4)) @ L4.T
        print(f"    s {s}: MC {np.mean(Um(c) - Um(cp)):+.5f}   linear response {-0.5 * s * s * LU(c):+.5f}")

print("T9  state-dependent rate D(w) = 1 + 2 softplus((|w|^2 - d)/sqrt(2d)), d = 20, N(0, I), OU time 1, 4e5 samples")
d9, n9 = 20, 400_000; sp = lambda x: np.log1p(np.exp(-np.abs(x))) + np.maximum(x, 0); sg = lambda x: 1 / (1 + np.exp(-x))
def run(ito, steps):
    w = rng.normal(size=(n9, d9)); dt = 1.0 / steps
    for _ in range(steps):
        z = ((w * w).sum(1, keepdims=True) - d9) / np.sqrt(2 * d9); D = 1 + 2 * sp(z); gD = 2 * sg(z) * 2 * w / np.sqrt(2 * d9)
        e = np.exp(-D * dt); w = e * w + (gD * dt if ito else 0) + np.sqrt(1 - e * e) * rng.normal(size=w.shape)
    r2 = (w * w).sum(1); return r2.mean() - d9, r2.var() - 2 * d9
for steps in (1, 4, 16, 64):
    print(f"    steps {steps:3d}:  no Ito term  E|w|^2-d {run(False, steps)[0]:+.3f} Var-2d {run(False, steps)[1]:+.2f}   |  with Ito term  E|w|^2-d {run(True, steps)[0]:+.3f} Var-2d {run(True, steps)[1]:+.2f}")
