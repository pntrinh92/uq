"""Numerical checks of the theorems behind the thermalized readout (2026-12-15). numpy only, exact references.

T1  fluctuation-dissipation: N(mu, S) is invariant under c' = mu + A(c - mu) + Q^1/2 xi  iff  Q = S - A S A^T.
    Checked: OU (A = aI, Q = (1-a^2) S) exact; noise only (A = I) and friction only (Q = 0) are not, with the exact KL
    they cause; a deterministic invariant map must be a Mahalanobis isometry and leaves KL(nu || pi) unchanged.
T1b the Gibbs kernel (z ~ p(z|c), OU step of component z) leaves a Gaussian mixture invariant (Monte Carlo, many dims).
T2  forgetting: for any Gaussian nu, KL(nu K || pi) <= a^2 KL(nu || pi) for the OU kernel (exact Gaussian KL),
    so after kernels a_1..a_n the shift is multiplied by prod a_k^2; a deterministic isometry keeps it.
T3  heat: E[U(c-) - U(c+) | c-] = s^2 (M(c-) - d) / 2 (M = squared Mahalanobis); zero mean under pi.
T4  continuum limit: K blocks of a linear readout flow dc = (B c + b_t) dt, each followed by an OU kernel of rate g/K,
    converge to the SDE dc = [B c + b_t - g (c - mu_t)] dt + sqrt(2 g) S_t^1/2 dW as K grows (weak error ~ 1/K), with
    S_t, mu_t the law of the plain flow; the plain flow's law is kept at every K only to first order (checked).
"""
import numpy as np
rng = np.random.default_rng(0)


def kl_gauss(m0, S0, m1, S1):
    d = len(m0); S1i = np.linalg.inv(S1); dm = m1 - m0
    return 0.5 * (np.trace(S1i @ S0) + dm @ S1i @ dm - d + np.linalg.slogdet(S1)[1] - np.linalg.slogdet(S0)[1])


def rand_spd(d, cond=100.0):
    Q, _ = np.linalg.qr(rng.normal(size=(d, d))); l = np.exp(rng.uniform(0, np.log(cond), d)); return (Q * l) @ Q.T


def sqrtm(S): l, V = np.linalg.eigh(S); return (V * np.sqrt(l)) @ V.T


d = 8; mu = rng.normal(size=d); S = rand_spd(d); L = sqrtm(S); print("T1  invariance of N(mu, S), d = 8: KL(law after one step || pi)  [exact]")
for name, A, Q in [("OU a=0.8", 0.8 * np.eye(d), (1 - 0.64) * S), ("noise only s=0.6", np.eye(d), 0.36 * S), ("friction only a=0.8", 0.8 * np.eye(d), 0 * S),
                   ("anisotropic FDT", None, None)]:
    if A is None: Ah = np.diag(rng.uniform(0.3, 0.95, d)); A = L @ Ah @ np.linalg.inv(L); Q = S - A @ S @ A.T
    m1 = mu; S1 = A @ S @ A.T + Q; print(f"    {name:22s} KL = {kl_gauss(m1, S1, mu, S):.2e}   min eig(Q) = {np.linalg.eigvalsh((Q + Q.T) / 2).min():+.2e}")
O, _ = np.linalg.qr(rng.normal(size=(d, d))); Aiso = L @ O @ np.linalg.inv(L); mn, Sn = mu + rng.normal(size=d), rand_spd(d, 10)
print(f"    deterministic isometry A = S^1/2 O S^-1/2: invariant KL = {kl_gauss(mu, Aiso @ S @ Aiso.T, mu, S):.2e};  "
      f"KL(nu||pi) = {kl_gauss(mn, Sn, mu, S):.4f} -> {kl_gauss(mu + Aiso @ (mn - mu), Aiso @ Sn @ Aiso.T, mu, S):.4f} (unchanged)")

print("T1b Gibbs kernel on a 10-component mixture, d = 16, 400k samples: moments before / after 5 steps")
C, d2 = 10, 16; M = rng.normal(size=(C, d2)) * 3; W = rand_spd(d2, 20); Lw = np.linalg.cholesky(W); Wi = np.linalg.inv(W); n = 400_000
z0 = rng.integers(0, C, n); x = M[z0] + rng.normal(size=(n, d2)) @ Lw.T; m_ref, S_ref = x.mean(0), np.cov(x.T); a = 0.6
y = x.copy()
for _ in range(5):
    lg = -0.5 * np.einsum("nd,de,ne->n", y[:, None] - M[None], Wi, y[:, None] - M[None]) if False else -0.5 * (((y[:, None, :] - M[None]) @ Wi) * (y[:, None, :] - M[None])).sum(-1)
    pz = np.exp(lg - lg.max(1, keepdims=True)); pz /= pz.sum(1, keepdims=True); z = (pz.cumsum(1) > rng.uniform(size=(n, 1))).argmax(1)
    y = M[z] + a * (y - M[z]) + np.sqrt(1 - a * a) * rng.normal(size=(n, d2)) @ Lw.T
y_ou = x.copy()
for _ in range(5): y_ou = m_ref + a * (y_ou - m_ref) + np.sqrt(1 - a * a) * rng.normal(size=(n, d2)) @ np.linalg.cholesky(S_ref).T
ex = lambda v: np.abs(v).max()
q4 = lambda v: (((v - m_ref) @ np.linalg.inv(S_ref)) * (v - m_ref)).sum(1)
print(f"    Gibbs: |mean diff| {ex(y.mean(0) - m_ref):.3f}  |cov diff| {ex(np.cov(y.T) - S_ref):.3f} (cov scale {ex(S_ref):.1f})  "
      f"E[M^2] {np.mean(q4(x)**2):.1f} -> {np.mean(q4(y)**2):.1f};  global OU: E[M^2] -> {np.mean(q4(y_ou)**2):.1f} (Gaussian value {d2*(d2+2)})")
lab = lambda v: (-0.5 * (((v[:, None, :] - M[None]) @ Wi) * (v[:, None, :] - M[None])).sum(-1)).argmax(1)
print(f"    component kept (MAP of start = MAP after 5 steps): Gibbs {np.mean(lab(x) == lab(y)):.3f}  global OU {np.mean(lab(x) == lab(y_ou)):.3f}"
      f"  (fresh pairs {np.mean(lab(x) == lab(x[rng.permutation(n)])):.3f})")

print("T2  forgetting: KL(nu K || pi) / KL(nu || pi) <= a^2 for random Gaussian nu, d = 8 (exact)")
worst = {}
for a in (0.95, 0.8, 0.6, 0.3):
    r = []
    for _ in range(2000):
        m0 = mu + rng.normal(size=d) * rng.uniform(0, 3); S0 = rand_spd(d, 50) * rng.uniform(0.1, 3)
        k0 = kl_gauss(m0, S0, mu, S); k1 = kl_gauss(mu + a * (m0 - mu), a * a * S0 + (1 - a * a) * S, mu, S); r.append(k1 / k0)
    worst[a] = max(r); print(f"    a = {a}: max ratio {max(r):.4f}  vs a^2 = {a*a:.4f}  {'OK' if max(r) <= a * a + 1e-12 else 'VIOLATED'}")

print("T3  expected heat given c-: Monte Carlo vs s^2 (M - d)/2, d = 8, 1e6 draws per point")
Si = np.linalg.inv(S); U = lambda v: 0.5 * (((v - mu) @ Si) * (v - mu)).sum(-1)
for s in (0.3, 0.6):
    for scale in (0.5, 1.0, 3.0):
        c = mu + scale * L @ rng.normal(size=d); a = np.sqrt(1 - s * s); cp = mu + a * (c - mu) + s * rng.normal(size=(1_000_000, d)) @ L.T
        Mc = 2 * U(c[None])[0]; print(f"    s {s} |dev| x{scale}: MC {np.mean(U(c[None])[0] - U(cp)):+.4f}  formula {0.5*s*s*(Mc-d):+.4f}")
x = mu + rng.normal(size=(1_000_000, d)) @ L.T; s = 0.6; xp = mu + np.sqrt(1 - s * s) * (x - mu) + s * rng.normal(size=x.shape) @ L.T
print(f"    under pi: mean heat {np.mean(U(x) - U(xp)):+.5f} (sd of mean {np.std(U(x) - U(xp))/1e3:.5f})")

print("T4  continuum limit of the thermalized readout (linear flow, d = 4, g = 2): sup_t |moments(K) - SDE| ")
d4 = 4; B = rng.normal(size=(d4, d4)) * 0.5 - np.eye(d4) * 0.3; m0 = rng.normal(size=d4); S0 = rand_spd(d4, 5) * 0.5; bt = lambda t: np.array([np.sin(3 * t), np.cos(2 * t), t, 1 - t]); g = 2.0


def flow_law(nsteps):   # plain readout flow, very fine Euler on mean / covariance (reference law p_t)
    m, Sx, out, h = m0.copy(), S0.copy(), [], 1 / nsteps
    for i in range(nsteps): t = i * h; out.append((m.copy(), Sx.copy())); m = m + h * (B @ m + bt(t)); Sx = Sx + h * (B @ Sx + Sx @ B.T)
    out.append((m, Sx)); return out


ref = flow_law(20000)
pt = lambda t: ref[min(int(round(t * 20000)), 20000)]


def sde_law(nsteps):    # SDE dc = [B c + b - g (c - mu_t)] dt + sqrt(2 g) S_t^1/2 dW, fine Euler on moments
    m, Sx, h = m0.copy(), S0.copy(), 1 / nsteps
    for i in range(nsteps):
        t = i * h; mt, St = pt(t); m = m + h * (B @ m + bt(t) - g * (m - mt)); Sx = Sx + h * ((B - g * np.eye(d4)) @ Sx + Sx @ (B - g * np.eye(d4)).T + 2 * g * St)
    return m, Sx


def split_law(K, sub=200):  # K blocks of the exact flow (fine Euler inside), each followed by the exact OU kernel of p_t
    m, Sx, h = m0.copy(), S0.copy(), 1 / (K * sub); a = np.exp(-g / K)
    for k in range(K):
        for j in range(sub): t = (k * sub + j) * h; m = m + h * (B @ m + bt(t)); Sx = Sx + h * (B @ Sx + Sx @ B.T)
        mt, St = pt((k + 1) / K); m = mt + a * (m - mt); Sx = a * a * Sx + (1 - a * a) * St
    return m, Sx


mS, SS = sde_law(20000); mp, Sp = pt(1.0)
print(f"    plain flow vs SDE at t = 1: |mean| {np.abs(mS - mp).max():.2e}  |cov| {np.abs(SS - Sp).max():.2e}  (marginal preservation in the limit)")
for K in (3, 6, 12, 24, 48, 96):
    mK, SK = split_law(K); print(f"    K = {K:3d}: |mean - SDE| {np.abs(mK - mS).max():.2e}  |cov - SDE| {np.abs(SK - SS).max():.2e}")
