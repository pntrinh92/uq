"""Numerical checks T10-T11 for THEORY.md (Theorems 6-7). CPU only.
T10  Blackwell optimality of the isotropic thermostat among law-preserving Gaussian kernels with the same guaranteed
     forgetting factor rho = ||A||^2 (whitened coordinates).
T11  Optimal depth schedule of the thermostat under constant injection: closed form vs direct numerical optimisation;
     costs of the uniform schedule and of impulsive (discrete) resets."""
import numpy as np
from scipy.optimize import minimize

rng = np.random.default_rng(0)


def gkl(m1, S1, m0, S0):
    d = len(m0); S0i = np.linalg.inv(S0); dm = m1 - m0
    return 0.5 * (np.trace(S0i @ S1) + dm @ S0i @ dm - d + np.log(np.linalg.det(S0) / np.linalg.det(S1)))


def rand_A(d, rho):
    A = rng.standard_normal((d, d)); return A * np.sqrt(rho) / np.linalg.norm(A, 2)


# ---------------------------------------------------------------- T10
print("T10a  K_A = G o K_iso with G law-preserving (d = 6)")
d = 6
for rho in (0.81, 0.49, 0.25):
    worst_eig, worst_cov = np.inf, 0.0
    for _ in range(500):
        A = rand_A(d, rho); B = A / np.sqrt(rho); QG = np.eye(d) - B @ B.T
        worst_eig = min(worst_eig, np.linalg.eigvalsh(QG).min())
        comp = (1 - rho) * B @ B.T + QG                    # noise of K_iso pushed through G, plus G's own noise
        worst_cov = max(worst_cov, np.abs(comp - (np.eye(d) - A @ A.T)).max())
    print(f"  rho {rho:.2f}: min eigenvalue of G's noise covariance {worst_eig:+.2e} (>= 0), max |cov(G o K_iso) - cov(K_A)| {worst_cov:.1e}")

print("T10b  worst-case KL contraction over random Gaussian laws nu: KL(nu K_A || pi) / KL(nu || pi) <= rho; iso attains rho on mean shifts")
for rho in (0.81, 0.49, 0.25):
    worst_A = worst_iso = 0.0
    for _ in range(2000):
        m = rng.standard_normal(d) * rng.uniform(0.1, 3); L = rng.standard_normal((d, d)) * rng.uniform(0.1, 1.5); V = L @ L.T + 0.05 * np.eye(d)
        k0 = gkl(m, V, np.zeros(d), np.eye(d)); A = rand_A(d, rho); a = np.sqrt(rho)
        worst_A = max(worst_A, gkl(A @ m, A @ V @ A.T + np.eye(d) - A @ A.T, np.zeros(d), np.eye(d)) / k0)
        worst_iso = max(worst_iso, gkl(a * m, rho * V + (1 - rho) * np.eye(d), np.zeros(d), np.eye(d)) / k0)
    e = np.eye(d)[0] * 2.0
    print(f"  rho {rho:.2f}: worst ratio, random FDT kernels {worst_A:.3f}; isotropic {worst_iso:.3f}; isotropic on a pure mean shift "
          f"{gkl(np.sqrt(rho) * e, np.eye(d), np.zeros(d), np.eye(d)) / gkl(e, np.eye(d), np.zeros(d), np.eye(d)):.3f}")


def label_info(A, means, Wc, n=40000):
    """I(y; w+) and Bayes accuracy for y uniform over C classes, w | y ~ N(m_y, Wc), w+ = A w + (I - A A^T)^1/2 xi."""
    C, d = means.shape; Mp = means @ A.T; Sp = A @ Wc @ A.T + np.eye(d) - A @ A.T; Li = np.linalg.cholesky(Sp)
    y = rng.integers(0, C, n); w = Mp[y] + rng.standard_normal((n, d)) @ Li.T
    P = np.linalg.inv(Sp); diff = w[:, None, :] - Mp[None]; ll = -0.5 * np.einsum("ncd,de,nce->nc", diff, P, diff)
    lp = ll - np.logaddexp.reduce(ll, axis=1, keepdims=True); return np.log(C) + lp[np.arange(n), y].mean(), (lp.argmax(1) == y).mean()


print("T10c  label information after the kernel (Gaussian class model, C = 8, d = 6, common random numbers)")
C = 8; means = rng.standard_normal((C, d)) * 0.6; means -= means.mean(0); SB = means.T @ means / C; Wc = np.eye(d) - SB
assert np.linalg.eigvalsh(Wc).min() > 0
rngA = np.random.default_rng(1)


def near_iso(d, rho, lo):
    """sqrt(rho) U diag(sv) V^T, top singular value 1, the others uniform in [lo, 1]: near-isotropic, rotated, ||A||^2 = rho"""
    U, _ = np.linalg.qr(rngA.standard_normal((d, d))); V, _ = np.linalg.qr(rngA.standard_normal((d, d))); sv = np.r_[1.0, rngA.uniform(lo, 1, d - 1)]
    return np.sqrt(rho) * U @ np.diag(sv) @ V.T


for rho in (0.81, 0.49, 0.25):
    st = rng.bit_generator.state; Ii, ai = label_info(np.sqrt(rho) * np.eye(d), means, Wc); out = []
    for lo in (0.0, 0.8, 0.95, 1.0):
        gaps = []
        for t in range(40):
            rng.bit_generator.state = st; IA, aA = label_info(near_iso(d, rho, lo), means, Wc); gaps.append(Ii - IA)
        out.append(f"sv in [{lo:.2f},1]: min gap {min(gaps):+.4f} mean {np.mean(gaps):+.4f}")
    print(f"  rho {rho:.2f}: isotropic I(y;w+) {Ii:.4f} nats, acc {100*ai:.1f}% | " + "; ".join(out))


# ---------------------------------------------------------------- T11
def cost(gam, T=12.0, delta=1.0, f=lambda d: d):
    """integrated running cost of the atypicality d' = delta - gamma d, d(0) = 0, piecewise-constant gamma, fine grid"""
    N = len(gam); h = T / N; d = 0.0; J = 0.0
    for g in gam:
        sub = 20; hh = h / sub; e = np.exp(-g * hh)
        for _ in range(sub):
            d1 = e * d + (delta * hh if g < 1e-12 else delta * (1 - e) / g); J += 0.5 * (f(d) + f(d1)) * hh; d = d1
    return J


def impulses(depths, Gam, T=12.0, delta=1.0):
    """resets d -> d exp(-Gam / n) at the given depths, free growth between"""
    t, d, J = 0.0, 0.0, 0.0
    for tj in sorted(depths) + [T]:
        J += d * (tj - t) + 0.5 * delta * (tj - t) ** 2; d += delta * (tj - t); t = tj
        if tj < T: d *= np.exp(-Gam / len(depths))
    return J


print("T11  optimal schedule, T = 12 blocks, constant injection: closed form vs numerical optimum (cost / (delta T^2))")
T = 12.0; N = 60
for Gam in (1.5, 2.5, 3.7, 5.0):
    t1 = T / (Gam + 2); cf = 1 / (Gam + 2); unif = (1 / Gam) * (1 - (1 - np.exp(-Gam)) / Gam); single = 0.25 + 0.25 * np.exp(-Gam)
    grid = (np.arange(N) + 0.5) * T / N; g_cf = np.where((grid > t1) & (grid < T - t1), (Gam + 2) / T, 0.0); g_cf *= Gam / (g_cf.sum() * T / N)
    cons = {"type": "eq", "fun": lambda g: g.sum() * T / N - Gam}
    r = minimize(lambda g: cost(g, T), np.full(N, Gam / T), method="SLSQP", bounds=[(0, None)] * N, constraints=[cons], options=dict(maxiter=400, ftol=1e-10))
    g = r.x; on = g > 0.05 * g.max(); mid = g[on]
    print(f"  Gamma {Gam:.1f}: closed form {cf:.4f} (grid {cost(g_cf, T)/T**2:.4f}) | numerical optimum {r.fun/T**2:.4f}; uniform {unif:.4f}; "
          f"one reset {single:.4f} (impulse sim {impulses([T/2], Gam)/T**2:.4f}); 3 resets {impulses([3, 6, 9], Gam)/T**2:.4f}; 11 resets {impulses(list(range(1, 12)), Gam)/T**2:.4f}")
    print(f"           numerical optimum: friction on t in [{grid[on].min():.2f}, {grid[on].max():.2f}] (theory [{t1:.2f}, {T-t1:.2f}]), "
          f"rate there {mid.mean():.3f} +- {mid.std():.3f} (theory {(Gam+2)/T:.3f})")

print("T11b  convex running cost f(d) = d^2: the optimum is still a constant-rate thermostat between two free layers")
for Gam in (2.5, 3.7):
    cons = {"type": "eq", "fun": lambda g: g.sum() * T / N - Gam}
    r = minimize(lambda g: cost(g, T, f=lambda d: d * d), np.full(N, Gam / T), method="SLSQP", bounds=[(0, None)] * N, constraints=[cons], options=dict(maxiter=400, ftol=1e-12))
    g = r.x; grid = (np.arange(N) + 0.5) * T / N; on = g > 0.05 * g.max(); core = g[on][2:-2]
    print(f"  Gamma {Gam:.1f}: friction on [{grid[on].min():.2f}, {grid[on].max():.2f}], rate in the interior {core.mean():.3f} +- {core.std():.3f}; "
          f"cost optimum {r.fun:.2f}, uniform {cost(np.full(N, Gam / T), T, f=lambda d: d*d):.2f}, one reset {cost(np.where(np.abs(grid - T/2) < T/(2*N), Gam*N/T, 0), T, f=lambda d: d*d):.2f}")
