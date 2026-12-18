"""Numerical checks of the statements in theory.md on a small random residual network (CPU, float64).

1. Monte Carlo error of E p(y | noise) for S passes: independent Gaussian, independent masks, disjoint masks, +-W pairs.
   Prediction for small noise:  Var = v |grad|^2 (1 + (S-1) rho) / S,  rho = 0, 0, -p/(1-p), and 0 at order eps^2 for pairs.
2. Expected log-loss change of the noise average:  0 for a calibrated model, positive gain along over-confident directions.
3. Pair across two fields:  error = eps^2 / 4 |g_A - g_B|^2  against  eps^2 / 4 (|g_A|^2 + |g_B|^2) without coupling.
"""
import numpy as np
rng = np.random.default_rng(0); d, K, C, m = 24, 6, 5, 96
def net(seed, base=None, mix=0.0):
    g = np.random.default_rng(seed); P = [(g.normal(size=(m, d)) / d ** .5, g.normal(size=(d, m)) / m ** .5 * .6) for _ in range(K)]
    return P if base is None else [((1 - mix) * a + mix * b, (1 - mix) * c + mix * e) for (a, c), (b, e) in zip(base, P)]
H = rng.normal(size=(C, d)) * 0.35
def logits(P, x, xi):           # x (d,), xi (R, K, m): multiplicative noise on the hidden units of every block
    X = np.repeat(x[None], len(xi), 0)
    for k, (A, B) in enumerate(P): X = X + np.tanh(X @ A.T) * (1 + xi[:, k]) @ B.T
    return X @ H.T
sm = lambda z: np.exp(z - z.max(1, keepdims=True)) / np.exp(z - z.max(1, keepdims=True)).sum(1, keepdims=True)
A = net(1); xs = rng.normal(size=(20, d))
def grad(P, x, y, h=1e-4):      # d p_y / d xi at 0, central differences
    E = np.eye(K * m).reshape(-1, K, m) * h; return (sm(logits(P, x, E))[:, y] - sm(logits(P, x, -E))[:, y]) / (2 * h)
print("1) error variance of the S-pass average / (v |g|^2): measured, predicted"); R = 3000
for p in (0.005, 0.02, 0.1):
    v = p / (1 - p); G = [(grad(A, x, 0) ** 2).sum() for x in xs[:8]]
    def mc(kind, S):
        out = []
        for x, g2 in zip(xs[:8], G):
            U = rng.random((R, K, m)); P = []
            for j in range(S):
                if kind == "gauss": xi = rng.normal(size=U.shape) * v ** .5
                elif kind == "masks": xi = (rng.random(U.shape) >= p) / (1 - p) - 1
                elif kind == "disjoint": xi = (((U + j * p) % 1) >= p) / (1 - p) - 1
                else:
                    if j % 2 == 0: Z = rng.normal(size=U.shape) * v ** .5
                    xi = Z if j % 2 == 0 else -Z
                P.append(sm(logits(A, x, xi))[:, 0])
            out.append((np.mean(P, 0).var(), v * g2))
        return np.sum(out, 0)[0] / np.sum(out, 0)[1]
    for S in (1, 2, 4, 10):
        rho = -p / (1 - p); print(f"  p={p} S={S:2d}  gauss {mc('gauss', S):.3f} ({1/S:.3f})  masks {mc('masks', S):.3f} ({1/S:.3f})  disjoint {mc('disjoint', S):.3f} ({(1+(S-1)*rho)/S:.3f})" + (f"  pairs {mc('pairs', S):.4f} (0)" if S % 2 == 0 else ""))
print("2) expected gain in log-loss E_pi[log pbar_y - log p_y] against the second-order formula")
v = 0.01; Z = rng.normal(size=(200000 // 2, K, m)) * v ** .5; Z = np.concatenate([Z, -Z])
for T in (1.0, 1.6, 0.6):       # truth = the model's softmax at temperature T: T > 1 means the model is over-confident
    a = []
    for x in xs[:6]:
        L = logits(A, x, Z); z0 = logits(A, x, np.zeros((1, K, m)))[0]; p0 = sm(z0[None])[0]; pb = sm(L).mean(0); pi = sm(z0[None] / T)[0]; D = L - z0; Cz = D.T @ D / len(D); b = D.mean(0)
        S_ = lambda q: np.diag(q) - np.outer(q, q); e = pi - p0
        a.append((np.sum(pi * np.log(pb / p0)), b @ e + .5 * np.trace(Cz @ (S_(pi) - S_(p0))) + .5 * e @ Cz @ e))
    a = np.mean(a, 0); print(f"  truth temperature {T}: measured {a[0]:+.5f}  formula {a[1]:+.5f}")
print("3) two fields, one pass each: error variance / (v (|gA|^2+|gB|^2)/4), coupled +-W against independent"); v = 0.005
for mix in (0.0, 0.1, 0.3, 1.0):
    B = net(2, A, mix); r = []
    for x in xs[:8]:
        gA, gB = grad(A, x, 0), grad(B, x, 0); den = v * ((gA ** 2).sum() + (gB ** 2).sum()) / 4; Z = rng.normal(size=(R, K, m)) * v ** .5; Z2 = rng.normal(size=(R, K, m)) * v ** .5; fa = sm(logits(A, x, Z))[:, 0]
        r.append(den * np.array([((fa + sm(logits(B, x, -Z))[:, 0]) / 2).var() / den, v * ((gA - gB) ** 2).sum() / 4 / den, ((fa + sm(logits(B, x, Z2))[:, 0]) / 2).var() / den, 1.0]))
    r = np.sum(r, 0); r = r / r[3]; print(f"  distance between the fields {mix}: coupled {r[0]:.3f} (predicted {r[1]:.3f})  independent {r[2]:.3f} (1)")
