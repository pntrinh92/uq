# Antithetic depth noise on compiled networks (12 December 2026)

This folder holds the statements and proofs in `theory.md`, plus their checks on the real networks. The pilots and per-image files come from `../colaflow_pilots` (`anti_noise.py`, `duo.py`, `bench_multi.py`).

| File | Checks |
|---|---|
| `theory_check.py` | The statements of `theory.md` on a small random residual network (CPU, float64). |
| `pair_variance.py` | Theorems 1 and 3: the Monte Carlo variance of a two-pass average on the real networks. |
| `gain_check.py` | Proposition 2: the predicted and the measured log-loss gain of the noise average. |
| `path_vs_rho.py`, `path_vs_rho_sites.py` | Theorem 3(b): whether the path and field mismatch set the noise coupling ρ with the teacher. |
| `multi_table.py`, `posthoc.py` | Tables and temperature scaling / Brier score from the per-image files of `bench_multi.py` (CPU only). |

The line of work that followed is in `../readout_sde`.
