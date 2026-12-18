# Thermalized readout

This is post-hoc uncertainty for a pretrained ViT. It needs no training. The class token is treated as a Langevin particle that is held, depth by depth, at the training law of its own state.

## Method (`rsde2.py`)

- **Cost:** patch tokens run once, and their keys and values are cached. S = 32 class-token particles then re-run the blocks against that cache. The cost is about S/197 of a forward pass, ≈ 1.16× at S = 32 (`cost.py` measures it).
- **Kernel:** after each block k < K − 1, an exact Ornstein–Uhlenbeck step acts on the token, c ← μ_k + a (c − μ_k) + s Σ_k^{1/2} ξ, with a² + s² = 1. μ_k and Σ_k are the token's training mean and covariance at that depth, so the training law is left invariant.
- **Predictive:** the mean of the particles' softmax outputs.
- **Strength s:** one per network, chosen on calB only. There are two rules:
  - *best*: the lowest calB NLL after temperature scaling;
  - *rule*: the largest s whose calB NLL after TS is ≤ the plain network's.
- **Depth-free parameter:** the total rate Γ = −(K − 1) log a.
- **OOD score:** the work W an input does on the readout, i.e. the final energy plus the heat along depth.

Usage, kernel syntax and the baselines (flip, MC dropout, KFAC last-layer Laplace, 3-model ensemble, ViM, GEN, KNN, Mahalanobis) are in the docstring of `rsde2.py`:

```
python rsde2.py fit MODEL                  # training moments per depth (100,234 ImageNet train images)
python rsde2.py run MODEL TAG cfg ...      # e.g. cfg = base, flip, ou:0.5, ou:0.5+flip, opt:2.45, mcd:0.05:8, lla
```

**Theory:** `THEORY.md` (draft) has eight results:
- fluctuation–dissipation (Theorem 1) and forgetting (Theorem 2);
- dissipated heat (Proposition 3) and the first law (Proposition 4);
- the continuum limit and the depth-free strength (Theorem 5);
- Blackwell optimality of the isotropic kernel (Theorem 6);
- the optimal depth schedule (Theorem 7);
- flow matching and the K-step network (Theorem 8).

The numerical checks are `theory_check.py`, `theory_check2.py` and `theory_check3.py` (CPU only).

## Main result: ImageNet, 10 backbones (`analyze_mcd.py`)

All NLLs are after temperature scaling on calB (5k ImageNet val images).
- **Test:** 10k ImageNet val images.
- **Shift:** the mean over ImageNet-V2 (10k), Sketch (10k), R (10k), A (7.5k) and C (15k).
- **MC dropout:** dropout on attention, projections and MLPs, 8 passes, rate p ∈ {0.01, 0.03, 0.05, 0.1, 0.2, 0.3}.
- **Selection:** both methods use their *best* calB setting, and the same images go into every column.

| Backbone (timm) | Test NLL: plain | MC dropout | Thermalized | Shift NLL: plain | MC dropout | Thermalized |
|---|---|---|---|---|---|---|
| ViT-B/16 `orig_in21k_ft_in1k` | 0.6907 | 0.6556 (p .05) | 0.6749 (s .4) | 2.5174 | 2.4911 | **2.4770** |
| ViT-B/16 `augreg_in21k_ft_in1k` | 0.5491 | 0.5713 (p .01)* | 0.5457 (s .3) | 2.0179 | 2.1722* | **1.9875** |
| ViT-B/16 `augreg2_in21k_ft_in1k` | 0.5607 | 0.5719 (p .01)* | 0.5595 (s .4) | 1.9804 | 2.0645* | **1.9599** |
| ViT-B/16 `augreg_in1k` | 0.8422 | 0.8369 (p .03) | 0.8133 (s .4) | 3.1414 | 3.1463 | **3.0614** |
| CLIP-B/16 `openai_ft_in1k` | 0.5790 | 0.5829 (p .01) | 0.5520 (s .5) | 1.8476 | 1.9050 | **1.7028** |
| DeiT-B `fb_in1k` | 0.7489 | 0.7409 (p .01) | 0.7067 (s .5) | 2.8542 | 2.8458 | **2.7337** |
| DeiT3-B `fb_in22k_ft_in1k` | 0.5781 | 0.5713 (p .01) | = plain† | 2.0158 | 2.0021 | = plain† |
| ViT-S/16 `augreg_in21k_ft_in1k` | 0.6617 | 0.6725 (p .01)* | 0.6565 (s .4) | 2.6152 | 2.7159* | **2.5731** |
| ViT-L/16 `augreg_in21k_ft_in1k` | 0.4982 | 0.4963 (p .01) | 0.4946 (s .3) | 1.6573 | 1.6560 | **1.6364** |
| DeiT3-L `fb_in22k_ft_in1k` | 0.5213 | 0.5240 (p .03) | 0.5214 (s .4) | 1.6204 | 1.6783 | 1.6206 |

\* MC dropout's lowest rate already loses to the plain network on calB.
† No strength beats the plain network on calB.

**Shift NLL:** the thermalized readout beats MC dropout on all 9 backbones where calB picks a strength. The 95% paired-bootstrap CI of the difference excludes 0 every time (`analyze_mcd.py` prints the CIs).

**Test NLL:** it is better than MC dropout on 6 of those 9, ties on ViT-L and DeiT3-L, and loses on ViT-B orig.

**The *rule* selection and `+flip`:** the script also prints both, with ECE and accuracy.

## Files

| Group | Files |
|---|---|
| Method | `rsde2.py` (main), `rsde.py` (first version, kept for the runs made with it), `rsde_cifar.py` (CIFAR ladder), `rsde_nlp.py` (RoBERTa-large-MNLI), `vlm_readout.py` (answer token of Qwen3-VL), `rsde_score.py` (score-matched thermostats; MC dropout with attention dropout) |
| Analysis | `analyze.py` (strength sweeps `sw_*`), `analyze_sched.py` (schedules and kernel ablations `sched_*`, `abl_*`), `analyze_ood.py` (OpenOOD v1.5), `analyze_mcd.py`, `analyze_score.py`, `analyze_flow.py`, `pairs.py` (paired CIs between two runs), `oracle_temp.py`, `cost.py` |
| Baselines | `dac.py` (density-aware calibration), `ens_ou.py` (on top of the 3-ViT-B ensemble) |
| Compiled networks and flow matching (fields trained by `../colaflow_pilots/train_sde.py`, tags `in_r*` and `sde*`, and by `train_arms.py`) | `rsde_flow.py` (readout on compiled ViT-B fields), `compile_eval.py`, `train_arms.py` (matched arms with and without flow matching), `exact_flow.py` (closed-form compile), `readout_compile.py`, `substep.py`, `perturb.py`, `why_fm.py`, `vlm_compile.py` |
| Data caches | `cache_images.py` (uint8 evaluation sets), `cache_ood.py` (OpenOOD v1.5 sets) |
| Orchestration | `lane.sh`, `lane2.sh`, `lane_mcd.sh`, `queue.sh`, `run_flow.sh`, `fit_flow.sh`, `nlp_chain.sh`; `jobs/` holds the queue files actually run (`q*.sh`, `q*.txt`) and their launch helpers; `logs/` holds the logs of finished runs |

**Paths:**
- Outputs go to `$RSDE_OUT`, by default `/ephemeral/trinhpn_uq/rsde`: `stats/` (training moments), `res/<tag>.npz` (per-image results) and `arms/` (compiled arms).
- Inputs: the image caches in `/data/trinhpn/bench/u8`, the OpenOOD sets in `/ephemeral/trinhpn_uq/u8_ood`, and ImageNet in `/data/trinhpn/imagenet-1k/data`.
