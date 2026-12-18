# Pilots on compiled flows (December 2026)

This folder holds the experiments run between 4 and 12 December 2026 on the continuous-depth compiles of ViT-B/16, from `../cifar_ladder` and `../imagenet_ladder`. The scripts are grouped below by question. Each docstring states the question, the setting and the output file.

Results are in `results/`:
- JSON from the scripts;
- `experts_tables.md`, every time-routed experts result, written by `experts_table.py`;
- `e2_summary.md`.

Large arrays are written to `/ephemeral/trinhpn_uq/<ladder>/` or `/data/trinhpn/uq_ckpt/<ladder>/colaflow_pilots/`.

## Write-ups

- **`DEPTH_STRAIGHTENING.md`:** depth straightening (CoDeS). A pretrained ViT improved by straightening its own continuous-depth completion; it covers the method, objective, main ImageNet result, mechanism, controls and how to reproduce.
- **Weekly decks:** `build_deck_1212.py` builds the 11 Dec deck from `results/report_1212.json`, which `report_1212.py` writes. The deck builder also reads `results/method_compare_1212.json`; the script that wrote that file is not in the repo. The deck builder needs `python-pptx`, which the main env does not have.

## Scripts by question

| Question (date) | Scripts | Main output |
|---|---|---|
| CoLa-Flow principles: does state noise reach the logits (P1), is coherent Laplace well-posed as steps grow (P2), which likelihood for generative FM (P3)? (12-04) | `p1_noise_energy.py`, `p2_step_sweep.py`, `p2_analyze.py`, `p3_toy_tweedie.py`, `acc_step_sweep.py`, `run_pilot.sh` | `p1_noise_energy.json`, `p2_step_sweep.json`, `p3_toy_tweedie.json`, `acc_step_sweep.json` |
| Sidecar: keep the ViT's logits and take only the epistemic covariance from its compiled flow; is the flow needed, or is a Laplace on the ViT as good? (12-04) | `sidecar_full.py`, `sidecar_full_analyze.py`, `sidecar_analyze.py`, `sidecar_c100.py`, `sidecar_c100_analyze.py`, `vit_laplace_full.py`, `vit_blocks_analyze.py`, `vit_laplace_c100.py`, `vk100_analyze.py`, `de_member.py` (deep-ensemble members), `run_sidecar_full.sh`, `run_sc100*.sh`, `run_vit_kfac*.sh`, `run_vk100.sh`, `run_de.sh` | `sidecar_full.json`, `sidecar_c100.json`, `vit_blocks.json`, `vit_kfac_c100_tune.json` |
| E2: coherent Laplace on DIRECTOR's own trained models (authors' code, our 5-seed reproduction; `director` env) (12-04) | `e2_director_laplace.py`, `e2_aggregate.py`, `run_e2.sh`, `run_e2r.sh` | `e2/`, `e2_summary.json`, `e2_summary.md` |
| Compile variants: endpoint-only, straight flows, LFT, time-routed experts (12-05 to 12-11) | `endpoint_eval.py`, `straight_eval.py`, `straight_diag.py`, `experts_table.py`, `block_lipschitz.py` | `endpoint_ablation.json`, `straight_*.json`, `lft_*.json`, `experts_*.json`, `experts_tables.md` |
| Laplace over the experts flow: coherent random ODE (12-11) | `expert_laplace.py`, `expert_laplace_analyze.py`, `run_expert_laplace.sh`, `laplace_mc.py`, `run_laplace_mc.sh` | `expert_laplace_c10_e12i*.json`, `laplace_mc_in_init_in_e12i_imagenet.json` |
| Depth straightening (CoDeS): multi-resolution evaluation, temperature-scaled comparison with the teacher, shift benchmarks, folding into a plain ViT (12-11, 12-12) | `resolution_eval.py`, `run_resolution_eval.sh`, `resolution_signal_check.py`, `ts_compare.py`, `bench_eval.py`, `bench_imagenet_c.py`, `run_bench.sh`, `fold_check.py`, `save_init_net.py`, `hidden_noise_check.py`, `deit_check.py`, `viz_learning.py`, `viz_learning_plot.py`, `report_1212.py`, `build_deck_1212.py` | `resolution_eval_*.json`, `report_1212.json`, `deit_check.json`, `viz_learning.png` |
| Continuous-depth UQ: Liouville density of a pre-LN ViT, depth sensitivity, flow-matching residual as a signal (12-11, 12-12) | `liouville_pilot.py`, `depth_sensitivity.py`, `run_depth_sens.sh`, `fm_residual_pilot.py`, `fm_posterior.py` | logs and `/data/trinhpn/uq_ckpt/...` |
| Depth SDEs and noise: marginal-preserving noise, score-corrected SDE, antithetic pairs, path-coupled pairs across fields (12-12) | `ou_shift_pilot.py`, `sde_uq.py`, `sde_h.py`, `drop_sde.py`, `train_sde.py`, `mc_noise_pilot.py`, `anti_noise.py`, `learn_noise.py`, `train_pair.py`, `learn_pair.py`, `duo.py`, `noise_corr.py`, `routes.py`, `tails.py`, `res_passes.py`, `res_passes2.py`, `mean_type.py`, `bench_multi.py` | per-image files; tables via `../paper_uq/multi_table.py` |
| NLP rows of the 12-12 deck | `nlp_report_1212.py` | `nlp_1212.json` |

`logs_*.log` are the logs of the resolution, Laplace and hidden-noise runs.

The depth-SDE and antithetic-noise line continued in `../paper_uq` (theory) and then in `../readout_sde`. `../readout_sde` is the current method.
