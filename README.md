# UQ: Thrust 1 critique, continuous-depth compiles and thermalized readouts

This is research code, results and slides for the uncertainty-quantification project.

**Up to November 2026:**
- a critique of "Thrust 1", an SDE scaffold over compiled ViT flows;
- its replacement by a regeneration scaffold with conformal guarantees;
- a like-for-like reproduction of DIRECTOR (arXiv 2602.08920).

**Since December 2026:**
- continuous-depth compiles of ViT-B/16: time-routed experts and depth straightening (CoDeS);
- the pilots that led from them to the thermalized readout, a post-hoc uncertainty method for pretrained ViTs.

## Layout

| Folder | Contents |
|---|---|
| `readout_sde/` | **Thermalized readout** (Dec 2026, the current method): the class token of a pretrained ViT as a Langevin particle held at the training law of its own state, depth by depth. Runs on 10 ImageNet backbones, CIFAR, RoBERTa-MNLI and Qwen3-VL. Theory in `THEORY.md`. See its README. |
| `colaflow_pilots/` | December pilots on compiled flows: CoLa-Flow principles, the Laplace "sidecar", Laplace on DIRECTOR's models (E2), evaluation of the compile variants, depth straightening (`DEPTH_STRAIGHTENING.md`), depth-SDE and antithetic-noise pilots, and the 12-12 deck. See its README. |
| `paper_uq/` | Antithetic depth noise on compiled networks: statements and proofs (`theory.md`) and their checks on the real networks. |
| `imagenet_ladder/` | ViT-B/16 ladder on ImageNet-1k: compiled flows (`compile_flow.py`, now also time-routed experts and the CoDeS controls), the ladder evaluation, the partitioned and conformal scaffolds, and comparisons in DIRECTOR's metrics. See its README. |
| `cifar_ladder/` | The same ladder on CIFAR-10/100 in DIRECTOR's setting, plus all-12-block compiles (`compile_director.py`): DIRECTOR's loss vs ours, endpoint-only, straight flows, LFT, time-routed experts. See its README. |
| `nlp_ladder/` | The ladder on IMDB, CoLA and SST-2 (Qwen2.5-0.5B, 5 seeds). |
| `nlp_compile/` | Compiles of the NLP baselines from the DIRECTOR reproduction (IMDB, CoLA) into one velocity field, against DIRECTOR on the same baseline. See its README. |
| `conformal_ood/`, `director_comparison/` | Conformal OOD flag tables, and our metrics in DIRECTOR's format. |
| `nuisance_pilot/` | Pilot: certified OOD flags on LLM hidden states break under harmless format changes. |
| `experiments/` | First-round experiments (small checkpoints included). |
| `director_repro_runner/` | DIRECTOR reproduction with the authors' code: the job list with README fixes (`jobs.json`), the GPU runner, and `aggregate.py`, which writes `tables.md` and `summary.json`. |
| `figures/figure_Thrust1UQ/` | Plot scripts and figures used in the slides. |
| `proposal_slides/`, `feedback_slides/`, `round2_slides/`, `thrust1_critique_overleaf/` | Beamer decks (compiled on Overleaf). |
| `budget_wait.sh` | Holds a queued job until our summed GPU memory leaves room for it under the lab's per-person cap (`LIMIT_MIB`). |

## Setup

See [SETUP.md](SETUP.md) for running on a new server: environments (`envs/`), path configuration, GPU selection and which data to copy.

## Not in this repository

- **Checkpoints, features, caches and environments** stay on the compute box:
  - `/ephemeral/trinhpn_uq`: about 895 GB, including `rsde/` with the readout outputs and `u8_ood/` with the OpenOOD sets.
  - `/data/trinhpn`: `uq_ckpt` holds the compiled fields from 12-05 on (97 GB), `bench` the shift benchmarks and image caches (46 GB), `uq_nlp` the NLP compiles, and `uq_logs` the training logs.
- **Hugging Face:** checkpoints made up to 2026-11-28 are in [`pntrinh92/uq-checkpoints`](https://huggingface.co/pntrinh92/uq-checkpoints). Later ones are only on the compute box.
- **The DIRECTOR authors' code** is not included. It is `TransDiff`, branch `supplementary`.
- **Inputs to `aggregate.py`:** it also needs the paper's arXiv source (`paper/neurips_2026.tex`) and the per-job logs. Neither is included.
- **The weekly decks** (`.pptx`) are not included either.

## Updating

- **Copied folders:** `director_repro_runner/` and `figures/figure_Thrust1UQ/` are copies of folders that live elsewhere on the compute box. Run `./sync_external.sh` before committing to refresh them.
- **Experts tables:** `colaflow_pilots/experts_table.py` regenerates `colaflow_pilots/results/experts_tables.md`.

## GPU selection

The GPU defaults in the code follow our lab's per-person GPU registration, so set them on any other machine (see SETUP.md):
- `imagenet_ladder/inl_common.py:pick_gpu` and `colaflow_pilots/e2_director_laplace.py` use only the cards in `GPU_PREFER` (default `2`), minus `GPU_EXCLUDE` (default: every other card).
- The NLP compile runners take `GPU=` (default 2, or `auto`).
- The `readout_sde` lanes take the card as an argument.
- `director_repro_runner/runner.py` skips GPU 3 unless `GPU_EXCLUDE` says otherwise.
