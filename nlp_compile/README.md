# Compiling the NLP baselines of the DIRECTOR reproduction (December 2026)

The trained baseline Transformers of our DIRECTOR reproduction (`../director_repro_runner`, the authors' code) are compiled into one velocity field. The result is compared with DIRECTOR on the same baseline.

- **Data:** IMDB and CoLA.
- **Frozen:** the teacher's embedding and head.
- **Field:** a field F(x, t) replaces all 5 blocks. Its default size is depth 1, the size of DIRECTOR's transition model.
- **Loss:** flow matching plus a rollout over all states plus KL to the teacher. No labels.
- **Variants:** `FLOW_LOSS=end|fmend` gives endpoint-only variants. `FLOW_EXPERTS=E` gives time-routed experts with weights interpolated in t (`interp_experts.py`): the tags `exp5i`, which equals the teacher at initialization, and `exp2i`.

| File | Role |
|---|---|
| `compile_imdb.py`, `compile_cola.py` | Train and evaluate one field per teacher seed. IMDB uses DIRECTOR's budget (20 epochs, batch 32) and selects the checkpoint by validation agreement. CoLA runs 100 epochs and keeps the last checkpoint. |
| `interp_experts.py` | The experts field for the authors' block. It replicates logits/√d_model, the trailing GELU and the CoLA mask bias. |
| `nlp_aggregate.py` | Mean ± std over seeds, alongside the teacher and DIRECTOR. |
| `run_imdb.sh`, `run_imdb2.sh`, `run_cola.sh`, `run_cola2.sh`, `queue_*.sh`, `run_smoke.sh` | Runners. The `*2.sh` ones retry after out-of-memory and accept `GPU=auto`. |

- **Environments:** IMDB runs in the `director` env, CoLA in the `cola` env (allennlp); see `../SETUP.md` §7.
- **CoLA speed:** CoLA reads cached ELMo activations from `/data/trinhpn/uq_nlp/cola/elmo_acts.pt` instead of running allennlp's LSTM, which is very slow on shared GPUs.
- **Outputs:** checkpoints, per-seed `*_eval.json` and logs go to `/data/trinhpn/uq_nlp/{imdb,cola}/`.

## Results

**Tables:**
- `results/imdb_summary.md`, `results/cola_summary.md` (12-05, from `nlp_aggregate.py`): teacher, our field, endpoint ablations and DIRECTOR. The metrics are accuracy or MCC, agreement, KL, AURC, AUROC, ECE, NLL and Brier.
- `../colaflow_pilots/results/experts_tables.md`, NLP section: the experts fields `exp5i` and `exp2i` against `ours_d1` at 3–40 Euler steps.

**IMDB, test, 5 seeds:**
- The teacher scores 85.83 ± 0.29.
- Our field at 5 steps scores 85.79 ± 0.23, with 99.00 ± 0.14% agreement with the teacher.
- DIRECTOR scores 86.25 ± 0.09, with 90.26 ± 0.58% agreement.
- DIRECTOR's lower ECE (4.34 vs 6.02) comes with a different classifier.
