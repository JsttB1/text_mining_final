# Reproduce the SAMSum runs

Use the [project setup](../README.md) and run the notebook through §1 to obtain the pinned data and BERT Mini initialization. Run the following from the project root. Every command accepts `--out` as a run root. The default is `experiments/results/corrected_v1`.

## Fixed A/B checkpoints

The report can import `experiments/results/test_A.csv` and `test_B.csv` if both exist. On a clean checkout, generate them into a new run instead. Skip the first command if the run already has an `ab/` directory.

```bash
RUN=experiments/results/corrected_v1
python experiments/run.py ab --out "$RUN"
python -m experiments.report --out "$RUN"
```

The first command evaluates A and B only. The inputs are `outputs/exp_sep_e6/best_A.pt` and `best_B.pt`. The report checks checkpoint and split hashes, the 819 string IDs, per-ID prediction fingerprints and reference scores. It joins by ID and recomputes LONGEST-3 from raw dialogue turns. The verified A/B files and manifest stay in `ab/`. See the [coordinator workflow](../README.md#coordinate-blind-evaluation) for the separate human study.

## Model C

Use a fresh `model_c/` destination and the same pinned inputs. The first command is an optional preflight. Training repeats it before any optimizer step.

```bash
python experiments/train_c.py --check-only
python -u experiments/train_c.py --out "$RUN"
python -u experiments/run.py test --out "$RUN"
python -m experiments.report --with-c --out "$RUN"
```

The preflight compares two greedy passes over the first 16 validation items and restores training mode. Each epoch trains with dropout and evaluates all 818 validation examples with dropout disabled. The first highest validation ROUGE-L selects the checkpoint. The test command reloads only C, reproduces the selected validation frame and then evaluates all 819 test IDs. It leaves A/B untouched.

Keep `model_c/run.json`, `training_C.csv`, `best_C.pt`, `validation_C.csv`, `selection.json`, `test_C.csv` and `verified.json` together. If training finished but verification was interrupted, resume with the test command. If training itself stopped early due to an error, keep that directory and start a fresh run under a different `--out`. A conflicting artifact stops the run. Never replace a completed form or copy previous ranks to a new sample.

The A/B and A/B/C reports are separate (`report_ab/`, `report_abc/`). Each contains `test_summary.csv` for full, unseen and subgroup metrics, `messages.csv`, paired `intervals.csv` and a source manifest. Paired resampling uses 10,000 draws and seed 42. The unseen split excludes exact raw dialogue matches to training or validation.

## Optional validation sweeps

```bash
python experiments/run.py length --out "$RUN"
python experiments/run.py beams --out "$RUN"
```

These studies write to separate new `length/` and `beams/` directories. They reuse A and B on all 818 validation dialogues. Fixed minima are 3, 10, 15, 20 and 25 tokens. The adaptive rule uses 5, 10, 15 and 20 tokens for inputs with ≤40, 41–80, 81–150 and 151+ whitespace-separated words. Beam widths are 1, 2, 4 and 8. The held-out comparison retains greedy decoding with 3–79 new tokens and a repeated-trigram block.
