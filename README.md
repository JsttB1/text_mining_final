# SAMSum dialogue summarization

Compare spaces (A), message separators (B) and the LONGEST-3 extractive baseline. The speaker-change model (C) has automatic scores only. See the [notebook](01_samsum_setup.ipynb), [study plan](SAMSum_Plan.md) and [results](experiments/RESULTS.md).

## Run the notebook

Use Python 3.12 from the repository root. Install the pinned packages and select this environment as the notebook kernel.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Run the notebook in order. The first cells fetch missing SAMSum splits and BERT Mini from pinned revisions. Section 3 checks the A/B weights and training logs in `outputs/exp_sep_e6/`. Section 4 reads the verified A/B replay or generates it from those weights on a clean checkout. It never trains a model. C appears only when the verified C run is present. See [reproduction commands](experiments/README.md) to train C on a GPU.

The active run is `experiments/results/corrected_v1/`. The earlier predictions, rankings and `replay/` folder are historical. The original prediction cache differs from the saved checkpoints. Keep the two sets of judgments separate.

The [v2 consistency check](experiments/results/v2/README.md) uses revised ratings for the same sample. The decoded rankings match on all 30 dialogues. The notebook keeps the original `corrected_v1` analysis separate.

The [v3 recalculation](experiments/results/v3/README.md) uses a further Reader 1 revision and the same Reader 2 form. It reports descriptive agreement separately from the original study.

## Coordinate blind evaluation

The local `corrected_v1` study is complete. Both readers evaluated 30 dialogues. See the [aggregate results](experiments/RESULTS.md#human-evaluation). The private forms are required to reproduce the scores locally. A fresh checkout contains no corrected judgments.

After preparing the inputs, the coordinator runs the following once. The check can be repeated after any return.

```bash
python -m experiments.ratings prepare
python -m experiments.ratings check
```

Give each student only their own CSV from the following directories, privately.

- Reader 1 uses `experiments/results/corrected_v1/human/reader_1/reader_1.csv`.
- Reader 2 uses `experiments/results/corrected_v1/human/reader_2/reader_2.csv`.

Read each dialogue independently. Judge facts and speaker identity first, then coverage and readability. Edit only `rank_1`, `rank_2` and `rank_3`. Use 1 for best and 3 for worst, with equal ranks for ties, including identical summaries. Save as a UTF-8 comma-separated CSV. Preserve every ID and text cell. Keep keys, predictions and the other reader’s sheet out of sight until both returns are complete.

The coordinator should preserve submitted originals, place each return at its assigned path and run §§5–6 or the commands below. Changes to the text or key block scoring. Missing ranks leave the comparison pending. Return inconsistent judgments to the same reader for independent review.

```bash
python -m experiments.ratings check
python -m experiments.ratings score
```

After both forms pass, `human/outcomes.csv` and `human/agreement.csv` contain aggregate results. The private directory holds keys, archived returns, per-item preferences and the first disagreement, if any. Inspect it privately before interpreting the aggregate scores. Never publish raw dialogues, reader files, keys or weights. The corrected run directory is ignored by Git.

Codex assisted with implementation, experiment execution and verification. The two readers supply the judgments. The authors should document the assistance used and write their report.
