# SAMSum experiments

**Status** — [Lab results](RESULTS.md) · [Original notebook](../01_samsum_setup.ipynb)

## Reproduce the runs

Run from the project root using the Python environment in the main README. The lab runs use Python 3.12 and CUDA. The notebook's first section prepares the pinned CSVs in `data/raw/` and BERT Mini in `models/bert-mini/`. Reuse the A/B files in `outputs/exp_sep_e6/`. You can skip the notebook training cells.

```bash
python experiments/run.py bootstrap
python experiments/run.py length
python experiments/train_c.py
python experiments/run.py beams
python experiments/run.py test
```

The test command expects the best C checkpoint. It regenerates A and B alongside C to check the saved predictions. These commands write only to `experiments/results/` and reruns replace files for the corresponding study. Keep predictions and weights local.

The original notebook defaults to the older predictions. For a fresh blind evaluation after the test command, run this snippet in a fresh kernel from the project root, then run notebook sections 5–6. Use the same predictions for both readers. If ratings already exist, keep them with the exact summaries presented to the readers.

```python
import json, random
from pathlib import Path
import pandas as pd
from sklearn.metrics import cohen_kappa_score

seed = 42
out = Path("experiments/results/replay")
out.mkdir(exist_ok=True)
if not (out / "predictions.csv").exists():
    results = pd.read_csv("outputs/exp_sep_e6/predictions.csv", dtype={"id": str}, keep_default_na=False).set_index("id")
    for model in "ABC":
        frame = pd.read_csv(out.parent / f"test_{model}.csv", dtype={"id": str}, keep_default_na=False).set_index("id")
        for metric in ["rouge1", "rouge2", "rougeL"]:
            results[f"{model}_{metric}"] = frame[metric]
        results[model] = frame.prediction
    results.to_csv(out / "predictions.csv")
results = pd.read_csv(out / "predictions.csv", dtype={"id": str}, keep_default_na=False).set_index("id")
sample_ids = random.Random(seed).sample(list(results.index), 30)
```

## Study question

The original test CSV averages 13.92 words for A and 13.77 for B, compared with 20.02 for the human references. Does encouraging longer summaries improve coverage without adding repetition or factual errors? See [the checkpoint comparison](RESULTS.md#reproducibility-finding) for the discrepancy between the original CSV and regenerated predictions.

## 1. Compare fixed minimum lengths

Reuse Nikos’s `best_A.pt` and `best_B.pt` in `outputs/exp_sep_e6/`. A joins messages with spaces. B inserts `[SEP]` between messages. Run both on the same 818 validation dialogues.

| Setting | Minimum new tokens | Maximum new tokens |
|---|---:|---:|
| Current | 3 | 79 |
| Fixed alternatives | 10, 15, 20, 25 | 79 |

Keep greedy decoding, no sampling and the repeated-trigram block. A minimum delays the end token. Record actual output lengths in words and tokens.

## 2. Adapt the minimum to dialogue length

Apply one rule to both models. Count whitespace-separated words in the original dialogue, including speaker labels, before adding separators.

| Dialogue words | ≤40 | 41–80 | 81–150 | 151+ |
|---|---:|---:|---:|---:|
| Minimum new tokens | 5 | 10 | 15 | 20 |

Compare this rule with the current setting and the best fixed alternative. Select one fixed alternative for both models by averaging their validation ROUGE-L F1 scores. Break ties in favor of the smaller minimum.

**Report** one row per model and setting with ROUGE-1/2/L F1, ROUGE-L precision and recall, mean length and the share of summaries containing a repeated word bigram. Inspect the same 12 validation dialogues, three per length group sampled with seed 42, for missing facts, wrong speakers and unsupported additions. Keep these checks separate from the 30 blind test rankings.

## 3. Estimate uncertainty in the original A/B result

Use the existing [predictions](../outputs/exp_sep_e6/predictions.csv). For each test ID, subtract A’s ROUGE-L F1 from B’s. Resample these paired differences with replacement 10,000 times using seed 42. Report the mean gap and the 2.5th and 97.5th percentiles of the bootstrap means. Repeat for the 773 dialogues absent from training and validation.

This interval describes variation across dialogues for the saved checkpoints. It cannot measure variation across training seeds.

## 4. Additional experiments

- **Model C** — Insert `[SEP]` only when the speaker changes. In 48.3% of dialogues, a speaker sends consecutive messages. Train C with the original A/B settings and compare all three under the original decoding rules.
- **Beam search** — Compare 1, 2, 4 and 8 beams on validation with the original length settings. Record ROUGE-L and generation time on the same hardware.

Keep the length study exploratory. The original test results are already known. Use validation for all new setting choices and preserve the original checkpoints, predictions, reader sheets and answer key. Save new work separately under `experiments/`.
