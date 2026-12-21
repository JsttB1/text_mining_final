# SAMSum lab results

21 December 2026 · NVIDIA RTX 4060 · PyTorch 2.10.0, CUDA 12.8 · Transformers 4.57.6 · Seed 42

## 1. Minimum summary length

All 818 validation dialogues were decoded with greedy search and a maximum of 79 new tokens. A joins lines with spaces. B inserts `[SEP]` after each message except the last. With a minimum of 3, the saved models reproduced the original validation ROUGE-L F1 exactly for both checkpoints (A epoch 11, B epoch 9).

| Minimum new tokens | A F1 | B F1 | Mean F1 | Precision | Recall | Words | Repeated bigram |
|---|---:|---:|---:|---:|---:|---:|---:|
| 3 (original) | .31974 | .31694 | .31834 | .38866 | .30139 | 15.19 | 30.6% |
| 10 | .31466 | .31240 | .31353 | .36193 | .31205 | 16.15 | 37.5% |
| 15 | .30662 | .30546 | .30604 | .32365 | .33152 | 18.43 | 52.4% |
| 20 | .29657 | .29414 | .29535 | .28955 | .34942 | 21.42 | 67.9% |
| 25 | .28441 | .28327 | .28384 | .26144 | .36385 | 24.65 | 79.6% |
| Adaptive | .31897 | .31868 | .31882 | .37284 | .30976 | 16.27 | 36.9% |

F1, precision and recall refer to ROUGE-L. Columns from Mean F1 onward average both models equally. Repetition measures the percentage of outputs containing any repeated pair of consecutive lowercased words after punctuation removal. Repeated names and ordinary phrases also count. Generation blocks repeated token trigrams, which is a different measure.

**Interpretation.** Larger fixed minima increased recall but reduced precision and F1. Among the four new fixed settings, 10 performed best. The original minimum of 3 still beat all four. Adaptive decoding changed only 52/818 A summaries and 156/818 B summaries. Its average gain over the original was 0.00048 F1 with more repetition. This is weak evidence for changing the default.

### Does dialogue length matter?

Change in validation ROUGE-L F1 from raising the minimum from 3 to 25 tokens, grouped by source words counted before inserting separators.

| Dialogue words | n | A change | B change |
|---|---:|---:|---:|
| ≤40 | 214 | −.0944 | −.0958 |
| 41–80 | 243 | −.0285 | −.0314 |
| 81–150 | 226 | −.0065 | +.0012 |
| 151+ | 135 | −.0021 | +.0024 |

The largest loss occurs on short inputs. On inputs over 150 words, both changes are below .003 in absolute value. These are exploratory subgroup averages.

### Example review

An AI-assisted review covered 12 validation examples, three per input length group sampled with seed 42. The comparisons use the original minimum, the best new fixed minimum (10) and the adaptive minimum. These observations are separate from the independent test ratings.

- **13862812** — A joke about an exam distracted both models. Raising B’s minimum to 10 added the wrong recipient of the grade.
- **13829927** — B correctly captured a broken leg at the original minimum. Both longer settings added an unsupported pickup arrangement that the speaker had declined.
- **13729973** — Adaptive decoding added a remark about cheering Laura up in A and implied another accident in B. Neither addition was supported.
- The other nine dialogues produced identical text across the three settings within each model. Some unchanged outputs still contained errors, including the wrong meeting time in 13727930 and invented travel plans in 13681025.

[Validation metrics](results/length.csv) · The review sample is generated locally as `results/review.csv`.

## 2. Original A/B test comparison

Paired bootstrap of the original saved per-dialogue ROUGE-L F1 differences (B minus A). Each of 10,000 resamples draws as many IDs as the subset contains, with replacement. The 95% interval uses the 2.5th and 97.5th percentiles.

| Subset | n | Mean gap | 95% interval |
|---|---:|---:|---:|
| All test dialogues | 819 | +.00148 | [−.00605, +.00897] |
| No dialogue duplicated in train or validation | 773 | −.00011 | [−.00744, +.00735] |

Both intervals include zero. The data do not establish an advantage for either format. These intervals describe variation across test dialogues for the saved predictions and do not account for training seed variation.

Local data: [paired bootstrap](results/bootstrap.csv)

## 3. Speaker-change markers

C inserts a separator only when the speaker label changes. It used the original training and validation splits, BERT Mini initialization, seed 42, AdamW, batch size 16, learning rate 0.0003, 10% warmup and a 12-epoch limit with patience 2. Batches follow A's length grouping. C peaked at epoch 9 and stopped at epoch 11.

| Model | Best epoch | Validation ROUGE-L F1 | Mean words |
|---|---:|---:|---:|
| A · spaces | 11 | .31974 | 17.17 |
| B · every message | 9 | .31694 | 13.21 |
| C · speaker changes | 9 | .29598 | 14.11 |

C did not improve validation ROUGE-L in this run. A and B came from the existing project checkpoints. C was trained separately, so a single run cannot rule out variation from training.

[C training log](results/training_C.csv) · Per-dialogue predictions are generated locally as `results/validation_C.csv`.

## 4. Beam search

Validation, 818 dialogues per setting, minimum 3 and maximum 79 new tokens. Time is one wall-clock measurement of generation and decoding per model on the same GPU. It excludes scoring and model loading.

| Beams | A F1 | B F1 | Mean F1 | A seconds | B seconds |
|---|---:|---:|---:|---:|---:|
| 1 | .31974 | .31694 | .31834 | 5.28 | 4.00 |
| 2 | .32828 | .32797 | .32812 | 10.01 | 8.19 |
| 4 | .33435 | .33123 | .33279 | 16.27 | 13.46 |
| 8 | .33550 | .33061 | .33305 | 31.64 | 25.43 |

**Recommendation.** Four beams give most of the observed gain over greedy decoding. Eight beams improve mean ROUGE-L by about .00026 over four and take about 1.9 times as long. With four beams, the mean share of outputs with a repeated word pair fell from 30.6% to 19.9%. This comparison covers validation only. The original blind test rankings still refer to greedy outputs.

Local data: [beam metrics and generation times](results/beams.csv) · [length study chart](results/length.png)

## 5. Test results regenerated from saved weights

**Use this table when comparing A, B and C.** All three used greedy decoding, 3–79 new tokens and the same test IDs. New settings explored on validation did not change this comparison.

| Model | ROUGE-1 | ROUGE-2 | ROUGE-L | Words | ROUGE-L on 773 unseen |
|---|---:|---:|---:|---:|---:|
| A | .39144 | .15434 | .31544 | 16.59 | .31256 |
| B | .37765 | .14453 | .31244 | 13.13 | .30909 |
| C | .37771 | .14568 | .31216 | 13.43 | .30860 |

The regenerated B − A gap was −.00299 with a paired 95% interval of [−.01148, +.00535]. On unseen dialogues it was −.00347 [−.01221, +.00538]. Both include zero. A has the highest observed ROUGE-L. No superiority claim is supported by this comparison.

### Reproducibility finding

The original test CSV and the current weights give different predictions. Only 22/819 A summaries and 32/819 B summaries match exactly. Test IDs, input dialogues and references agree. Recomputing ROUGE-L from the original CSV reproduces its scores. Running the original notebook's model construction, tokenization and generation functions on the lab GPU reproduced the new outputs for all 819 IDs in each model. The notebook reads an existing predictions CSV without checking its checkpoint provenance, which could explain the discrepancy. The origin of the older predictions remains unconfirmed.

The two original blind sheets use the old CSV. In each model, 28 of the 30 sampled summaries changed. Keep any existing human judgments with the exact outputs that were rated. For the new checkpoint comparison, [generate separate reader sheets locally](README.md#reproduce-the-runs). They use the same IDs and contain A, B and the human reference. C is evaluated automatically only. Keep the order key and predictions private until both readers finish.

Local data: [test metrics](results/test_summary.csv) · [regenerated bootstrap](results/bootstrap_replay.csv)

### Dialogue length breakdown for the regenerated test outputs

| Source words | n | A ROUGE-L | B ROUGE-L | C ROUGE-L |
|---|---:|---:|---:|---:|
| ≤74 | 415 | .3633 | .3563 | .3663 |
| >74 | 404 | .2662 | .2674 | .2565 |

The threshold is the median test dialogue word count. This table groups by input length. Section 1 varies the minimum output length.
