# SAMSum results

## Corrected checkpoint comparison

Run `corrected_v1` uses the fixed A and B checkpoints (validation epochs 11 and 9). Validation ROUGE-L was .31974 and .31694 respectively. All neural test outputs use greedy decoding, 3–79 new tokens and a repeated-trigram block. LONGEST-3 extracts messages by character count and restores chronological order.

| System | ROUGE-1 | ROUGE-2 | ROUGE-L | Words | Unseen ROUGE-L |
|---|---:|---:|---:|---:|---:|
| A · spaces | .39144 | .15434 | .31544 | 16.59 | .31256 |
| B · message boundaries | .37765 | .14453 | .31244 | 13.13 | .30909 |
| C · speaker changes | .37479 | .14441 | .30930 | 13.54 | .30564 |
| LONGEST-3 | .32314 | .10346 | .24581 | 40.25 | .24495 |

The full test set has 819 dialogues. The unseen subset has 773 after excluding exact train or validation matches. ROUGE values are mean F1. Word counts use whitespace splitting.

| ROUGE-L difference | All 819 (95% interval) | Unseen 773 (95% interval) |
|---|---:|---:|
| B minus A | −.00299 [−.01148, +.00535] | −.00347 [−.01221, +.00538] |
| C minus A | −.00614 [−.01466, +.00188] | −.00693 [−.01567, +.00156] |
| C minus B | −.00314 [−.01105, +.00457] | −.00345 [−.01154, +.00454] |

Paired percentile intervals use 10,000 resamples of dialogue IDs with seed 42. The B minus A intervals include zero. Neither input format has a clear advantage. These intervals capture test sample variation for fixed checkpoints. Training seed variation remains unmeasured.

### Corrected C selection

The RTX 4060 run used seed 42, PyTorch 2.10.0, CUDA 12.8 and Transformers 4.57.6. Two passes over the same 16 validation dialogues produced identical predictions and scores. Training resumed with dropout enabled, then each validation pass disabled dropout. Epoch 9 gave the highest mean validation ROUGE-L (.31268). Epochs 10 and 11 scored .31171 and .31022, triggering early stopping.

Reloading epoch 9 reproduced all 818 validation predictions and scores before test evaluation. C scored below both A and B on average. All paired intervals include zero. C was evaluated automatically only. See `corrected_v1/model_c/` and `corrected_v1/report_abc/` under the local results directory.

### Exploratory subgroups

| Messages | n | A | B | C | LONGEST-3 | B minus A |
|---|---:|---:|---:|---:|---:|---:|
| 3–6 | 251 | .39042 | .38397 | .37795 | .30034 | −.00645 |
| 7–12 | 246 | .30973 | .30663 | .30218 | .24952 | −.00310 |
| 13–18 | 200 | .26392 | .26817 | .26262 | .21130 | +.00425 |
| 19+ | 122 | .25714 | .24959 | .25896 | .18275 | −.00755 |

B leads A only in the 13–18 group. A leads on 7–12 messages, reversing the earlier cached result. Dialogue length and message count may vary together. See notebook §§4b–4c for speaker, length and media-tag breakdowns.

### Human evaluation

Both readers ranked the same 30 dialogues sampled from 745 eligible IDs after excluding previous reader items and exact overlaps with earlier splits. All 180 ranks passed the [study checks](../SAMSum_Plan.md). Reader 1’s CSV export trimmed a trailing space from four summaries. We matched ranks by ID and retained the frozen text. Both readers tied the one identical A/B pair.

The human reference ranked first in 19 of 30 dialogues for Reader 1 and 29 of 30 for Reader 2. Wins and losses below refer to the first system in each pair.

| Reader | Pair | Wins | Ties | Losses | Win or tie |
|---|---|---:|---:|---:|---:|
| 1 | A vs reference | 9 | 0 | 21 | 30.0% |
| 1 | B vs reference | 8 | 0 | 22 | 26.7% |
| 1 | A vs B | 14 | 1 | 15 | 50.0% |
| 2 | A vs reference | 1 | 0 | 29 | 3.3% |
| 2 | B vs reference | 0 | 0 | 30 | 0.0% |
| 2 | A vs B | 16 | 1 | 13 | 56.7% |

| A/B preference comparison | Matches | Agreement | Cohen’s κ |
|---|---:|---:|---:|
| Reader 1 vs Reader 2 | 14/30 | 46.7% | 0.000 |
| Reader 1 vs ROUGE-L | 15/30 | 50.0% | 0.064 |
| Reader 2 vs ROUGE-L | 19/30 | 63.3% | 0.299 |

For A/B preferences, the observed reader agreement equalled the agreement expected from each reader’s overall label frequencies. Reader 1 preferred B slightly more often, while Reader 2 preferred A more often. This sample gives no consistent reader preference for inserting [SEP] at every message boundary.

In the first disagreement, ROUGE-L narrowly favored B (0.400 vs 0.387). B repeated more details about the location but attributed an action to the wrong speaker and added an unsupported detail. A also misidentified a speaker. This illustrates how word overlap can coexist with factual errors. The review does not establish why either reader chose a particular summary.

### Historical runs

The prior cache differs from checkpoint inference for 797 of 819 A texts and 787 of 819 B texts. In the original 30 examples, 28 texts per model changed. The previous replay Reader 2 form disagrees with its own key and predictions in 56 of 90 summary cells. Keep all earlier judgments with the texts shown to their readers.

The historical C run left dropout active during validation. Its epoch-9 log reports .29598. That selection and the old `test_summary.csv` are exploratory. Use the [corrected workflow](README.md) to regenerate the main tables. The original two-epoch pilot and cached `bootstrap.csv` are historical too.

## Validation only · minimum length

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

An AI-assisted review covered 12 validation examples, three per input length group sampled with seed 42. The comparisons use the original minimum, the best new fixed minimum (10) and the adaptive minimum. This qualitative review concerns validation examples only.

- **13862812** — A joke about an exam distracted both models. Raising B’s minimum to 10 added the wrong recipient of the grade.
- **13829927** — B correctly captured a broken leg at the original minimum. Both longer settings added an unsupported pickup arrangement that the speaker had declined.
- **13729973** — Adaptive decoding added a remark about cheering Laura up in A and implied another accident in B. Neither addition was supported.
- The other nine dialogues produced identical text across the three settings within each model. Some unchanged outputs still contained errors, including the wrong meeting time in 13727930 and invented travel plans in 13681025.

[Validation metrics](results/length.csv) · A new sweep writes the review sample to `length/review.csv` under the run root.

## Validation only · beam search

Validation, 818 dialogues per setting, minimum 3 and maximum 79 new tokens. Time is one wall-clock measurement of generation and decoding per model on the same GPU. It excludes scoring and model loading.

| Beams | A F1 | B F1 | Mean F1 | A seconds | B seconds |
|---|---:|---:|---:|---:|---:|
| 1 | .31974 | .31694 | .31834 | 5.28 | 4.00 |
| 2 | .32828 | .32797 | .32812 | 10.01 | 8.19 |
| 4 | .33435 | .33123 | .33279 | 16.27 | 13.46 |
| 8 | .33550 | .33061 | .33305 | 31.64 | 25.43 |

**Recommendation.** Four beams give most of the observed gain over greedy decoding. Eight beams improve mean ROUGE-L by about .00026 over four and take about 1.9 times as long. With four beams, the mean share of outputs with a repeated word pair fell from 30.6% to 19.9%. This comparison covers validation only. The checkpoint comparison retains greedy decoding.

[beam metrics and generation times](results/beams.csv) · [length study chart](results/length.png)
