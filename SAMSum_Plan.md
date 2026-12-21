# SAMSum study plan

**Research question** — Does marking every message boundary with [SEP] improve BERT2BERT dialogue summaries, and how often do independent readers rate each model at least as highly as the human reference?

Run `corrected_v1` uses the A/B checkpoints from `outputs/exp_sep_e6/`. The two-epoch pilot is historical. The later cached predictions also differ from the saved checkpoints. Keep the old scores and rankings attached to their original texts.

## 1. Automatic evaluation

Use 14,731 training pairs, 818 validation pairs and 819 test pairs. The 773 unseen items exclude exact training or validation dialogue matches. Use BERT Mini, seed 42, AdamW at 0.0003, batch size 16, 10% warmup and linear decay. Select the first maximum validation ROUGE-L F1 over at most 12 epochs with patience 2. Use greedy decoding with 3–79 new tokens and a repeated-trigram block.

| Model | Input | Best epoch | Validation ROUGE-L |
|---|---|---:|---:|
| A | Spaces | 11 | .31974 |
| B | [SEP] between messages | 9 | .31694 |
| C | [SEP] at speaker changes | 9 | .31268 |

C receives automatic evaluation only. LONGEST-3 extracts the three longest messages in their original order. Compare ROUGE-1/2/L and output length on both test subsets. Use paired 95% bootstrap intervals over dialogues (10,000 resamples, seed 42). Keep the length and beam sweeps on validation. See [verified results](experiments/RESULTS.md).

## 2. Fresh reader study

**Status** — Both readers completed all 30 dialogues. All 180 ranks and all displayed summaries passed verification. See the [human evaluation results](experiments/RESULTS.md#human-evaluation).

Exclude the original 30 reader IDs and the 46 test dialogues seen in training or validation. Two IDs meet both exclusions. Preserve test order and draw 30 of the remaining 745 IDs with Python’s `random.Random(42).sample`. This population differs from the original sample. Limit preference claims to the fresh 30 examples.

Shuffle A, B and the reference independently for each reader with seeds 43 and 44. Lowercase every displayed summary. Rank independently on factual accuracy and correct speakers, then coverage and readability. Allow ties and require identical displayed summaries to tie. Verify all IDs, dialogue texts, orders, summaries and ranks before analysis.

## 3. Agreement

Report wins, ties and losses for A versus the reference, B versus the reference and A versus B for each reader. The primary measure is (wins + ties) / 30 against the reference. For A/B preferences, compare reader–reader and each reader with ROUGE-L using raw agreement and unweighted Cohen’s κ. Round F1 to 12 decimals for ties and report undefined κ when both series use one constant label. Inspect one disagreement privately if available.

Follow the [reader workflow](README.md#coordinate-blind-evaluation). Publish aggregates only after both complete forms pass verification.
