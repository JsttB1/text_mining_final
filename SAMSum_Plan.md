# SAMSum dialogue summarization

**Research question** — How often do readers rate a fine-tuned BERT-based abstractive summary as good as or better than the human-written SAMSum summary?

**Due 24 December 2026** · [Training and ROUGE evaluation](01_samsum_setup.ipynb) complete · Independent reader rankings pending

Both runs used BERT Mini for two epochs with a batch size of 16. Epoch 2 gave the best validation ROUGE-L for both.

## 1. Fine-tune two versions

Use BERT2BERT, with a BERT encoder to read the dialogue and a BERT decoder configured to generate the summary. Change only how the input marks speaker turns.

| Run | Preprocessing | Example input |
| --- | --- | --- |
| A · Baseline | Join turns with spaces | `Mia: Lunch? Sam: At noon.` |
| B · Turn markers | Insert the tokenizer’s `[SEP]` token between turns | `Mia: Lunch? [SEP] Sam: At noon.` |

Keep speaker names, message order and human targets unchanged. Check a few tokenized examples to confirm the markers survive. Summarize dialogue lengths, speaker counts and how often each format gets truncated.

Start both runs from the same initial weights with seed 42, the same training budget and identical decoding. Use the existing 14,731 training pairs. Select each checkpoint by ROUGE-L F1 on the 818 validation pairs, then freeze settings and generate both summaries for all 819 test dialogues.

## 2. Compare with human summaries

Randomly select 30 test dialogues with seed 42 before viewing outputs. For each dialogue, shuffle the three summaries (A, B and the human reference) and hide their sources. Both students independently rank them, allowing ties. Prioritize factual accuracy and correct speakers, then coverage of key points and readability.

For each student, report wins, ties and losses for A vs human, B vs human and A vs B. The main result for each model is **(wins + ties) / 30** against the human summary. A vs B still tells us which approach readers prefer if both lose to the human.

## 3. Does ROUGE agree with readers?

Mean test F1 against the human reference on all 819 dialogues

| Run | ROUGE-1 | ROUGE-2 | ROUGE-L |
| --- | ---: | ---: | ---: |
| A · Baseline | 0.3226 | 0.1057 | 0.2695 |
| B · Turn markers | 0.3279 | 0.1064 | 0.2726 |

B scored slightly higher in this single run. Of the 819 dialogues, 42 also occur in training and 4 in validation. On the other 773, ROUGE-L was 0.2681 for A and 0.2721 for B. Two repeated dialogues are in the fixed reader sample. Only the blind rankings can answer the main question.

For each of the 30 dialogues, record three A/B preferences, one from each reader and one from ROUGE-L F1. Use **A wins**, **B wins** or **tie**. Higher scores win and equal scores tie.

- Calculate raw agreement and Cohen’s κ between the two readers before discussion, then between ROUGE-L and each reader.
- Show one disagreement if available and use the dialogue to explain what the overlap score missed or rewarded.

Limit claims about human preference to the 30 rated dialogues. Save the predictions, per-dialogue scores and independent rankings by dialogue ID.
