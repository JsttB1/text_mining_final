# Human evaluation v3

This recalculation uses the revised Reader 1 form and the unchanged Reader 2 form on the same 30 dialogues as `corrected_v1` and [v2](../v2/). All 180 ranks passed validation. The import matched rows by ID and preserved the original summary text, including four trailing spaces omitted from the Reader 1 export.

Reader 1 revised 7 of the 30 rankings relative to v2. After decoding each reader’s presentation order, the full three-way rankings matched on 23 dialogues. The A/B preferences matched on 24 dialogues (80.0%, Cohen’s κ = 0.630). The extra match occurs because a change in the reference rank can leave the relative order of A and B unchanged.

Treat these figures as descriptive. The revision followed the v2 comparison, in which all rankings matched. Independent collection of the revised ratings has not been established, so v3 cannot establish independent inter-rater reliability.

See the [pairwise outcomes](human/outcomes.csv) and [A/B agreement](human/agreement.csv). To reproduce the scores with the private inputs, run `python -m experiments.ratings score --out experiments/results/v3` from the project root.
