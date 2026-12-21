# Human evaluation v2

This is a separate recalculation of the two supplied CSVs on the frozen corrected_v1 sample. It is a consistency check. Reader 1 changed on 19 of 30 items. Reader 2 did not change. All 30 full rankings match after decoding the presentation orders. Treat them as dependent for reporting unless independent collection is established. A remapped copy cannot measure independent inter-rater reliability. The two comparisons with ROUGE-L describe the same preference sequence.

The original files and the import log are in human/private/submitted. The scoring CSVs preserve the frozen text, including four trailing spaces omitted from Reader 1’s export. Only the submitted rank columns were transferred, by dialogue ID. Original judgments, keys and per-item data must stay private.

View the [aggregate outcomes](human/outcomes.csv) and [agreement scores](human/agreement.csv). Recomputing them requires the private v2 inputs on the coordinator’s machine. From that project root, run `python -m experiments.ratings score --out experiments/results/v2`. The original corrected_v1 results remain unchanged.
