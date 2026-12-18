# SAMSum dialogue summarization

[Experiment notebook](01_samsum_setup.ipynb) · [A/B plan](SAMSum_Plan.md)

## Run

Open the notebook in VS Code, choose the project’s `.venv` kernel and run all cells. For a fresh install, run these commands from the project root first.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

The first run downloads [SAMSum](https://huggingface.co/datasets/knkarthick/samsum) and [BERT Mini](https://huggingface.co/google/bert_uncased_L-4_H-256_A-4), then trains both versions. Later runs reuse completed checkpoints and predictions in `outputs/`. Choose a new output directory in section 1 before changing settings. Keep the data, weights and generated text local.

## Rate summaries

Each student should open only their own `outputs/reader_1.csv` or `outputs/reader_2.csv`. Turn on text wrapping. For each dialogue, rank the three summaries in `rank_1`, `rank_2` and `rank_3`. Use 1 for best and 3 for worst, allowing equal ranks. Prioritize facts and correct speakers, then coverage and readability.

Save both CSVs with their original names and IDs. Rerun the notebook to calculate agreement. Avoid opening `predictions.csv` until both students have finished.

Codex helped prepare the notebook, run the experiments and check the scoring code. Human judgments must come from the two readers.
