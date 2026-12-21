import argparse
import random
import re
from pathlib import Path
from time import perf_counter
import numpy as np
import pandas as pd
import torch
from rouge_score.rouge_scorer import RougeScorer
from transformers import BertTokenizerFast, EncoderDecoderModel, logging

raw = Path("data/raw/6b929ff10edec703164e3ddb2e94aae058c9ab5f")
original = Path("outputs/exp_sep_e6")
out = Path("experiments/results")
out.mkdir(parents=True, exist_ok=True)
model_dir = "models/bert-mini"
tokenizer = BertTokenizerFast.from_pretrained(model_dir)
scorer = RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True)
logging.set_verbosity_error()  # Cross-attention is initialized before loading the trained weights.
device = "cuda" if torch.cuda.is_available() else "cpu"
batch_size = 16

def data(split):
    df = pd.read_csv(raw / f"{split}.csv", dtype=str, keep_default_na=False)
    df.set_index("id", inplace=True)
    return df

def format_input(dialogue, run):
    # Remove empty lines and surrounding whitespace
    lines = [line.strip() for line in dialogue.splitlines() if line.strip()]

    if run == "C":
        # Extract speaker names
        speakers = [line.split(":", 1)[0].strip() for line in lines]

        formatted_lines = []
        for i, line in enumerate(lines):
            separator = ""
            if i > 0 and speakers[i] != speakers[i - 1]:
                separator = "[SEP] "
            formatted_lines.append(separator + line)

        return " ".join(formatted_lines)

    # Use a different separator depending on the run
    separator = {"A": " ", "B": " [SEP] "}[run]
    return separator.join(lines)


def new_model():
    torch.manual_seed(42)
    model = EncoderDecoderModel.from_encoder_decoder_pretrained(model_dir, model_dir)
    config = model.generation_config
    config.decoder_start_token_id = tokenizer.cls_token_id
    config.eos_token_id = tokenizer.sep_token_id
    config.pad_token_id = tokenizer.pad_token_id
    return model


def tokenize(dialogues, run):
    # format dialogues
    texts = [format_input(x, run) for x in dialogues]
    # tokenize and truncate sequences
    tokens = tokenizer(
        texts,
        truncation=True,
        max_length=512,
        return_token_type_ids=False,
        return_attention_mask=False
    )

    return tokens["input_ids"]

def padded(sequences, multiple):
    # round up the longest sequence length to the nearest multiple
    max_length = max(len(seq) for seq in sequences)
    width = ((max_length + multiple - 1) // multiple) * multiple

    # Pad shorter sequences with zeros
    padded_sequences = []
    for seq in sequences:
        padded_seq = seq + [0] * (width - len(seq))
        padded_sequences.append(padded_seq)
        
    return torch.tensor(padded_sequences, device=device)

@torch.inference_mode()
def generate(model, inputs, minimum, beams=1):
    """
    Takes input sequences, generates text using a model, 
    and returns the generated texts, their lengths, and the time taken.
    """
    texts = []
    lengths = []

    start = perf_counter()
    # for every batch
    for i in range(0, len(inputs), batch_size):
        batch = inputs[i:i + batch_size]
        x = padded(batch, 64)
        # generate output sequences
        ids = model.generate(
            input_ids=x,
            attention_mask=x.ne(0),
            decoder_attention_mask=torch.ones_like(x[:, :1]),
            min_new_tokens=minimum,
            max_new_tokens=79,
            num_beams=beams,
            no_repeat_ngram_size=3,
            do_sample=False
        ).cpu().tolist()

        # token IDs -> readable text
        texts.extend(tokenizer.batch_decode(ids, skip_special_tokens=True))

        # count tokens (excluding special)
        for seq in ids:
            length = sum(token not in (0, 101, 102) for token in seq[1:])
            lengths.append(length)

    return texts, lengths, perf_counter() - start

def metrics(reference, text):
    """Calculate ROUGE scores"""
    scores = scorer.score(reference, text)
    rouge_l = scores["rougeL"]

    words = re.findall(r"\w+", text.lower())
    bigrams = list(zip(words, words[1:]))

    return {
        "rouge1": scores["rouge1"].fmeasure,
        "rouge2": scores["rouge2"].fmeasure,
        "rougeL": rouge_l.fmeasure,
        "precision": rouge_l.precision,
        "recall": rouge_l.recall,
        "words": len(text.split()),
        "repeated_bigram": int(len(set(bigrams)) < len(bigrams))
    }


def evaluate(model, inputs, rows, minimum, beams=1):
    texts, lengths, seconds = generate(model, inputs, minimum, beams)
    
    scores = []
    for ref, text in zip(rows.summary, texts, strict=True):
        scores.append(metrics(ref, text))
        
    df = pd.DataFrame(scores, index=rows.index)
    df["tokens"] = lengths
    df["prediction"] = texts
    df["minimum"] = minimum
    
    return df, seconds

def bootstrap(predictions, filename="bootstrap.csv"):
    intervals = []
    subsets = [
        ("all", predictions),
        ("unseen", predictions[~predictions.seen])
    ]

    for subset, rows in subsets:
        # Calculate the ROUGE-L difference between methods B and A
        gaps = (rows.B_rougeL - rows.A_rougeL).to_numpy()

        # get 10k bootstrap samples and calculate their means
        rng = np.random.default_rng(42)
        samples = rng.choice(gaps, size=(10000, len(gaps)))
        means = samples.mean(axis=1)
        low, high = np.quantile(means, [0.025, 0.975])
        
        intervals.append({
            "subset": subset,
            "n": len(rows),
            "gap": gaps.mean(),
            "low": low,
            "high": high
        })

    df = pd.DataFrame(intervals)
    print(df.to_string(index=False))
    df.to_csv(out / filename, index=False)


def compare_checkpoints():
    """Evaluate models A, B, and C on the original test dataset."""
    saved = pd.read_csv(
        original / "predictions.csv",
        dtype={"id": str},
        keep_default_na=False
    ).set_index("id")

    rows = saved.rename(columns={"human": "summary"})
    scores = saved[["seen"]].copy()

    report = []
    for run in ["A", "B", "C"]:

        weights = (out if run == "C" else original) / f"best_{run}.pt"

        model = new_model()
        state = torch.load(weights, map_location="cpu", weights_only=True)
        model.load_state_dict(state)
        model.to(device)
        model.eval()

        # predict and evaluate the model
        inputs = tokenize(rows.dialogue, run)
        df, _ = evaluate(model, inputs, rows, 3)

        scores[f"{run}_rougeL"] = df.rougeL
        df.to_csv(out / f"test_{run}.csv")

        subsets = [("all", df), ("unseen", df.loc[~saved.seen])]

        for label, sample in subsets:
            report.append({
                "model": run,
                "subset": label,
                "n": len(sample),
                **sample[["rouge1", "rouge2", "rougeL", "words"]].mean()
            })

        del model # free up space

    # display and save the comparison results
    table = pd.DataFrame(report)
    print(table.to_string(index=False))
    table.to_csv(out / "test_summary.csv", index=False)
    bootstrap(scores, "bootstrap_replay.csv")

def select_review_samples(rows, rule):
    """Select three random examples from each dialogue length group."""

    rng = random.Random(42)
    sample = []

    for minimum in [5, 10, 15, 20]:
        indices = list(rows.index[rule == minimum])
        sample.extend(rng.sample(indices, 3))

    return rows.loc[sample, ["dialogue", "summary"]].copy()

def load_checkpoint(run):
    model = new_model()
    weights = original / f"best_{run}.pt"
    state = torch.load(weights, map_location="cpu", weights_only=True)
    model.load_state_dict(state)
    model.to(device).eval()

    return model

def run_validation(model, inputs, rows, rule, minimum, beams):
    """Generate predictions and evaluate one set of generation settings."""

    if minimum == "adaptive":
        parts = []
        seconds = 0

        # different minimum lengths for each dialogue group
        for length in [5, 10, 15, 20]:
            indices = np.flatnonzero(rule.to_numpy() == length)

            part, elapsed = evaluate(
                model,
                [inputs[i] for i in indices],
                rows.iloc[indices],
                length
            )

            parts.append(part)
            seconds += elapsed

        df = pd.concat(parts).loc[rows.index]

    else:
        # use the same generation settings for all dialogues
        df, seconds = evaluate(model, inputs, rows, minimum, beams)

    return df, seconds

def validation(beam_study=False):
    """Test generation settings using evaluation metrics"""
    rows = data("validation")
    rule = pd.cut(
        rows.dialogue.str.split().str.len(),
        [0, 40, 80, 150, np.inf],
        labels=[5, 10, 15, 20]
    ).astype(int)

    review = select_review_samples(rows, rule)

    # experiment settings
    if beam_study:
        settings = [(3, b) for b in [1, 2, 4, 8]]
        name = "beams"
    else:
        settings = [(m, 1) for m in [3, 10, 15, 20, 25, "adaptive"]]
        name = "length"

    records = []

    # evaluate both models
    for run in ["A", "B"]:
        model = load_checkpoint(run)
        inputs = tokenize(rows.dialogue, run)

        if beam_study:
            generate(model, inputs[:batch_size], 3)

        for minimum, beams in settings:
            df, seconds = run_validation(model, inputs, rows, rule, minimum, beams)
            means = df.drop(columns=["prediction", "minimum"]).mean()

            records.append({
                "model": run,
                "minimum": minimum,
                "beams": beams,
                "n": len(df),
                **means,
                "seconds": seconds
            })

            if not beam_study:
                review[f"{run}_{minimum}"] = df.prediction

            # save individual predictions and experiment results
            df.to_csv(out / f"{name}_{run}_{minimum}_{beams}.csv")
            pd.DataFrame(records).to_csv(out / f"{name}.csv", index=False)

        del model

    if not beam_study:
        # Find the fixed minimum length with the highest average ROUGE-L
        results = pd.DataFrame(records)

        fixed = results[
            (results["minimum"] != "adaptive") &
            (results["minimum"] != 3)
        ]

        best = fixed.groupby("minimum")["rougeL"].mean().idxmax()
        print("Selected fixed minimum", best)

        # save selected predictions for manual comparison
        columns = [f"{run}_{minimum}" for run in "AB" for minimum in [3, best, "adaptive"]]
        review[["dialogue", "summary", *columns]].to_csv(out / "review.csv")
    
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("study", choices=["length", "beams", "bootstrap", "test"])
    study = parser.parse_args().study

    if study == "bootstrap":
        bootstrap(pd.read_csv(original / "predictions.csv", dtype={"id": str}))
    elif study == "test":
        compare_checkpoints()
    else:
        validation(study == "beams")