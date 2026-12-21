"""Run from the project root. All outputs stay separate from the original experiment."""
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
    return pd.read_csv(raw / f"{split}.csv", dtype=str, keep_default_na=False).set_index("id")


def format_input(dialogue, run):
    lines = [line.strip() for line in dialogue.splitlines() if line.strip()]
    if run == "C":
        speakers = [line.split(":", 1)[0].strip() for line in lines]
        return " ".join(("[SEP] " if i and speakers[i] != speakers[i-1] else "") + line
                        for i, line in enumerate(lines))
    return {"A": " ", "B": " [SEP] "}[run].join(lines)


def new_model():
    torch.manual_seed(42)
    model = EncoderDecoderModel.from_encoder_decoder_pretrained(model_dir, model_dir)
    config = model.generation_config
    config.decoder_start_token_id = tokenizer.cls_token_id
    config.eos_token_id = tokenizer.sep_token_id
    config.pad_token_id = tokenizer.pad_token_id
    return model


def tokenize(dialogues, run):
    texts = [format_input(x, run) for x in dialogues]
    return tokenizer(texts, truncation=True, max_length=512, return_token_type_ids=False,
                     return_attention_mask=False)["input_ids"]


def padded(sequences, multiple):
    width = ((max(map(len, sequences)) + multiple - 1) // multiple) * multiple
    return torch.tensor([x + [0] * (width - len(x)) for x in sequences], device=device)


@torch.inference_mode()
def generate(model, inputs, minimum, beams=1):
    texts, lengths = [], []
    start = perf_counter()
    for i in range(0, len(inputs), batch_size):
        x = padded(inputs[i:i + batch_size], 64)
        ids = model.generate(input_ids=x, attention_mask=x.ne(0),
                             decoder_attention_mask=torch.ones_like(x[:, :1]),
                             min_new_tokens=minimum, max_new_tokens=79, num_beams=beams,
                             no_repeat_ngram_size=3, do_sample=False).cpu().tolist()
        texts.extend(tokenizer.batch_decode(ids, skip_special_tokens=True))
        lengths.extend(sum(t not in (0, 101, 102) for t in seq[1:]) for seq in ids)
    return texts, lengths, perf_counter() - start


def metrics(reference, text):
    s = scorer.score(reference, text)
    words = re.findall(r"\w+", text.lower())
    pairs = list(zip(words, words[1:]))
    return dict(rouge1=s["rouge1"].fmeasure, rouge2=s["rouge2"].fmeasure,
                rougeL=s["rougeL"].fmeasure, precision=s["rougeL"].precision,
                recall=s["rougeL"].recall, words=len(text.split()),
                repeated_bigram=int(len(set(pairs)) < len(pairs)))


def evaluate(model, inputs, rows, minimum, beams=1):
    texts, lengths, seconds = generate(model, inputs, minimum, beams)
    scores = [metrics(ref, text) for ref, text in zip(rows.summary, texts, strict=True)]
    frame = pd.DataFrame(scores, index=rows.index)
    frame["tokens"] = lengths
    frame["prediction"] = texts
    frame["minimum"] = minimum
    return frame, seconds


def bootstrap(predictions, filename="bootstrap.csv"):
    intervals = []
    for subset, rows in [("all", predictions), ("unseen", predictions[~predictions.seen])]:
        gaps = (rows.B_rougeL - rows.A_rougeL).to_numpy()
        rng = np.random.default_rng(42)
        means = rng.choice(gaps, size=(10000, len(gaps))).mean(axis=1)
        low, high = np.quantile(means, [.025, .975])
        intervals.append(dict(subset=subset, n=len(rows), gap=gaps.mean(), low=low, high=high))
    frame = pd.DataFrame(intervals)
    print(frame.to_string(index=False))
    frame.to_csv(out / filename, index=False)


def compare_checkpoints():
    # Recreate the original test settings for all three models. Never replace reader inputs.
    saved = pd.read_csv(original / "predictions.csv", dtype={"id": str},
                        keep_default_na=False).set_index("id")
    rows = saved.rename(columns={"human": "summary"})
    scores = saved[["seen"]].copy()
    report = []
    for run in ["A", "B", "C"]:
        weights = (out if run == "C" else original) / f"best_{run}.pt"
        model = new_model()
        model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
        model.to(device).eval()
        frame, _ = evaluate(model, tokenize(rows.dialogue, run), rows, 3)
        if run in ["A", "B"]:
            print(run, "identical to saved outputs", (frame.prediction == saved[run]).sum(), "/", len(rows))
        scores[f"{run}_rougeL"] = frame.rougeL
        frame.to_csv(out / f"test_{run}.csv")
        for label, sample in [("all", frame), ("unseen", frame.loc[~saved.seen])]:
            report.append(dict(model=run, subset=label, n=len(sample),
                               **sample[["rouge1", "rouge2", "rougeL", "words"]].mean()))
        del model
    table = pd.DataFrame(report)
    print(table.to_string(index=False))
    table.to_csv(out / "test_summary.csv", index=False)
    bootstrap(scores, "bootstrap_replay.csv")


def validation(beam_study=False):
    rows = data("validation")
    rule = pd.cut(rows.dialogue.str.split().str.len(), [0, 40, 80, 150, np.inf],
                  labels=[5, 10, 15, 20]).astype(int)
    rng = random.Random(42)
    sample = [i for m in [5, 10, 15, 20] for i in rng.sample(list(rows.index[rule == m]), 3)]
    review = rows.loc[sample, ["dialogue", "summary"]].copy()
    settings = [(3, b) for b in [1, 2, 4, 8]] if beam_study else [(m, 1) for m in [3, 10, 15, 20, 25, "adaptive"]]
    name = "beams" if beam_study else "length"
    records = []
    for run in ["A", "B"]:
        model = new_model()
        state = torch.load(original / f"best_{run}.pt", map_location="cpu", weights_only=True)
        model.load_state_dict(state)
        model.to(device).eval()
        inputs = tokenize(rows.dialogue, run)
        if beam_study:
            generate(model, inputs[:batch_size], 3)
        for minimum, beams in settings:
            if minimum == "adaptive":
                parts, seconds = [], 0
                for m in [5, 10, 15, 20]:
                    indices = np.flatnonzero(rule.to_numpy() == m)
                    part, t = evaluate(model, [inputs[i] for i in indices], rows.iloc[indices], m)
                    parts.append(part)
                    seconds += t
                frame = pd.concat(parts).loc[rows.index]
            else:
                frame, seconds = evaluate(model, inputs, rows, minimum, beams)

            means = frame.drop(columns=["prediction", "minimum"]).mean()
            records.append(dict(model=run, minimum=minimum, beams=beams, n=len(frame),
                                **means, seconds=seconds))
            print(name, run, minimum, beams, means.round(5).to_dict(), round(seconds, 1), flush=True)
            if not beam_study:
                review[f"{run}_{minimum}"] = frame.prediction
            frame.to_csv(out / f"{name}_{run}_{minimum}_{beams}.csv")
            pd.DataFrame(records).to_csv(out / f"{name}.csv", index=False)
        del model
    if not beam_study:
        fixed = pd.DataFrame(records).query("minimum != 'adaptive' and minimum != 3")
        best = fixed.groupby("minimum").rougeL.mean().idxmax()
        print("Selected fixed minimum", best)
        columns = [f"{r}_{m}" for r in "AB" for m in [3, best, "adaptive"]]
        review[["dialogue", "summary", *columns]].to_csv(out / "review.csv")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("study", choices=["length", "beams", "bootstrap", "test"])
    study = parser.parse_args().study
    print(torch.__version__, torch.cuda.get_device_name(0) if device == "cuda" else device)
    if study == "bootstrap":
        bootstrap(pd.read_csv(original / "predictions.csv", dtype={"id": str}))
    elif study == "test":
        compare_checkpoints()
    else:
        validation(study == "beams")
