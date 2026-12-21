"""Rebuild aggregate tables without training or opening any reader forms."""
import argparse
import json
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from rouge_score.rouge_scorer import RougeScorer

from .study import data, default_run, digest, freeze, original, pinned, read, save_json, save_once


def longest_3(dialogue):
    lines = [s.strip() for s in dialogue.splitlines() if s.strip()]
    indices = sorted(range(len(lines)), key=lambda i: len(lines[i]), reverse=True)[:3]
    return " ".join(lines[i] for i in sorted(indices))


def selected_c(folder, test):
    selection = json.loads((folder / "selection.json").read_text())
    verified = json.loads((folder / "verified.json").read_text())
    config = json.loads((folder / "run.json").read_text())
    for name in ("best_C.pt", "validation_C.csv", "training_C.csv", "run.json"):
        if selection["files"][name] != digest(folder / name):
            raise ValueError(f"C artifact changed: {name}")
    if (verified["test"] != digest(folder / "test_C.csv") or
            verified["selection"] != digest(folder / "selection.json")):
        raise ValueError("C test and selected checkpoint do not match")
    if any(config["inputs"].get(str(p)) != h for p, h in pinned.items() if p.parent != original):
        raise ValueError("Different C initialization or splits")
    history = pd.read_csv(folder / "training_C.csv")
    best = history.loc[history.validation_rougeL.idxmax()]
    validation = read(folder / "validation_C.csv")
    if set(validation.index) != set(data("validation").index):
        raise ValueError("C validation IDs differ")
    scores = [validation.rougeL.mean(), verified["validation_rougeL"], selection["validation_rougeL"]]
    if selection["epoch"] != best.epoch or not np.allclose(scores, best.validation_rougeL, rtol=0, atol=1e-12):
        raise ValueError("C validation selection mismatch")
    frame = read(folder / "test_C.csv")
    if set(frame.index) != set(test.index) or frame.prediction.str.strip().eq("").any():
        raise ValueError("Incomplete C test predictions")
    print(f"C epoch {int(best.epoch)}, reloaded validation ROUGE-L {best.validation_rougeL:.5f}")
    return frame.loc[test.index]


def predictions(run, include_c):
    test = freeze(run)
    systems = ["A", "B"]
    for m in systems:
        log = pd.read_csv(original / f"training_{m}.csv")
        best = log.loc[log.validation_rougeL.idxmax()]
        print(f"{m} epoch {int(best.epoch)}, validation ROUGE-L {best.validation_rougeL:.5f}")
    if include_c:
        frame = selected_c(run / "model_c", test)
        systems.append("C")
        test["C"] = frame.prediction
        for metric in ["rouge1", "rouge2", "rougeL"]:
            test[f"C_{metric}"] = frame[metric]
    scorer = RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True)
    test["LONGEST-3"] = test.dialogue.map(longest_3)
    scores = [scorer.score(ref, pred) for ref, pred in zip(test.human, test["LONGEST-3"])]
    for key in ["rouge1", "rouge2", "rougeL"]:
        test[f"LONGEST-3_{key}"] = [s[key].fmeasure for s in scores]
    return test, systems + ["LONGEST-3"]


def summarize(test, systems):
    turns = test.dialogue.map(lambda d: [s.strip() for s in d.splitlines() if s.strip()])
    speakers = turns.map(lambda lines: len({s.split(":", 1)[0].strip() for s in lines if ":" in s}))
    words = test.dialogue.str.split().str.len()
    tags = test.dialogue.str.contains(r"<[^<>\s]+>")
    groups = pd.cut(turns.map(len), [0, 6, 12, 18, np.inf], labels=["3-6", "7-12", "13-18", "19+"])
    masks = {
        "all": test.index.notna(), "unseen": ~test.seen,
        "speakers <=2": speakers <= 2, "speakers >=3": speakers >= 3,
        f"words <={words.median():.0f}": words <= words.median(),
        f"words >{words.median():.0f}": words > words.median(),
        "with tag": tags, "without tag": ~tags,
    }
    rows, intervals = [], []
    for subset, mask in masks.items():
        frame = test.loc[mask]
        for m in systems:
            rows.append(dict(subset=subset, model=m, n=len(frame),
                             **{k: frame[f"{m}_{k}"].mean() for k in ("rouge1", "rouge2", "rougeL")},
                             words=frame[m].str.split().str.len().mean()))
        if subset in ("all", "unseen"):
            for a, b in combinations([m for m in systems if m != "LONGEST-3"], 2):
                gap = (frame[f"{b}_rougeL"] - frame[f"{a}_rougeL"]).to_numpy()
                rng = np.random.default_rng(42)
                means = rng.choice(gap, size=(10000, len(gap))).mean(axis=1)
                low, high = np.quantile(means, [.025, .975])
                intervals.append(dict(subset=subset, pair=f"{b} - {a}", n=len(gap),
                                      gap=gap.mean(), low=low, high=high))
    grouped = test.groupby(groups.rename("messages"), observed=True)
    messages = grouped[[m + "_rougeL" for m in systems]].mean()
    messages.columns = systems
    messages.insert(0, "n", grouped.size())
    messages["B - A"] = messages.B - messages.A
    return pd.DataFrame(rows), pd.DataFrame(intervals), messages.reset_index()


def report(run=default_run, include_c=False):
    test, systems = predictions(run, include_c)
    tables = summarize(test, systems)
    folder = run / ("report_abc" if include_c else "report_ab")
    for name, table in zip(["test_summary", "intervals", "messages"], tables):
        save_once(folder / f"{name}.csv", table.to_csv(index=False, float_format="%.12f"))
    inputs = [run / "ab/freeze.json"]
    if include_c:
        inputs.append(run / "model_c/verified.json")
    save_json(folder / "sources.json", {
        "inputs": {str(p.relative_to(run)): digest(p) for p in inputs},
        "bootstrap": {"paired": True, "seed": 42, "resamples": 10000},
        "tables": {p.name: digest(p) for p in folder.glob("*.csv")},
    })
    return tables


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=default_run)
    parser.add_argument("--with-c", action="store_true")
    args = parser.parse_args()
    for table in report(args.out, args.with_c):
        print(table.round(5).to_string(index=False))
