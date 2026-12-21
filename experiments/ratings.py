"""Blinded, paired SAMSum rankings. Run with python -m experiments.ratings."""
import argparse
import json
import random
from itertools import combinations
from pathlib import Path

import pandas as pd
from sklearn.metrics import cohen_kappa_score

from .study import default_run, digest, freeze, original, read, save_json, save_once

readers = ["reader_1", "reader_2"]
sources = ["A", "B", "human"]
columns = ["summary_1", "summary_2", "summary_3"]
ranks = ["rank_1", "rank_2", "rank_3"]


def sample(test):
    previous = read(original / "reader_1.csv").index
    if len(previous) != 30 or set(previous) != set(read(original / "reader_2.csv").index):
        raise ValueError("Check original sample IDs")
    eligible = test.index[~test.seen & ~test.index.isin(previous)].tolist()
    if len(eligible) != 745:
        raise ValueError("Unexpected reader population")
    return random.Random(42).sample(eligible, 30)


def template(test, ids, seed):
    rng = random.Random(seed)
    key = {item: rng.sample(sources, 3) for item in ids}
    sheet = test.loc[ids, ["dialogue"]].copy()
    for j, col in enumerate(columns):
        sheet[col] = [test.at[i, key[i][j]].lower() for i in ids]
    sheet[ranks] = ""
    return sheet, key


def intake(run=default_run, prepare=False):
    test = freeze(run)
    ids = sample(test)
    folder = run / "human"
    private = folder / "private"
    seeds = dict(zip(readers, [43, 44]))
    protocol = {
        "sample_ids": ids, "sample_seed": 42, "order_seeds": seeds,
        "population": "745 raw test IDs in file order excluding exact train/validation dialogue overlaps and the prior 30 IDs",
        "frozen_inputs": digest(run / "ab/freeze.json"),
    }
    new = prepare and not folder.exists()
    if new:
        folder.mkdir(mode=0o700)
        save_json(private / "sample.json", protocol)
    elif json.loads((private / "sample.json").read_text()) != protocol:
        raise ValueError("Sample or source mismatch")

    sheets, keys = {}, {}
    for reader in readers:
        expected, key = template(test, ids, seeds[reader])
        path = folder / reader / f"{reader}.csv"
        order_file = private / f"{reader}_order.json"
        if new:
            save_json(order_file, key)
            save_once(path, expected.to_csv(encoding="utf-8"))
        order = json.loads(order_file.read_text())
        if order != key or any(sorted(v) != sources for v in order.values()):
            raise ValueError(f"{reader} order key mismatch")
        sheet = pd.read_csv(path, dtype=str, keep_default_na=False).set_index("id", verify_integrity=True)
        if list(sheet.columns) != list(expected.columns) or set(sheet.index) != set(ids):
            raise ValueError(f"{reader} columns or IDs changed")
        sheet = sheet.loc[ids]
        for col in ["dialogue", *columns]:
            changed = sheet.index[sheet[col] != expected[col]]
            if len(changed):
                raise ValueError(f"{reader} {col} mismatch at ID {changed[0]}")
        sheets[reader], keys[reader] = sheet, order
    print("Verified 30 dialogues and all 180 displayed summaries against the frozen A/B run.")
    return test.loc[ids], sheets, keys


def preference(a, b):
    return "tie" if a == b else ("A" if a > b else "B")


def score(run=default_run):
    test, sheets, keys = intake(run)
    private = run / "human/private"
    comparison = pd.DataFrame(index=test.index)
    outcomes, returns, incomplete = [], {}, []
    for reader, sheet in sheets.items():
        path = run / "human" / reader / f"{reader}.csv"
        returns[reader] = digest(path)
        # Keep a versioned copy of each submitted form, including incomplete returns.
        if sheet[ranks].ne("").any().any():
            archive = private / "returns" / f"{reader}_{returns[reader]}.csv"
            save_once(archive, path.read_bytes().decode("utf-8"))
        for item, row in sheet.iterrows():
            values = row[ranks]
            if not values.isin(["", "1", "2", "3"]).all():
                raise ValueError(f"{reader} ID {item} requires integers 1 to 3")
            if values.eq("").any():
                incomplete.append((reader, item))
                continue
            for i, j in combinations(range(3), 2):
                if row[columns[i]] == row[columns[j]] and values.iloc[i] != values.iloc[j]:
                    raise ValueError(f"{reader} ID {item} requires equal ranks for identical texts")
    if incomplete:
        print(f"Human evaluation pending. {len(incomplete)} of 60 rows incomplete. No scores computed.")
        return

    for reader, sheet in sheets.items():
        decoded = pd.DataFrame.from_dict({
            item: dict(zip(keys[reader][item], row[ranks].astype(int)))
            for item, row in sheet.iterrows()
        }, orient="index")
        for a, b in [("A", "human"), ("B", "human"), ("A", "B")]:
            gap = decoded[b] - decoded[a]
            wins, ties, losses = int((gap > 0).sum()), int((gap == 0).sum()), int((gap < 0).sum())
            if wins + ties + losses != 30:
                raise ValueError("Incomplete comparison")
            outcomes.append(dict(reader=reader, pair=f"{a} vs {b}", wins=wins, ties=ties,
                                 losses=losses, win_or_tie=(wins + ties) / 30))
        comparison[reader] = [preference(-a, -b) for a, b in zip(decoded.A, decoded.B)]
    comparison["rougeL"] = [preference(round(float(a), 12), round(float(b), 12))
                            for a, b in zip(test.A_rougeL, test.B_rougeL)]
    agreement = []
    for a, b in combinations(comparison.columns, 2):
        x, y = comparison[a], comparison[b]
        kappa = cohen_kappa_score(x, y) if len(set(x) | set(y)) > 1 else "undefined"
        agreement.append(dict(pair=f"{a} vs {b}", agreement=(x == y).mean(), kappa=kappa))
    save_json(private / "scored_returns.json", returns)
    save_once(private / "preferences.csv", comparison.to_csv())
    for name, rows in [("outcomes", outcomes), ("agreement", agreement)]:
        table = pd.DataFrame(rows)
        save_once(run / "human" / f"{name}.csv", table.to_csv(index=False))
        print(table.round(4).to_string(index=False))
    different = comparison.nunique(axis=1) > 1
    if different.any():
        item = comparison.index[different][0]
        save_json(private / "review.json", {
            "id": item, "preferences": comparison.loc[item].to_dict(),
            **test.loc[item, ["dialogue", *sources, "A_rougeL", "B_rougeL"]].to_dict(),
        })
        print("Review the first disagreement privately in human/private/review.json.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["prepare", "check", "score"])
    parser.add_argument("--out", type=Path, default=default_run)
    args = parser.parse_args()
    if args.action == "score":
        score(args.out)
    else:
        intake(args.out, prepare=args.action == "prepare")
