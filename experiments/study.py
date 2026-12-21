"""Inputs shared by the checkpoint runs and the notebook. Run from the repository root."""
import hashlib
import json
import platform
import subprocess
from importlib.metadata import version
from pathlib import Path

import pandas as pd

raw = Path("data/raw/6b929ff10edec703164e3ddb2e94aae058c9ab5f")
original = Path("outputs/exp_sep_e6")
results_dir = Path("experiments/results")
default_run = results_dir / "corrected_v1"
model_dir = Path("models/bert-mini")
sizes = {"train": 14731, "validation": 818, "test": 819}
# Reference fingerprints from the acde4d4 study and the verified checkpoint replay.
pinned = {
    raw / "train.csv": "8e1c74de2bd749e62b0bf218b2f0c9f5d25b8ecec605327065c2abe3c458f040",
    raw / "validation.csv": "f0a4cdcf1805340829a5a5d48677d8c07921f622766a47cef67916cd4f8acf9b",
    raw / "test.csv": "0c1da58c77766d5eefaf89ee6c48133481df0730d706bcf826d01efd274d5e13",
    model_dir / "config.json": "61716a972c73e9cc1d6f1165e27e577c1f4012a3cc480e431f427a78d5071ece",
    model_dir / "vocab.txt": "07eced375cec144d27c900241f3e339478dec958f92fddbc551f295c992038a3",
    model_dir / "pytorch_model.bin": "01671831dfec6818302153919efbfd6ee4ad91dd9fba7f3649bdd6cb7b0f16e4",
    original / "best_A.pt": "25fbcba44f7701f5ccf1198ce197828b4a39a606a290ecb277b8b2ad4f9cb142",
    original / "best_B.pt": "0c176037091acfbe06c872e2604726f516006026b33a365c741a36884951f6d2",
    original / "training_A.csv": "47a7bcf2a24c29113c33030a60d0bb1a6df43c98a0c07a72ef63066fab2f59cf",
    original / "training_B.csv": "9ba6982da779b10660e03a7c2b6b071ec73b4bcc4156f64a28ee08bfee8dba25",
}
text_hash = {
    "A": "a41664a2d6af0793132f8c06f4ef7af0fe4bb668d979a7275b0ab4fba0817233",
    "B": "66389083996e403432680f3305b45ed9721fa7d82b6ff24f7be4c9cdcddd4387",
}
decoding = dict(min_new_tokens=3, max_new_tokens=79, num_beams=1,
                do_sample=False, no_repeat_ngram_size=3)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check_files(paths):
    for path in paths:
        if digest(path) != pinned[path]:
            raise ValueError(f"Unexpected study input: {path}")


def read(path):
    frame = pd.read_csv(path, dtype={"id": str}, keep_default_na=False)
    if frame.id.eq("").any():
        raise ValueError(f"Empty ID in {path}")
    return frame.set_index("id", verify_integrity=True)


def data(split):
    path = raw / f"{split}.csv"
    check_files([path])
    frame = read(path)
    if len(frame) != sizes[split] or frame[["dialogue", "summary"]].eq("").any().any():
        raise ValueError(f"Incomplete {split} split")
    return frame


def metadata(device, scripts):
    commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True)
    return {
        "base_commit": commit.stdout.strip() or Path("source_commit.txt").read_text().strip(),
        "scripts": {s: digest(Path("experiments") / s) for s in ["study.py", *scripts]},
        "python": platform.python_version(), "device": device,
        "packages": {k: version(k) for k in ["torch", "transformers", "rouge-score", "numpy", "pandas", "scikit-learn"]},
        "seed": 42, "limits": [512, 80], "batch_size": 16, "decoding": decoding,
    }


def save_once(path, text):
    """Allow identical reruns, never replace an existing artifact."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.read_bytes() != text.encode():
            raise FileExistsError(f"Conflicting {path}. Preserve it and choose a new run directory.")
    else:
        with path.open("x", encoding="utf-8", newline="") as f:
            f.write(text)


def save_json(path, obj):
    save_once(path, json.dumps(obj, indent=2, sort_keys=True) + "\n")


def validate_ab(run, frame, ids):
    if not frame.index.is_unique or set(frame.index) != set(ids) or frame.prediction.str.strip().eq("").any():
        raise ValueError(f"Invalid test IDs or missing text for {run}")
    texts = json.dumps(frame.prediction.to_dict(), sort_keys=True).encode()
    if hashlib.sha256(texts).hexdigest() != text_hash[run]:
        raise ValueError(f"{run} differs from the verified checkpoint replay")
    if not frame.minimum.eq(3).all() or round(frame.rougeL.mean(), 5) != {"A": .31544, "B": .31244}[run]:
        raise ValueError(f"Unexpected decoding or ROUGE-L for {run}")


def freeze(run=default_run):
    """Import the verified replay once. Never mix older caches or two partial runs."""
    check_files(p for p in pinned if p.parent == original)
    test = data("test")
    prior = set(data("train").dialogue) | set(data("validation").dialogue)
    test["seen"] = test.dialogue.isin(prior)
    target = run / "ab"
    if not target.exists():
        sources = [results_dir / f"test_{m}.csv" for m in "AB"]
        if not all(p.is_file() for p in sources):
            raise FileNotFoundError(f"Run python experiments/run.py ab --out {run} first")
        for m, path in zip("AB", sources):
            validate_ab(m, read(path), test.index)
        target.mkdir(parents=True, exist_ok=False)
        for path in sources:
            with (target / path.name).open("xb") as f:
                f.write(path.read_bytes())
    # Recheck scores against the raw references before admitting a new cache.
    manifest = target / "freeze.json"
    files = {str(p): h for p, h in pinned.items() if p.parent in (original, raw)}
    for m in "AB":
        path = target / f"test_{m}.csv"
        frame = read(path)
        validate_ab(m, frame, test.index)
        frame = frame.loc[test.index]
        test[m] = frame.prediction
        for metric in ["rouge1", "rouge2", "rougeL"]:
            test[f"{m}_{metric}"] = frame[metric]
        files[path.name] = digest(path)
    if manifest.exists():
        saved = json.loads(manifest.read_text())
        if saved["files"] != files or saved["decoding"] != decoding:
            raise ValueError("Frozen sources changed. Use a separate run directory.")
    else:
        from rouge_score.rouge_scorer import RougeScorer
        scorer = RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True)
        for m in "AB":
            for item, row in test.iterrows():
                for metric, score in scorer.score(row.summary, row[m]).items():
                    if not abs(score.fmeasure - row[f"{m}_{metric}"]) < 1e-12:
                        raise ValueError(f"{m} score mismatch for {item}")
        save_json(manifest, dict(metadata("CPU verification", []), files=files))
    return test.rename(columns={"summary": "human"})
