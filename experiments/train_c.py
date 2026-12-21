import argparse
import random
from pathlib import Path
from time import perf_counter
import pandas as pd
import torch
from transformers import get_linear_schedule_with_warmup
from run import batch_size, device, evaluate, new_model, padded, tokenize, tokenizer
from study import data, default_run, digest, metadata, model_dir, pinned, raw, save_json

def batches(epoch):
    rng = random.Random(42 + epoch)

    # shuffle examples and group similar
    order = list(range(len(train)))
    rng.shuffle(order)
    order.sort(
        key=lambda i: (
            input_lengths[i] // 64,
            len(targets[i]) // 16,
        )
    )

    groups = [
        order[i:i + batch_size]
        for i in range(0, len(order), batch_size)
    ]

    rng.shuffle(groups)
    return groups


def loss_for(indices):
    """Calculate the token-level cross-entropy loss for one batch."""
    x = padded([inputs[i] for i in indices], 64)
    y = padded([targets[i] for i in indices], 16)

    logits = model(
        input_ids=x,
        attention_mask=x.ne(0),
        decoder_input_ids=y[:, :-1],
        decoder_attention_mask=y[:, :-1].ne(0),
        use_cache=False,
    ).logits

    return torch.nn.functional.cross_entropy(
        logits.flatten(0, 1),
        y[:, 1:].flatten(),
        ignore_index=0,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=default_run, help="Root of a separate run")
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    out = args.out / "model_c"
    if not args.check_only and out.exists():
        raise FileExistsError(f"Preserving {out}. Choose a new --out for another training run.")

    # Load training and validation data
    train = data("train")
    validation = data("validation")

    # prepare model inputs and target token IDs
    input_lengths = list(map(len, tokenize(train.dialogue, "A")))
    inputs = tokenize(train.dialogue, "C")
    val_inputs = tokenize(validation.dialogue, "C")

    targets = tokenizer(list(train.summary), truncation=True, max_length=80)["input_ids"]

    # Initialize the model and optimizer
    model = new_model().to(device)
    model.eval()
    first, _ = evaluate(model, val_inputs[:16], validation.iloc[:16], 3)
    second, _ = evaluate(model, val_inputs[:16], validation.iloc[:16], 3)
    pd.testing.assert_frame_equal(first, second, check_exact=True)
    model.train()
    if not model.training:
        raise RuntimeError("Training mode did not resume")
    print("Preflight passed: two identical validation batches, training mode restored")
    if args.check_only:
        raise SystemExit(0)

    out.mkdir(parents=True, exist_ok=False)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)

    epochs = 12
    patience = 2

    # lr schedule
    steps = epochs * len(batches(0))
    schedule = get_linear_schedule_with_warmup(
        optimizer,
        steps // 10,
        steps,
    )

    info = metadata(torch.cuda.get_device_name() if device == "cuda" else device,
                    ["run.py", "train_c.py"])
    info.update(epochs=epochs, patience=patience, optimizer="AdamW", lr=3e-4,
                warmup_steps=steps // 10, total_steps=steps, schedule="linear",
                separator="speaker change", batch_seed="42 + epoch", cuda=torch.version.cuda,
                inputs={str(p): h for p, h in pinned.items() if p.parent in (raw, model_dir)})
    save_json(out / "run.json", info)

    best_score = -1
    best_epoch = 0
    history = []

    print(device, len(train), "train", len(validation), "validation")

    for epoch in range(1, epochs + 1):
        start = perf_counter()
        model.train()
        if not model.training:
            raise RuntimeError("Expected training mode at epoch start")
        losses = []

        # train on each batch
        for indices in batches(epoch):
            optimizer.zero_grad(set_to_none=True)

            loss = loss_for(indices)
            loss.backward()

            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                1.0,
                error_if_nonfinite=True,
            )

            optimizer.step()
            schedule.step()
            losses.append(loss.item())

            if len(losses) % 400 == 0:
                mean_loss = sum(losses) / len(losses)
                print("C", epoch, len(losses), "batches", round(mean_loss, 4))

        model.eval()
        frame, _ = evaluate(model, val_inputs, validation, 3)
        score = frame.rougeL.mean()

        # save the checkpoint on ROUGE-L improvement
        if score > best_score:
            best_score = score
            best_epoch = epoch

            torch.save(model.state_dict(), out / "best_C.pt")
            frame.to_csv(out / "validation_C.csv")

        history.append({
            "epoch": epoch,
            "mean_batch_loss": sum(losses) / len(losses),
            "validation_rougeL": score,
            "validation_mean_pred_words": frame.words.mean(),
            "seconds": round(perf_counter() - start),
        })

        pd.DataFrame(history).to_csv(
            out / "training_C.csv",
            index=False,
        )

        print(f"C epoch {epoch} validation ROUGE-L")
        print(f"{score:.5f} best epoch {best_epoch}")

        # early stopping
        if epoch - best_epoch >= patience:
            break

    files = ["training_C.csv", "best_C.pt", "validation_C.csv", "run.json"]
    save_json(out / "selection.json", {
        "epoch": best_epoch, "validation_rougeL": float(best_score),
        "files": {name: digest(out / name) for name in files},
    })
