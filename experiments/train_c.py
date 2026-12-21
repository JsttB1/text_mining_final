"""Train the speaker-change variant with the notebook's batch order and schedule."""
import random
from time import perf_counter

import pandas as pd
import torch
from transformers import get_linear_schedule_with_warmup

from run import batch_size, data, device, evaluate, new_model, out, padded, tokenize, tokenizer


def batches(epoch):
    rng = random.Random(42 + epoch)
    order = list(range(len(train)))
    rng.shuffle(order)
    order.sort(key=lambda i: (a_lengths[i] // 64, len(targets[i]) // 16))
    groups = [order[i:i + batch_size] for i in range(0, len(order), batch_size)]
    rng.shuffle(groups)
    return groups


def loss_for(indices):
    x = padded([inputs[i] for i in indices], 64)
    y = padded([targets[i] for i in indices], 16)
    logits = model(input_ids=x, attention_mask=x.ne(0), decoder_input_ids=y[:, :-1],
                   decoder_attention_mask=y[:, :-1].ne(0), use_cache=False).logits
    return torch.nn.functional.cross_entropy(logits.flatten(0, 1), y[:, 1:].flatten(), ignore_index=0)


if __name__ == "__main__":
    train, validation = data("train"), data("validation")
    a_lengths = list(map(len, tokenize(train.dialogue, "A")))
    inputs = tokenize(train.dialogue, "C")
    val_inputs = tokenize(validation.dialogue, "C")
    targets = tokenizer(list(train.summary), truncation=True, max_length=80)["input_ids"]
    model = new_model().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)
    epochs, patience = 12, 2
    steps = epochs * len(batches(0))
    schedule = get_linear_schedule_with_warmup(optimizer, steps // 10, steps)
    best, history = -1, []
    print(device, len(train), "train", len(validation), "validation")
    for epoch in range(1, epochs + 1):
        start = perf_counter()
        model.train()
        losses = []
        for indices in batches(epoch):
            optimizer.zero_grad(set_to_none=True)
            loss = loss_for(indices)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            schedule.step()
            losses.append(loss.item())
            if len(losses) % 400 == 0:
                print("C", epoch, len(losses), "batches", round(sum(losses) / len(losses), 4))
        frame, _ = evaluate(model, val_inputs, validation, 3)
        score = frame.rougeL.mean()
        if score > best:
            best, best_epoch = score, epoch
            torch.save(model.state_dict(), out / "best_C.pt")
            frame.to_csv(out / "validation_C.csv")
        history.append(dict(epoch=epoch, mean_batch_loss=sum(losses) / len(losses),
                            validation_rougeL=score, validation_mean_pred_words=frame.words.mean(),
                            seconds=round(perf_counter() - start)))
        pd.DataFrame(history).to_csv(out / "training_C.csv", index=False)
        print(f"C epoch {epoch} validation ROUGE-L {score:.5f} best epoch {best_epoch}")
        if epoch - best_epoch >= patience:
            break
