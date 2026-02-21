import os
import math
import json
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import config as cfg
from model import HinglishParser
from dataset import IntentSlotDataset


def get_lr(step, warmup, total, peak):
    if step < warmup:
        return peak * step / max(1, warmup)
    progress = (step - warmup) / max(1, total - warmup)
    return peak * 0.5 * (1.0 + math.cos(math.pi * progress))


def intent_acc(logits, labels, thresh=0.5):
    preds = (torch.sigmoid(logits) >= thresh).float()
    match = (preds == labels).all(dim=1).sum().item()
    return match


def run():
    os.makedirs(cfg.CKPT_DIR, exist_ok=True)

    sp_path = os.path.join(cfg.DATA_DIR, "tokenizer.model")
    train_ds = IntentSlotDataset(os.path.join(cfg.DATA_DIR, "train.json"), sp_path)
    val_ds = IntentSlotDataset(os.path.join(cfg.DATA_DIR, "val.json"), sp_path)

    train_dl = DataLoader(train_ds, batch_size=cfg.BS, shuffle=True, num_workers=0)
    val_dl = DataLoader(val_ds, batch_size=cfg.BS, shuffle=False, num_workers=0)

    model = HinglishParser(
        vocab_sz=cfg.VOCAB_SZ, n_intents=len(cfg.INTENTS), n_slots=len(cfg.SLOT_TAGS),
        d_model=cfg.D_MODEL, n_heads=cfg.N_HEADS, n_layers=cfg.N_LAYERS,
        d_ff=cfg.D_FF, max_len=cfg.MAX_LEN, pad_idx=cfg.PAD_IDX, drop=cfg.DROP,
    )
    n_params = sum(p.numel() for p in model.parameters())
    print(f"params: {n_params:,}")

    opt = torch.optim.AdamW(model.parameters(), lr=cfg.LR, weight_decay=0.01)
    total_steps = len(train_dl) * cfg.EPOCHS

    i_loss_fn = nn.BCEWithLogitsLoss()
    s_loss_fn = nn.CrossEntropyLoss(ignore_index=-100)

    best_val = float("inf")
    history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}

    for epoch in range(cfg.EPOCHS):
        model.train()
        ep_loss = 0
        i_correct = 0
        i_total = 0

        for step, (ids, mask, i_lbl, s_lbl) in enumerate(train_dl):
            gs = epoch * len(train_dl) + step
            lr = get_lr(gs, cfg.WARMUP, total_steps, cfg.LR)
            for pg in opt.param_groups:
                pg["lr"] = lr

            i_logits, s_logits = model(ids, mask)

            loss_i = i_loss_fn(i_logits, i_lbl)
            loss_s = s_loss_fn(s_logits.view(-1, len(cfg.SLOT_TAGS)), s_lbl.view(-1))
            loss = cfg.INTENT_WT * loss_i + cfg.SLOT_WT * loss_s

            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

            ep_loss += loss.item()
            i_correct += intent_acc(i_logits, i_lbl)
            i_total += i_lbl.size(0)

        t_loss = ep_loss / len(train_dl)
        t_acc = i_correct / i_total

        model.eval()
        v_loss = 0
        v_correct = 0
        v_total = 0
        with torch.no_grad():
            for ids, mask, i_lbl, s_lbl in val_dl:
                i_logits, s_logits = model(ids, mask)
                li = i_loss_fn(i_logits, i_lbl)
                ls = s_loss_fn(s_logits.view(-1, len(cfg.SLOT_TAGS)), s_lbl.view(-1))
                v_loss += (cfg.INTENT_WT * li + cfg.SLOT_WT * ls).item()
                v_correct += intent_acc(i_logits, i_lbl)
                v_total += i_lbl.size(0)

        v_loss /= len(val_dl)
        v_acc = v_correct / v_total

        history["train_loss"].append(t_loss)
        history["val_loss"].append(v_loss)
        history["train_acc"].append(t_acc)
        history["val_acc"].append(v_acc)

        marker = ""
        if v_loss < best_val:
            best_val = v_loss
            torch.save(model.state_dict(), os.path.join(cfg.CKPT_DIR, "best.pt"))
            marker = " *"

        print(f"[{epoch+1:02d}/{cfg.EPOCHS}] "
              f"t_loss={t_loss:.4f} t_acc={t_acc:.3f} | "
              f"v_loss={v_loss:.4f} v_acc={v_acc:.3f}{marker}")

    print(f"\nbest val loss: {best_val:.4f}")

    with open(os.path.join(cfg.CKPT_DIR, "history.json"), "w") as f:
        json.dump(history, f)

    plot_curves(history)


def plot_curves(hist):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))

    ax1.plot(hist["train_loss"], label="train")
    ax1.plot(hist["val_loss"], label="val")
    ax1.set_xlabel("epoch")
    ax1.set_ylabel("loss")
    ax1.legend()
    ax1.set_title("Loss")

    ax2.plot(hist["train_acc"], label="train")
    ax2.plot(hist["val_acc"], label="val")
    ax2.set_xlabel("epoch")
    ax2.set_ylabel("intent acc")
    ax2.legend()
    ax2.set_title("Intent Accuracy")

    plt.tight_layout()
    plt.savefig("training_curves.png", dpi=150)
    print("saved training_curves.png")


if __name__ == "__main__":
    run()
