import os
import json
import torch
import numpy as np
import sentencepiece as spm
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import config as cfg
from model import HinglishParser
from dataset import IntentSlotDataset
from torch.utils.data import DataLoader


def load_model():
    model = HinglishParser(
        vocab_sz=cfg.VOCAB_SZ, n_intents=len(cfg.INTENTS), n_slots=len(cfg.SLOT_TAGS),
        d_model=cfg.D_MODEL, n_heads=cfg.N_HEADS, n_layers=cfg.N_LAYERS,
        d_ff=cfg.D_FF, max_len=cfg.MAX_LEN, pad_idx=cfg.PAD_IDX, drop=0.0,
    )
    state = torch.load(os.path.join(cfg.CKPT_DIR, "best.pt"), map_location="cpu", weights_only=True)
    model.load_state_dict(state)
    model.eval()
    return model


def extract_entities(tags):
    entities = []
    current = None
    start = -1
    for i, t in enumerate(tags):
        if t.startswith("B-"):
            if current:
                entities.append((current, start, i))
            current = t[2:]
            start = i
        elif t.startswith("I-") and current == t[2:]:
            continue
        else:
            if current:
                entities.append((current, start, i))
            current = None
    if current:
        entities.append((current, start, len(tags)))
    return set(entities)


def slot_f1(pred_tags_list, gold_tags_list):
    tp, fp, fn = 0, 0, 0
    for pred_tags, gold_tags in zip(pred_tags_list, gold_tags_list):
        pred_ents = extract_entities(pred_tags)
        gold_ents = extract_entities(gold_tags)
        tp += len(pred_ents & gold_ents)
        fp += len(pred_ents - gold_ents)
        fn += len(gold_ents - pred_ents)

    prec = tp / (tp + fp) if (tp + fp) > 0 else 0
    rec = tp / (tp + fn) if (tp + fn) > 0 else 0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0
    return prec, rec, f1


def evaluate():
    model = load_model()
    sp_path = os.path.join(cfg.DATA_DIR, "tokenizer.model")
    test_ds = IntentSlotDataset(os.path.join(cfg.DATA_DIR, "test.json"), sp_path)
    test_dl = DataLoader(test_ds, batch_size=cfg.BS, shuffle=False)

    with open(os.path.join(cfg.DATA_DIR, "test.json")) as f:
        test_raw = json.load(f)

    all_i_preds = []
    all_i_labels = []
    all_s_preds = []
    all_s_labels = []

    with torch.no_grad():
        for ids, mask, i_lbl, s_lbl in test_dl:
            i_logits, s_logits = model(ids, mask)
            i_probs = torch.sigmoid(i_logits)
            i_pred = (i_probs >= cfg.INTENT_THRESH).float()

            for j in range(i_pred.size(0)):
                if i_pred[j].sum() == 0:
                    i_pred[j, i_probs[j].argmax()] = 1.0

            all_i_preds.append(i_pred)
            all_i_labels.append(i_lbl)

            s_pred = s_logits.argmax(-1)
            for j in range(s_pred.size(0)):
                length = mask[j].sum().item()
                pred_tags = [cfg.IDX2SLOT.get(s_pred[j, k].item(), "O") for k in range(length)]
                gold_tags = [cfg.IDX2SLOT.get(s_lbl[j, k].item(), "O") for k in range(length) if s_lbl[j, k].item() != -100]
                min_len = min(len(pred_tags), len(gold_tags))
                all_s_preds.append(pred_tags[:min_len])
                all_s_labels.append(gold_tags[:min_len])

    i_preds = torch.cat(all_i_preds, dim=0).numpy()
    i_labels = torch.cat(all_i_labels, dim=0).numpy()

    exact_match = (i_preds == i_labels).all(axis=1).mean()
    print(f"intent exact match: {exact_match:.3f}")

    print("\nper-intent metrics:")
    print(f"{'intent':<25} {'prec':>6} {'rec':>6} {'f1':>6} {'support':>8}")
    print("-" * 55)
    for idx, name in enumerate(cfg.INTENTS):
        tp = ((i_preds[:, idx] == 1) & (i_labels[:, idx] == 1)).sum()
        fp = ((i_preds[:, idx] == 1) & (i_labels[:, idx] == 0)).sum()
        fn = ((i_preds[:, idx] == 0) & (i_labels[:, idx] == 1)).sum()
        p = tp / (tp + fp) if (tp + fp) > 0 else 0
        r = tp / (tp + fn) if (tp + fn) > 0 else 0
        f = 2 * p * r / (p + r) if (p + r) > 0 else 0
        sup = int(i_labels[:, idx].sum())
        print(f"{name:<25} {p:>6.3f} {r:>6.3f} {f:>6.3f} {sup:>8}")

    prec, rec, f1 = slot_f1(all_s_preds, all_s_labels)
    print(f"\nslot entity-level F1: {f1:.3f} (prec={prec:.3f}, rec={rec:.3f})")

    plot_confusion(i_preds, i_labels)


def plot_confusion(preds, labels):
    n = len(cfg.INTENTS)
    matrix = np.zeros((n, n), dtype=int)

    for i in range(len(preds)):
        gold = set(np.where(labels[i] == 1)[0])
        pred = set(np.where(preds[i] == 1)[0])
        for g in gold:
            if g in pred:
                matrix[g, g] += 1
            else:
                for p in pred:
                    matrix[g, p] += 1

    fig, ax = plt.subplots(figsize=(9, 7))
    im = ax.imshow(matrix, cmap="Blues")

    short_names = [n.replace("_", "\n") for n in cfg.INTENTS]
    ax.set_xticks(range(n))
    ax.set_yticks(range(n))
    ax.set_xticklabels(short_names, fontsize=8, rotation=45, ha="right")
    ax.set_yticklabels(short_names, fontsize=8)

    for i in range(n):
        for j in range(n):
            if matrix[i, j] > 0:
                ax.text(j, i, str(matrix[i, j]), ha="center", va="center", fontsize=9)

    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title("Intent Confusion Matrix")
    plt.colorbar(im, fraction=0.046)
    plt.tight_layout()
    plt.savefig("confusion_matrix.png", dpi=150)
    print("\nsaved confusion_matrix.png")


if __name__ == "__main__":
    evaluate()
