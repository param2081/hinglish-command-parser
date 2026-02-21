import os
import math
import json
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

import config as cfg
from dataset import IntentSlotDataset


class BiLSTMParser(nn.Module):
    def __init__(self, vocab_sz, n_intents, n_slots, emb_dim=128,
                 hidden=128, n_layers=2, pad_idx=0, drop=0.2):
        super().__init__()
        self.emb = nn.Embedding(vocab_sz, emb_dim, padding_idx=pad_idx)
        self.lstm = nn.LSTM(
            emb_dim, hidden, num_layers=n_layers,
            batch_first=True, bidirectional=True, dropout=drop if n_layers > 1 else 0,
        )
        self.drop = nn.Dropout(drop)
        self.intent_fc = nn.Sequential(
            nn.Linear(hidden * 2, hidden),
            nn.ReLU(),
            nn.Dropout(drop),
            nn.Linear(hidden, n_intents),
        )
        self.slot_fc = nn.Linear(hidden * 2, n_slots)

    def forward(self, input_ids, mask=None):
        x = self.drop(self.emb(input_ids))
        out, _ = self.lstm(x)

        if mask is not None:
            m = mask.unsqueeze(-1).float()
            pooled = (out * m).sum(1) / m.sum(1).clamp(min=1e-9)
        else:
            pooled = out.mean(dim=1)

        return self.intent_fc(pooled), self.slot_fc(out)


def intent_acc(logits, labels, thresh=0.5):
    preds = (torch.sigmoid(logits) >= thresh).float()
    return (preds == labels).all(dim=1).sum().item()


def train_baseline():
    sp_path = os.path.join(cfg.DATA_DIR, "tokenizer.model")
    train_ds = IntentSlotDataset(os.path.join(cfg.DATA_DIR, "train.json"), sp_path)
    val_ds = IntentSlotDataset(os.path.join(cfg.DATA_DIR, "val.json"), sp_path)
    test_ds = IntentSlotDataset(os.path.join(cfg.DATA_DIR, "test.json"), sp_path)

    train_dl = DataLoader(train_ds, batch_size=cfg.BS, shuffle=True)
    val_dl = DataLoader(val_ds, batch_size=cfg.BS, shuffle=False)
    test_dl = DataLoader(test_ds, batch_size=cfg.BS, shuffle=False)

    model = BiLSTMParser(
        vocab_sz=cfg.VOCAB_SZ, n_intents=len(cfg.INTENTS),
        n_slots=len(cfg.SLOT_TAGS), pad_idx=cfg.PAD_IDX,
    )
    n_params = sum(p.numel() for p in model.parameters())
    print(f"BiLSTM params: {n_params:,}")

    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    i_loss_fn = nn.BCEWithLogitsLoss()
    s_loss_fn = nn.CrossEntropyLoss(ignore_index=-100)

    epochs = 40
    best_val = float("inf")
    best_state = None

    for epoch in range(epochs):
        model.train()
        ep_loss = 0
        correct = 0
        total = 0

        for ids, mask, i_lbl, s_lbl in train_dl:
            i_logits, s_logits = model(ids, mask)
            loss = i_loss_fn(i_logits, i_lbl) + 0.5 * s_loss_fn(
                s_logits.view(-1, len(cfg.SLOT_TAGS)), s_lbl.view(-1))

            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

            ep_loss += loss.item()
            correct += intent_acc(i_logits, i_lbl)
            total += i_lbl.size(0)

        model.eval()
        v_loss = 0
        v_correct = 0
        v_total = 0
        with torch.no_grad():
            for ids, mask, i_lbl, s_lbl in val_dl:
                i_logits, s_logits = model(ids, mask)
                loss = i_loss_fn(i_logits, i_lbl) + 0.5 * s_loss_fn(
                    s_logits.view(-1, len(cfg.SLOT_TAGS)), s_lbl.view(-1))
                v_loss += loss.item()
                v_correct += intent_acc(i_logits, i_lbl)
                v_total += i_lbl.size(0)

        v_loss /= len(val_dl)
        v_acc = v_correct / v_total
        t_acc = correct / total

        tag = ""
        if v_loss < best_val:
            best_val = v_loss
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
            tag = " *"

        if (epoch + 1) % 10 == 0 or epoch == 0:
            print(f"[{epoch+1:02d}/{epochs}] t_acc={t_acc:.3f} v_acc={v_acc:.3f} v_loss={v_loss:.4f}{tag}")

    model.load_state_dict(best_state)
    model.eval()

    test_correct = 0
    test_total = 0
    with torch.no_grad():
        for ids, mask, i_lbl, s_lbl in test_dl:
            i_logits, _ = model(ids, mask)
            test_correct += intent_acc(i_logits, i_lbl)
            test_total += i_lbl.size(0)

    bilstm_acc = test_correct / test_total
    bilstm_params = n_params

    print(f"\nBiLSTM test accuracy: {bilstm_acc:.3f}")
    print(f"BiLSTM params: {bilstm_params:,}")

    return bilstm_acc, bilstm_params


def load_transformer_results():
    from model import HinglishParser
    model = HinglishParser(
        vocab_sz=cfg.VOCAB_SZ, n_intents=len(cfg.INTENTS), n_slots=len(cfg.SLOT_TAGS),
        d_model=cfg.D_MODEL, n_heads=cfg.N_HEADS, n_layers=cfg.N_LAYERS,
        d_ff=cfg.D_FF, max_len=cfg.MAX_LEN, pad_idx=cfg.PAD_IDX, drop=0.0,
    )
    state = torch.load(os.path.join(cfg.CKPT_DIR, "best.pt"), map_location="cpu", weights_only=True)
    model.load_state_dict(state)
    model.eval()

    sp_path = os.path.join(cfg.DATA_DIR, "tokenizer.model")
    test_ds = IntentSlotDataset(os.path.join(cfg.DATA_DIR, "test.json"), sp_path)
    test_dl = DataLoader(test_ds, batch_size=cfg.BS, shuffle=False)

    correct = 0
    total = 0
    with torch.no_grad():
        for ids, mask, i_lbl, s_lbl in test_dl:
            i_logits, _ = model(ids, mask)
            correct += intent_acc(i_logits, i_lbl)
            total += i_lbl.size(0)

    tf_acc = correct / total
    tf_params = sum(p.numel() for p in model.parameters())
    return tf_acc, tf_params


def compare():
    print("=" * 50)
    print("BASELINE COMPARISON: BiLSTM vs Transformer")
    print("=" * 50)

    print("\n--- Training BiLSTM baseline ---")
    bi_acc, bi_params = train_baseline()

    print("\n--- Loading Transformer results ---")
    tf_acc, tf_params = load_transformer_results()
    print(f"Transformer test accuracy: {tf_acc:.3f}")
    print(f"Transformer params: {tf_params:,}")

    print(f"\n{'='*50}")
    print(f"{'Model':<20} {'Params':>12} {'Test Acc':>10}")
    print(f"{'-'*50}")
    print(f"{'BiLSTM':<20} {bi_params:>12,} {bi_acc:>10.3f}")
    print(f"{'Transformer':<20} {tf_params:>12,} {tf_acc:>10.3f}")
    print(f"{'='*50}")

    diff = tf_acc - bi_acc
    if diff > 0:
        print(f"\nTransformer wins by {diff:.1%} accuracy")
        print("-> self-attention handles flexible Hinglish word order better")
    elif diff < 0:
        print(f"\nBiLSTM wins by {-diff:.1%} accuracy")
    else:
        print("\nBoth models perform equally")

    print(f"Transformer has {tf_params - bi_params:,} more parameters ({tf_params/bi_params:.1f}x)")


if __name__ == "__main__":
    compare()
