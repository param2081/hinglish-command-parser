import json
import os
from collections import Counter
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import config as cfg


def load_split(name):
    with open(os.path.join(cfg.DATA_DIR, f"{name}.json")) as f:
        return json.load(f)


def run():
    train = load_split("train")
    val = load_split("val")
    test = load_split("test")
    all_data = train + val + test

    print(f"total: {len(all_data)} (train={len(train)}, val={len(val)}, test={len(test)})")

    single = [ex for ex in all_data if len(ex["intents"]) == 1]
    multi = [ex for ex in all_data if len(ex["intents"]) > 1]
    print(f"single-intent: {len(single)}, multi-intent: {len(multi)}")

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    intent_counts = Counter()
    for ex in all_data:
        for it in ex["intents"]:
            intent_counts[it] += 1

    names = [n.replace("_", "\n") for n in cfg.INTENTS]
    counts = [intent_counts[i] for i in cfg.INTENTS]
    colors = plt.cm.Set2(np.linspace(0, 1, len(cfg.INTENTS)))
    axes[0, 0].bar(names, counts, color=colors)
    axes[0, 0].set_title("Intent Distribution")
    axes[0, 0].set_ylabel("count")
    axes[0, 0].tick_params(axis='x', labelsize=7)

    lengths = [len(ex["tokens"]) for ex in all_data]
    axes[0, 1].hist(lengths, bins=range(1, max(lengths) + 2), color="#5B9BD5", edgecolor="white")
    axes[0, 1].set_title("Sentence Length Distribution")
    axes[0, 1].set_xlabel("tokens")
    axes[0, 1].set_ylabel("count")
    axes[0, 1].axvline(np.mean(lengths), color="red", linestyle="--", label=f"mean={np.mean(lengths):.1f}")
    axes[0, 1].legend()

    slot_counts = Counter()
    for ex in all_data:
        for t in ex["slots"]:
            if t != "O":
                slot_counts[t.split("-")[1]] += 1

    slot_names = list(slot_counts.keys())
    slot_vals = [slot_counts[s] for s in slot_names]
    axes[1, 0].barh(slot_names, slot_vals, color="#ED7D31")
    axes[1, 0].set_title("Slot Type Frequency")
    axes[1, 0].set_xlabel("count")

    intent_slot_matrix = np.zeros((len(cfg.INTENTS), len(slot_names)))
    for ex in all_data:
        ex_slots = {t.split("-")[1] for t in ex["slots"] if t != "O"}
        for it in ex["intents"]:
            ii = cfg.INTENT2IDX[it]
            for s in ex_slots:
                si = slot_names.index(s)
                intent_slot_matrix[ii, si] += 1

    im = axes[1, 1].imshow(intent_slot_matrix, cmap="YlOrRd", aspect="auto")
    axes[1, 1].set_xticks(range(len(slot_names)))
    axes[1, 1].set_xticklabels(slot_names, fontsize=8)
    axes[1, 1].set_yticks(range(len(cfg.INTENTS)))
    axes[1, 1].set_yticklabels([n.replace("_", "\n") for n in cfg.INTENTS], fontsize=7)
    axes[1, 1].set_title("Intent-Slot Co-occurrence")
    plt.colorbar(im, ax=axes[1, 1], fraction=0.046)

    for i in range(len(cfg.INTENTS)):
        for j in range(len(slot_names)):
            v = int(intent_slot_matrix[i, j])
            if v > 0:
                axes[1, 1].text(j, i, str(v), ha="center", va="center", fontsize=7)

    plt.tight_layout()
    plt.savefig("data_analysis.png", dpi=150)
    print("saved data_analysis.png")

    print(f"\nlength stats: mean={np.mean(lengths):.1f}, median={np.median(lengths):.0f}, "
          f"min={min(lengths)}, max={max(lengths)}")

    has_typo = sum(1 for ex in all_data
                   if any(c.isalpha() and c not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ "
                          for c in ex["text"]))
    lower_count = sum(1 for ex in all_data if ex["text"] == ex["text"].lower())
    print(f"fully lowercase: {lower_count}/{len(all_data)} ({lower_count/len(all_data):.0%})")

    vocab = set()
    for ex in all_data:
        for t in ex["tokens"]:
            vocab.add(t.lower())
    print(f"unique words: {len(vocab)}")


if __name__ == "__main__":
    run()
