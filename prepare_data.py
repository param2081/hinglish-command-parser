import json
import random
import os
import sentencepiece as spm
import config as cfg

random.seed(42)


def split_data(path, train_frac=0.8, val_frac=0.1):
    with open(path) as f:
        data = json.load(f)
    random.shuffle(data)
    n = len(data)
    t = int(n * train_frac)
    v = int(n * val_frac)
    return data[:t], data[t:t + v], data[t + v:]


def train_tokenizer(texts, prefix, vocab_sz):
    corpus_path = prefix + "_corpus.txt"
    with open(corpus_path, "w") as f:
        for t in texts:
            f.write(t.lower() + "\n")

    spm.SentencePieceTrainer.train(
        input=corpus_path,
        model_prefix=prefix,
        vocab_size=vocab_sz,
        model_type="bpe",
        pad_id=0,
        unk_id=1,
        bos_id=2,
        eos_id=3,
        character_coverage=0.9995,
        num_threads=4,
        max_sentence_length=4096,
    )
    os.remove(corpus_path)


if __name__ == "__main__":
    src = os.path.join(cfg.DATA_DIR, "generated.json")
    if not os.path.exists(src):
        print(f"run generate_data.py first")
        exit(1)

    train_data, val_data, test_data = split_data(src)

    for name, split in [("train", train_data), ("val", val_data), ("test", test_data)]:
        p = os.path.join(cfg.DATA_DIR, f"{name}.json")
        with open(p, "w") as f:
            json.dump(split, f, ensure_ascii=False)
        print(f"{name}: {len(split)} samples")

    texts = [ex["text"] for ex in train_data]
    prefix = os.path.join(cfg.DATA_DIR, "tokenizer")
    train_tokenizer(texts, prefix, cfg.VOCAB_SZ)
    print(f"tokenizer saved to {prefix}.model")
