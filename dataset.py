import json
import torch
from torch.utils.data import Dataset
import sentencepiece as spm
import config as cfg


class IntentSlotDataset(Dataset):
    def __init__(self, json_path, sp_path):
        with open(json_path) as f:
            self.data = json.load(f)
        self.sp = spm.SentencePieceProcessor()
        self.sp.load(sp_path)

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        ex = self.data[idx]
        ids, aligned = self._tokenize(ex["tokens"], ex["slots"])

        if len(ids) > cfg.MAX_LEN:
            ids = ids[:cfg.MAX_LEN]
            aligned = aligned[:cfg.MAX_LEN]

        seq_len = len(ids)
        pad_n = cfg.MAX_LEN - seq_len

        ids = ids + [cfg.PAD_IDX] * pad_n
        mask = [1] * seq_len + [0] * pad_n
        slot_ids = [cfg.SLOT2IDX.get(t, 0) for t in aligned] + [-100] * pad_n

        intent_vec = [0.0] * len(cfg.INTENTS)
        for it in ex["intents"]:
            intent_vec[cfg.INTENT2IDX[it]] = 1.0

        return (
            torch.tensor(ids, dtype=torch.long),
            torch.tensor(mask, dtype=torch.long),
            torch.tensor(intent_vec, dtype=torch.float),
            torch.tensor(slot_ids, dtype=torch.long),
        )

    def _tokenize(self, words, tags):
        all_ids = []
        all_tags = []
        for w, t in zip(words, tags):
            pieces = self.sp.encode(w.lower(), out_type=int)
            if not pieces:
                pieces = [self.sp.unk_id()]
            all_ids.extend(pieces)
            # first subword gets the BIO tag, rest get continuation
            all_tags.append(t)
            for _ in pieces[1:]:
                if t.startswith("B-"):
                    all_tags.append(t.replace("B-", "I-"))
                else:
                    all_tags.append(t)
        return all_ids, all_tags
