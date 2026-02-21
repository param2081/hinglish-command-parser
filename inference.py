import os
import sys
import json
import torch
import sentencepiece as spm
import config as cfg
from model import HinglishParser


class Parser:
    def __init__(self, ckpt_path=None, sp_path=None):
        if ckpt_path is None:
            ckpt_path = os.path.join(cfg.CKPT_DIR, "best.pt")
        if sp_path is None:
            sp_path = os.path.join(cfg.DATA_DIR, "tokenizer.model")

        self.sp = spm.SentencePieceProcessor()
        self.sp.load(sp_path)

        self.model = HinglishParser(
            vocab_sz=cfg.VOCAB_SZ, n_intents=len(cfg.INTENTS), n_slots=len(cfg.SLOT_TAGS),
            d_model=cfg.D_MODEL, n_heads=cfg.N_HEADS, n_layers=cfg.N_LAYERS,
            d_ff=cfg.D_FF, max_len=cfg.MAX_LEN, pad_idx=cfg.PAD_IDX, drop=0.0,
        )
        state = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        self.model.load_state_dict(state)
        self.model.eval()

    def parse(self, text, thresh=None):
        if thresh is None:
            thresh = cfg.INTENT_THRESH

        words = text.strip().split()
        ids, word_map = self._encode(words)

        pad_n = cfg.MAX_LEN - len(ids)
        input_ids = ids + [cfg.PAD_IDX] * pad_n
        mask = [1] * len(ids) + [0] * pad_n

        t_ids = torch.tensor([input_ids], dtype=torch.long)
        t_mask = torch.tensor([mask], dtype=torch.long)

        with torch.no_grad():
            i_logits, s_logits = self.model(t_ids, t_mask)

        probs = torch.sigmoid(i_logits[0])
        intents = []
        for idx, p in enumerate(probs.tolist()):
            if p >= thresh:
                intents.append({"intent": cfg.IDX2INTENT[idx], "confidence": round(p, 3)})

        # TODO: add OOD detection here — if entropy is high, return "unknown"
        if not intents:
            best = probs.argmax().item()
            intents = [{"intent": cfg.IDX2INTENT[best], "confidence": round(probs[best].item(), 3)}]

        intents.sort(key=lambda x: x["confidence"], reverse=True)

        slot_preds = s_logits[0, :len(ids)].argmax(-1).tolist()
        slots = self._decode_slots(words, slot_preds, word_map)

        return {
            "text": text,
            "intents": intents,
            "slots": slots,
        }

    def _encode(self, words):
        all_ids = []
        word_map = []
        for wi, w in enumerate(words):
            pieces = self.sp.encode(w.lower(), out_type=int)
            if not pieces:
                pieces = [self.sp.unk_id()]
            for pi, pid in enumerate(pieces):
                all_ids.append(pid)
                word_map.append((wi, pi == 0))
            if len(all_ids) >= cfg.MAX_LEN:
                all_ids = all_ids[:cfg.MAX_LEN]
                word_map = word_map[:cfg.MAX_LEN]
                break
        return all_ids, word_map

    def _decode_slots(self, words, preds, word_map):
        word_tags = ["O"] * len(words)
        for (wi, is_first), pred in zip(word_map, preds):
            if is_first:
                word_tags[wi] = cfg.IDX2SLOT.get(pred, "O")

        slots = {}
        current_type = None
        current_words = []

        for w, tag in zip(words, word_tags):
            if tag.startswith("B-"):
                if current_type:
                    slots[current_type] = " ".join(current_words)
                current_type = tag[2:]
                current_words = [w]
            elif tag.startswith("I-") and current_type == tag[2:]:
                current_words.append(w)
            else:
                if current_type:
                    slots[current_type] = " ".join(current_words)
                current_type = None
                current_words = []

        if current_type:
            slots[current_type] = " ".join(current_words)

        return slots


def demo():
    p = Parser()

    examples = [
        "bhai next order ka address batao",
        "Rahul ko call karo",
        "order deliver ho gaya",
        "ye order pickup done",
        "traffic hai Koramangala pe",
        "HSR Layout kaise jaana hai",
        "wrong item hai current order mein",
        "customer nahi mil raha",
        "boss 10 min late ho jayega",
        "Priya phone nahi utha raha",
        "order pick kar liya ab Indiranagar kaise jaana hai",
        "customer nahi mil raha aur 10 min late ho jayega",
    ]

    print("=" * 60)
    for text in examples:
        result = p.parse(text)
        print(f"Input: {result['text']}")
        for it in result["intents"]:
            print(f"  -> {it['intent']} ({it['confidence']:.0%})")
        if result["slots"]:
            print(f"  Slots: {result['slots']}")
        print()


def interactive():
    p = Parser()
    print("hinglish parser — type a command (or 'quit')")
    print("=" * 50)
    while True:
        try:
            text = input("\n> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not text or text.lower() in ("quit", "exit", "q"):
            break
        result = p.parse(text)
        for it in result["intents"]:
            print(f"  {it['intent']} ({it['confidence']:.0%})")
        if result["slots"]:
            print(f"  slots: {result['slots']}")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "-i":
        interactive()
    else:
        demo()
