import torch
import torch.nn as nn
import math


class SinusoidalPE(nn.Module):
    def __init__(self, d_model, max_len=48):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(0, max_len).unsqueeze(1).float()
        div = torch.exp(torch.arange(0, d_model, 2).float() * -(math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x):
        return x + self.pe[:, :x.size(1)]


class HinglishParser(nn.Module):
    def __init__(self, vocab_sz, n_intents, n_slots, d_model=256, n_heads=4,
                 n_layers=3, d_ff=512, max_len=48, pad_idx=0, drop=0.15):
        super().__init__()
        self.d_model = d_model
        self.emb = nn.Embedding(vocab_sz, d_model, padding_idx=pad_idx)
        self.pos_enc = SinusoidalPE(d_model, max_len)
        self.in_drop = nn.Dropout(drop)

        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_ff,
            dropout=drop,
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=n_layers)

        self.intent_fc = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.ReLU(),
            nn.Dropout(drop),
            nn.Linear(d_model // 2, n_intents),
        )
        self.slot_fc = nn.Linear(d_model, n_slots)

        self._init_weights()

    def _init_weights(self):
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)

    def forward(self, input_ids, mask=None):
        x = self.emb(input_ids) * math.sqrt(self.d_model)
        x = self.pos_enc(x)
        x = self.in_drop(x)

        pad_mask = None
        if mask is not None:
            pad_mask = (mask == 0)

        enc_out = self.encoder(x, src_key_padding_mask=pad_mask)

        if mask is not None:
            m = mask.unsqueeze(-1).float()
            pooled = (enc_out * m).sum(1) / m.sum(1).clamp(min=1e-9)
        else:
            pooled = enc_out.mean(dim=1)

        intent_logits = self.intent_fc(pooled)
        slot_logits = self.slot_fc(enc_out)

        return intent_logits, slot_logits
