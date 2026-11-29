"""Compact neural clause-order + slot-attribute tagger for Reality Check instructions (pure PyTorch).

No external tokenizer and no hub download: tokens come from `lang_order.tokenize`, each token is embedded
by a built-in word vocabulary (stored in the safetensors metadata) plus hashed character trigrams
(crc32 buckets), so unseen words ("beefiest", "subsequently") still get a representation.

Per token the BiGRU tags  O | P1 | D1 | P2 | D2 :  the part phrase (P) and destination phrase (D) of the
event executed first (1) or second (2). Per event slot, attention-pooled heads classify the slot's
attributes (kind, size, relation, destination). `LangOrderTagger.predict(tokens)` returns numpy arrays;
`lang_order.LangOrderer` fuses them with the symbolic parse.
"""
from __future__ import annotations

import json
import zlib
from pathlib import Path

import numpy as np
import torch
from torch import nn

TAGS = ("O", "P1", "D1", "P2", "D2")
KINDS = ("none", "bolt", "nut", "washer", "any")
SIZES = ("none", "small", "large", "medium")
RELS = ("none", "near_tray", "far_tray", "near_robot", "far_robot")
DESTS = ("none", "tray", "tray_standing", "hole", "pocket", "over_hole", "through_washer", "on_bolt")
N_SLOTS = 2
N_GRAMS = 12


def char_ngrams(tok: str, buckets: int) -> list[int]:
    s = f"<{tok}>"
    grams = [s[i:i + 3] for i in range(max(1, len(s) - 2))]
    if len(tok) <= 3:
        grams.append(s)
    return [1 + (zlib.crc32(g.encode()) % (buckets - 1)) for g in grams[:N_GRAMS]]


class LangOrderNet(nn.Module):
    def __init__(self, n_words: int, buckets: int = 4096, d: int = 64, h: int = 96, layers: int = 2,
                 dropout: float = 0.15) -> None:
        super().__init__()
        self.wemb = nn.Embedding(n_words, d, padding_idx=0)
        self.cemb = nn.Embedding(buckets, d, padding_idx=0)
        self.inp = nn.Sequential(nn.Linear(2 * d, d * 2), nn.GELU(), nn.Dropout(dropout))
        self.gru = nn.GRU(2 * d, h, num_layers=layers, bidirectional=True, batch_first=True,
                          dropout=dropout if layers > 1 else 0.0)
        self.drop = nn.Dropout(dropout)
        self.tag = nn.Linear(2 * h, len(TAGS))
        self.att = nn.Linear(2 * h, N_SLOTS)
        heads = {"kind": len(KINDS), "size": len(SIZES), "rel": len(RELS), "dest": len(DESTS)}
        self.heads = nn.ModuleDict({k: nn.Sequential(nn.Linear(2 * h, h), nn.GELU(), nn.Linear(h, v))
                                    for k, v in heads.items()})

    def forward(self, words: torch.Tensor, grams: torch.Tensor, mask: torch.Tensor) -> dict[str, torch.Tensor]:
        gm = (grams > 0).float().unsqueeze(-1)
        ce = (self.cemb(grams) * gm).sum(2) / gm.sum(2).clamp(min=1.0)
        x = self.inp(torch.cat([self.wemb(words), ce], -1))
        lengths = mask.sum(1).clamp(min=1).cpu()
        packed = nn.utils.rnn.pack_padded_sequence(x, lengths, batch_first=True, enforce_sorted=False)
        out, _ = self.gru(packed)
        hs, _ = nn.utils.rnn.pad_packed_sequence(out, batch_first=True, total_length=words.shape[1])
        hs = self.drop(hs)
        tag_logits = self.tag(hs)
        # slot attention: guided by the slot's P/D tag mass
        p = tag_logits.softmax(-1)
        slot_mass = torch.stack([p[..., 1] + p[..., 2], p[..., 3] + p[..., 4]], -1)  # [B, T, 2]
        a = self.att(hs) + torch.log(slot_mass.clamp(min=1e-4))
        a = a.masked_fill(~mask.bool().unsqueeze(-1), -1e4).softmax(1)  # over tokens
        pooled = torch.einsum("bts,btd->bsd", a, hs)  # [B, 2, 2h]
        out = {"tags": tag_logits}
        for k, head in self.heads.items():
            out[k] = head(pooled)  # [B, 2, V]
        return out


class Vocab:
    def __init__(self, words: list[str]) -> None:
        self.words = ["<pad>", "<unk>"] + [w for w in words if w not in ("<pad>", "<unk>")]
        self.index = {w: i for i, w in enumerate(self.words)}

    def __len__(self) -> int:
        return len(self.words)

    def encode(self, tokens: list[str], buckets: int) -> tuple[np.ndarray, np.ndarray]:
        w = np.array([self.index.get(t, 1) for t in tokens], np.int64)
        g = np.zeros((len(tokens), N_GRAMS), np.int64)
        for i, t in enumerate(tokens):
            ids = char_ngrams(t, buckets)
            g[i, :len(ids)] = ids
        return w, g


class LangOrderTagger:
    """Inference wrapper: loads `lang_order.safetensors` (tensors + JSON metadata: vocab, sizes)."""

    def __init__(self, path: str | Path, device: str = "cpu") -> None:
        from safetensors import safe_open
        from safetensors.torch import load_file

        path = Path(path)
        with safe_open(str(path), framework="pt") as f:
            meta = f.metadata() or {}
        cfg = json.loads(meta.get("config", "{}"))
        self.vocab = Vocab(json.loads(meta["vocab"]))
        self.buckets = int(cfg.get("buckets", 4096))
        self.model = LangOrderNet(len(self.vocab), self.buckets, int(cfg.get("d", 64)), int(cfg.get("h", 96)),
                                  int(cfg.get("layers", 2)), 0.0)
        state = load_file(str(path), device=device)
        self.model.load_state_dict({k: v.float() for k, v in state.items()})
        self.model.eval()
        self.device = device
        self.meta = cfg

    @torch.no_grad()
    def predict(self, tokens: list[str]) -> dict:
        if not tokens:
            return {"tags": np.zeros((0, len(TAGS))), "rank_prob": np.zeros((0, N_SLOTS))}
        w, g = self.vocab.encode(tokens, self.buckets)
        words = torch.from_numpy(w)[None]
        grams = torch.from_numpy(g)[None]
        mask = torch.ones_like(words)
        out = self.model(words, grams, mask)
        tags = out["tags"][0].softmax(-1).numpy()
        r1 = tags[:, 1] + tags[:, 2]
        r2 = tags[:, 3] + tags[:, 4]
        z = np.clip(r1 + r2, 1e-6, None)
        rank_prob = np.stack([r1 / z, r2 / z], -1)
        attrs = {k: out[k][0].softmax(-1).numpy() for k in ("kind", "size", "rel", "dest")}
        return {"tags": tags, "rank_prob": rank_prob, "attrs": attrs}
