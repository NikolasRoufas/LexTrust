"""Transformer encoder classifiers and a LegalSENN adapter behind :class:`LexTrustModel`.

``EncoderClassifier`` is architecturally identical to LegalSENN's Model A
(``LegalBertClassifier``): pretrained encoder -> first-token representation ->
dropout 0.1 -> linear. Training reproduces the LegalSENN study recipe so
that LegalBERT/LegalSENN checkpoints from that study and new BERT/RoBERTa/
DeBERTa runs are directly comparable:

* head truncation to ``max_length`` subword tokens (incl. special tokens);
* AdamW (torch defaults, weight_decay=0.01), lr 2e-5, batch 16, constant LR;
* bf16 autocast, unweighted cross-entropy, at most 10 epochs, patience 3;
* checkpoint selection on validation macro-F1 only.
"""

from __future__ import annotations

import json
import os
import sys
import time
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from lextrust.constants import NUM_LABELS
from lextrust.models.base import LexTrustModel, softmax


class EncoderClassifier(nn.Module):
    def __init__(self, encoder_name: str, num_labels: int = NUM_LABELS, dropout: float = 0.1, revision: str | None = None):
        super().__init__()
        from transformers import AutoModel

        # fp32 master weights (mixed precision comes from autocast). transformers >= 5 otherwise loads the stored
        # dtype, and DeBERTa-v3 is stored in fp16, which made training diverge (NaN loss) without a grad scaler.
        self.encoder = AutoModel.from_pretrained(encoder_name, revision=revision, torch_dtype=torch.float32)
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(self.encoder.config.hidden_size, num_labels)

    def encode(self, input_ids=None, attention_mask=None, inputs_embeds=None):
        out = self.encoder(
            input_ids=None if inputs_embeds is not None else input_ids,
            attention_mask=attention_mask,
            inputs_embeds=inputs_embeds,
        )
        return self.dropout(out.last_hidden_state[:, 0, :])

    def forward(self, input_ids=None, attention_mask=None, inputs_embeds=None):
        return {"logits": self.classifier(self.encode(input_ids, attention_mask, inputs_embeds))}

    def input_embeddings(self) -> nn.Module:
        return self.encoder.get_input_embeddings()


def tokenize_head(tok, texts: Sequence[str], max_length: int) -> tuple[torch.Tensor, torch.Tensor]:
    enc = tok(list(texts), truncation=True, max_length=max_length, padding="max_length", return_tensors="pt")
    return enc["input_ids"], enc["attention_mask"]


@torch.no_grad()
def batched_logits(model, ids, am, device, batch_size=32, amp=True) -> np.ndarray:
    model.eval()
    out = []
    for i in range(0, len(ids), batch_size):
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp and device.type == "cuda"):
            lg = model(input_ids=ids[i : i + batch_size].to(device), attention_mask=am[i : i + batch_size].to(device))["logits"]
        out.append(lg.float().cpu().numpy())
    return np.concatenate(out) if out else np.zeros((0, NUM_LABELS))


def train_encoder(encoder_name: str, train_x, train_y, val_x, val_y, run_dir: Path, seed: int, max_length: int = 512,
                  lr: float = 2e-5, batch_size: int = 16, epochs: int = 10, patience: int = 3, revision: str | None = None) -> dict:
    """Train with the LegalSENN recipe. Resumable: returns immediately if ``run_dir/DONE`` exists."""
    from sklearn.metrics import f1_score
    from transformers import AutoTokenizer

    run_dir.mkdir(parents=True, exist_ok=True)
    if (run_dir / "DONE").exists():
        return json.load(open(run_dir / "summary.json"))
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.cuda.manual_seed_all(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tok = AutoTokenizer.from_pretrained(encoder_name, revision=revision)
    Xtr, Atr = tokenize_head(tok, train_x, max_length)
    Xva, Ava = tokenize_head(tok, val_x, max_length)
    ytr = torch.tensor(np.asarray(train_y), dtype=torch.long)
    model = EncoderClassifier(encoder_name, revision=revision).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    crit = nn.CrossEntropyLoss()
    g = torch.Generator().manual_seed(seed)
    best, bad, log = -1.0, 0, []
    cfg = {"encoder_name": encoder_name, "revision": revision, "seed": seed, "max_length": max_length, "lr": lr,
           "batch_size": batch_size, "epochs_max": epochs, "patience": patience, "optimizer": "AdamW(wd=0.01)",
           "lr_schedule": "constant", "mixed_precision": "bf16 autocast", "selection": "validation macro_f1",
           "torch": torch.__version__, "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"}
    json.dump(cfg, open(run_dir / "config.json", "w"), indent=1)
    t0 = time.time()
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(len(ytr), generator=g)
        tot = 0.0
        for i in range(0, len(perm), batch_size):
            b = perm[i : i + batch_size]
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                lg = model(input_ids=Xtr[b].to(device), attention_mask=Atr[b].to(device))["logits"]
            loss = crit(lg.float(), ytr[b].to(device))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            tot += float(loss) * len(b)
        vl = batched_logits(model, Xva, Ava, device)
        f1 = float(f1_score(val_y, vl.argmax(-1), average="macro"))
        rec = {"epoch": ep + 1, "train_loss": tot / len(ytr), "val_macro_f1": f1,
               "val_acc": float((vl.argmax(-1) == np.asarray(val_y)).mean()), "elapsed_s": round(time.time() - t0, 1)}
        log.append(rec)
        with open(run_dir / "metrics.jsonl", "a") as f:
            f.write(json.dumps(rec) + "\n")
        if f1 > best:
            best, bad = f1, 0
            torch.save(model.state_dict(), run_dir / "best_model.pt")
        else:
            bad += 1
            if bad >= patience:
                break
    summary = {"best_val_macro_f1": best, "epochs_run": len(log), "train_seconds": round(time.time() - t0, 1)}
    json.dump(summary, open(run_dir / "summary.json", "w"), indent=1)
    (run_dir / "DONE").touch()
    return summary


class TorchTextModel(LexTrustModel):
    """Wrap any torch module returning ``{'logits'}`` with a HF tokenizer and head truncation."""

    def __init__(self, name: str, module: nn.Module, tokenizer, max_length: int = 512, family: str = "encoder",
                 batch_size: int = 32, device: str | None = None):
        self.name, self.module, self.tok, self.max_input_tokens = name, module, tokenizer, max_length
        self.family, self.batch_size = family, batch_size
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.module.to(self.device).eval()

    def predict_logits(self, texts: Sequence[str]) -> np.ndarray:
        out = []
        for i in range(0, len(texts), 256):
            chunk = [t[: self.max_input_tokens * 40] for t in texts[i : i + 256]]
            ids, am = tokenize_head(self.tok, chunk, self.max_input_tokens)
            out.append(batched_logits(self.module, ids, am, self.device, self.batch_size))
        return np.concatenate(out)

    def predict_proba(self, texts: Sequence[str]) -> np.ndarray:
        return softmax(self.predict_logits(list(texts)))


def load_encoder_run(run_dir: Path, name: str, device: str | None = None) -> TorchTextModel:
    from transformers import AutoTokenizer

    cfg = json.load(open(run_dir / "config.json"))
    m = EncoderClassifier(cfg["encoder_name"], revision=cfg.get("revision"))
    m.load_state_dict(torch.load(run_dir / "best_model.pt", map_location="cpu"), strict=True)
    tok = AutoTokenizer.from_pretrained(cfg["encoder_name"], revision=cfg.get("revision"))
    return TorchTextModel(name, m, tok, cfg["max_length"], device=device)


def load_legalsenn_run(run_dir: Path, legalsenn_code: Path, name: str, device: str | None = None) -> TorchTextModel:
    """Load a LegalSENN-study checkpoint (arch senn | bert) with the official LegalSENN code.

    LegalSENN receives exactly the same inputs as every other encoder; no
    LexTrust annotation or challenge example was used to train it.
    """
    from transformers import AutoTokenizer

    sys.path.insert(0, str(legalsenn_code))
    from legalsenn.model import load_from_run  # type: ignore

    cfg = json.load(open(run_dir / "config.json"))
    m = load_from_run(str(run_dir), device="cpu")
    tok = AutoTokenizer.from_pretrained(cfg["encoder_name"], revision=cfg.get("encoder_revision"))
    fam = "concept" if cfg.get("arch") == "senn" else "encoder"
    return TorchTextModel(name, m, tok, cfg["max_length"], family=fam, device=device)


def env_hf() -> None:
    os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")


class HierarchicalModel(LexTrustModel):
    """Adapter for the LegalSENN-study hierarchical LegalBERT (``arch == 'hier'``): up to S x T tokens."""

    family = "hierarchical"

    def __init__(self, run_dir: Path, legalsenn_code: Path, name: str, device: str | None = None, batch_size: int = 4):
        from transformers import AutoTokenizer

        sys.path.insert(0, str(legalsenn_code))
        from legalsenn.model import load_from_run  # type: ignore
        from legalsenn.scotus import hier_inputs  # type: ignore

        self._hier_inputs = hier_inputs
        cfg = json.load(open(run_dir / "config.json"))
        self.S, self.T = cfg["max_segments"], cfg["segment_length"]
        self.name, self.max_input_tokens, self.batch_size = name, self.S * (self.T - 2), batch_size
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.module = load_from_run(str(run_dir), device="cpu").to(self.device).eval()
        self.tok = AutoTokenizer.from_pretrained(cfg["encoder_name"], revision=cfg.get("encoder_revision"))

    @torch.no_grad()
    def predict_proba(self, texts: Sequence[str]) -> np.ndarray:
        tok = self.tok
        out = []
        for i in range(0, len(texts), 64):
            chunk = [t[: self.max_input_tokens * 12] for t in texts[i : i + 64]]
            ids = [np.asarray(x, dtype=np.int32) for x in tok(chunk, add_special_tokens=False)["input_ids"]]
            X, A = self._hier_inputs(ids, self.S, self.T, tok.cls_token_id, tok.sep_token_id, tok.pad_token_id)
            X, A = torch.as_tensor(X), torch.as_tensor(A)
            for j in range(0, len(ids), self.batch_size):
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.device.type == "cuda"):
                    lg = self.module(X[j : j + self.batch_size].to(self.device), A[j : j + self.batch_size].to(self.device))["logits"]
                out.append(lg.float().cpu().numpy())
        return softmax(np.concatenate(out))
