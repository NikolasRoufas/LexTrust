"""Faithfulness: token attributions and ERASER-style perturbation metrics for head-truncated encoders.

Methods: gradient x input, Integrated Gradients (zero-embedding baseline), last-layer [CLS] attention (mean over
heads), and two length-matched random baselines: scattered random tokens and a random contiguous span with the
same number of tokens. Each removal is evaluated both as *deletion* (tokens dropped, sequence shortened) and as
*replacement* by the mask token (no length change). Comparing the two exposes out-of-distribution effects of
deletion (Hooker et al. 2019).

All scores are computed for the class the model predicts on the unmodified input. Special tokens are never ranked
or removed. Plausibility against silver evidence (token AUPRC, top-k F1) is reported separately and is never
used as evidence of faithfulness.
"""

from __future__ import annotations

import os

import numpy as np
import torch
from sklearn.metrics import average_precision_score

# LEXTRUST_FAITH_FP32=1 disables bf16 autocast for every forward/backward pass of this module
# (diagnostic for precision-sensitive attributions; the default is bf16).
AUTOCAST = os.environ.get("LEXTRUST_FAITH_FP32", "0") != "1"
# Attribution layer for gradient x input and Integrated Gradients:
#   "word"              gradients w.r.t. the word (token) embeddings  (default)
#   "embeddings_output" gradients w.r.t. the output of the embedding module (after its LayerNorm).
# For encoders without absolute position embeddings (DeBERTa-v3) the embedding LayerNorm sees only the word
# embedding and is scale-invariant in it, so word-level gradient x input vanishes identically and zero-baseline
# IG collapses to ~0 (completeness error ~100%). "embeddings_output" avoids this; use it for DeBERTa-v3.
ATTR_LAYER = os.environ.get("LEXTRUST_FAITH_ATTR", "word")

K_FRACTIONS = (0.01, 0.05, 0.10, 0.20, 0.50)
METHODS = ("grad_x_input", "integrated_gradients", "attention", "random", "random_span")


def encode_with_offsets(tok, text: str, max_length: int):
    enc = tok(text[: max_length * 40], truncation=True, max_length=max_length, return_offsets_mapping=True,
              return_special_tokens_mask=True)
    return (torch.tensor(enc["input_ids"]), np.array(enc["offset_mapping"]), np.array(enc["special_tokens_mask"], bool))


def _emb(module):
    return module.encoder.get_input_embeddings()


@torch.no_grad()
def probs_batch(module, seqs: list[torch.Tensor], pad_id: int, device, bs: int = 32) -> np.ndarray:
    out = []
    for i in range(0, len(seqs), bs):
        chunk = seqs[i : i + bs]
        L = max(len(s) for s in chunk)
        ids = torch.full((len(chunk), L), pad_id, dtype=torch.long)
        am = torch.zeros((len(chunk), L), dtype=torch.long)
        for j, s in enumerate(chunk):
            ids[j, : len(s)], am[j, : len(s)] = s, 1
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=AUTOCAST and device.type == "cuda"):
            lg = module(input_ids=ids.to(device), attention_mask=am.to(device))["logits"]
        out.append(torch.softmax(lg.float(), -1).cpu().numpy())
    return np.concatenate(out)


def _target_logit(module, emb, am, target):
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=AUTOCAST and emb.device.type == "cuda"):
        lg = module(input_ids=None, attention_mask=am, inputs_embeds=emb)["logits"]
    return lg.float()[:, target]


def _layer_inputs(module, ids, device) -> tuple[torch.Tensor, object]:
    """Return (attribution-layer activations for ids, forward(X) -> target-able logits)."""
    x = ids[None].to(device)
    am = torch.ones_like(x)
    if ATTR_LAYER == "word":
        e = _emb(module)(x).detach()

        def fwd(X):
            return module(input_ids=None, attention_mask=am.expand(len(X), -1), inputs_embeds=X)["logits"]
        return e, fwd
    emb_mod = module.encoder.embeddings
    store = {}
    h = emb_mod.register_forward_hook(lambda m, i, o: store.__setitem__("e", o.detach()))
    try:
        with torch.no_grad():
            module(input_ids=x, attention_mask=am)
    finally:
        h.remove()

    def fwd(X):
        hk = emb_mod.register_forward_hook(lambda m, i, o: X)
        try:
            return module(input_ids=x.expand(len(X), -1), attention_mask=am.expand(len(X), -1))["logits"]
        finally:
            hk.remove()
    return store["e"], fwd


def _logit(fwd, X, target):
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=AUTOCAST and X.device.type == "cuda"):
        lg = fwd(X)
    return lg.float()[:, target]


def grad_x_input(module, ids, target, device) -> np.ndarray:
    e, fwd = _layer_inputs(module, ids, device)
    e = e.clone().requires_grad_(True)
    _logit(fwd, e, target).sum().backward()
    return (e.grad * e).sum(-1)[0].detach().float().cpu().numpy()


def integrated_gradients(module, ids, target, device, steps: int = 20, chunk: int = 10) -> np.ndarray:
    e, fwd = _layer_inputs(module, ids, device)
    alphas = (torch.arange(steps, device=device, dtype=e.dtype) + 0.5) / steps  # midpoint Riemann sum
    total = torch.zeros_like(e[0])
    for i in range(0, steps, chunk):
        a = alphas[i : i + chunk].view(-1, 1, 1)
        x = (a * e).requires_grad_(True)  # zero baseline at the attribution layer
        _logit(fwd, x, target).sum().backward()
        total += x.grad.sum(0)
    return ((total / steps) * e[0]).sum(-1).float().cpu().numpy()


def ig_completeness(module, ids, target, device, steps: int = 20) -> float:
    """|sum(IG) - (f(x) - f(baseline))| / |f(x) - f(baseline)| at the current attribution layer."""
    attr = integrated_gradients(module, ids, target, device, steps)
    e, fwd = _layer_inputs(module, ids, device)
    with torch.no_grad():
        fx, f0 = _logit(fwd, e, target).item(), _logit(fwd, torch.zeros_like(e), target).item()
    return float(abs(attr.sum() - (fx - f0)) / max(abs(fx - f0), 1e-6))


@torch.no_grad()
def cls_attention(module, ids, device) -> np.ndarray | None:
    """Last-layer [CLS] attention, mean over heads; switches to eager attention for this call only."""
    enc = module.encoder
    prev = getattr(enc.config, "_attn_implementation", None)
    try:
        if prev != "eager" and hasattr(enc, "set_attn_implementation"):
            enc.set_attn_implementation("eager")
        out = enc(input_ids=ids[None].to(device), attention_mask=torch.ones_like(ids)[None].to(device),
                  output_attentions=True)
    except Exception:  # some architectures cannot return attention weights
        return None
    finally:
        if prev and prev != "eager" and hasattr(enc, "set_attn_implementation"):
            enc.set_attn_implementation(prev)
    if not getattr(out, "attentions", None) or out.attentions[-1] is None:
        return None
    return out.attentions[-1][0, :, 0, :].mean(0).float().cpu().numpy()


def ranking(scores: np.ndarray | None, special: np.ndarray, method: str, rng) -> np.ndarray | None:
    """Return content-token positions ordered from most to least important."""
    content = np.flatnonzero(~special)
    if method == "random":
        return rng.permutation(content)
    if method == "random_span":
        return content  # handled by select(): contiguous block at a random offset
    if scores is None:
        return None
    return content[np.argsort(-scores[content], kind="stable")]


def select(order: np.ndarray, special: np.ndarray, method: str, k: int, rng) -> np.ndarray:
    if method == "random_span":
        content = np.flatnonzero(~special)
        start = rng.integers(0, max(1, len(content) - k + 1))
        return content[start : start + k]
    return order[:k]


def perturb(ids: torch.Tensor, positions: np.ndarray, special: np.ndarray, mode: str, keep: bool, mask_id: int) -> torch.Tensor:
    """remove (keep=False) or keep only (keep=True) `positions`; special tokens always stay."""
    sel = np.zeros(len(ids), bool)
    sel[positions] = True
    drop = (~sel & ~special) if keep else sel
    if mode == "delete":
        return ids[torch.from_numpy(~drop)]
    out = ids.clone()
    out[torch.from_numpy(drop)] = mask_id
    return out


def evaluate_item(module, tok, text: str, max_length: int, device, rng, silver: list[tuple[int, int]] | None = None,
                  ig_steps: int = 20) -> dict:
    ids, offsets, special = encode_with_offsets(tok, text, max_length)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else 0
    mask_id = tok.mask_token_id if tok.mask_token_id is not None else pad_id
    p0 = probs_batch(module, [ids], pad_id, device)[0]
    target = int(p0.argmax())
    scores = {"grad_x_input": grad_x_input(module, ids, target, device),
              "integrated_gradients": integrated_gradients(module, ids, target, device, ig_steps),
              "attention": cls_attention(module, ids, device)}
    n_content = int((~special).sum())
    ks = sorted({max(1, int(round(f * n_content))) for f in K_FRACTIONS})
    res = {"target": target, "p_target": float(p0[target]), "n_content_tokens": n_content, "methods": {}}
    for m in METHODS:
        order = ranking(scores.get(m), special, m, rng)
        if order is None:
            res["methods"][m] = None
            continue
        seqs, keys = [], []
        for mode in ("delete", "replace"):
            for k in ks:
                pos = select(order, special, m, k, rng)
                seqs += [perturb(ids, pos, special, mode, False, mask_id), perturb(ids, pos, special, mode, True, mask_id)]
                keys += [(mode, k, "comp"), (mode, k, "suff")]
        P = probs_batch(module, seqs, pad_id, device)[:, target]
        r: dict = {}
        for (mode, k, kind), p in zip(keys, P):
            r.setdefault(mode, {}).setdefault(kind, {})[k] = float(p0[target] - p)
        for mode in r:
            r[mode]["aopc_comp"] = float(np.mean(list(r[mode]["comp"].values())))
            r[mode]["aopc_suff"] = float(np.mean(list(r[mode]["suff"].values())))
        if silver and m in scores and scores[m] is not None:
            lab = np.zeros(len(ids), bool)
            for s, e in silver:
                lab |= (offsets[:, 0] < e) & (offsets[:, 1] > s)
            lab &= ~special
            if lab.any():
                content = ~special
                r["silver_auprc"] = float(average_precision_score(lab[content], scores[m][content]))
                kk = int(lab.sum())
                top = np.zeros(len(ids), bool)
                top[order[:kk]] = True
                tp = (top & lab).sum()
                r["silver_topk_f1"] = float(2 * tp / (top.sum() + lab.sum()))
                r["silver_base_rate"] = float(lab[content].mean())
        res["methods"][m] = r
    return res
