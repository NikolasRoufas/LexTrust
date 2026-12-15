"""Tests for the attribution-layer option (scale-invariant embedding LayerNorm)."""

import importlib
import os
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]


torch = pytest.importorskip("torch")


class _Emb(torch.nn.Module):
    """Word embedding followed by LayerNorm, without position embeddings (as in DeBERTa-v3)."""

    def __init__(self, v=20, h=8):
        super().__init__()
        self.word_embeddings = torch.nn.Embedding(v, h)
        self.LayerNorm = torch.nn.LayerNorm(h)

    def forward(self, input_ids=None, inputs_embeds=None):
        e = self.word_embeddings(input_ids) if inputs_embeds is None else inputs_embeds
        return self.LayerNorm(e)


class _Enc(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.embeddings = _Emb()
        self.lin = torch.nn.Linear(8, 8)

    def get_input_embeddings(self):
        return self.embeddings.word_embeddings

    def forward(self, input_ids=None, attention_mask=None, inputs_embeds=None):
        return torch.tanh(self.lin(self.embeddings(input_ids, inputs_embeds)))


class _Model(torch.nn.Module):
    def __init__(self):
        super().__init__()
        torch.manual_seed(0)
        self.encoder = _Enc()
        self.head = torch.nn.Linear(8, 3)

    def forward(self, input_ids=None, attention_mask=None, inputs_embeds=None):
        return {"logits": self.head(self.encoder(input_ids, attention_mask, inputs_embeds)[:, 0])}


def _attr(layer):
    os.environ["LEXTRUST_FAITH_ATTR"] = layer
    import lextrust.explainability.faithfulness as F

    F = importlib.reload(F)
    m = _Model().eval()
    ids = torch.tensor([3, 5, 7, 9])
    return F.grad_x_input(m, ids, 1, torch.device("cpu")), F.integrated_gradients(m, ids, 1, torch.device("cpu"), steps=32)


def test_word_layer_attributions_vanish_under_scale_invariant_layernorm():
    gxi, _ = _attr("word")
    assert np.abs(gxi).max() < 1e-4   # Euler: grad . x = 0 for a scale-invariant function (up to LN epsilon)


def test_embedding_output_layer_restores_attributions():
    gxi_w, ig_w = _attr("word")
    gxi_e, ig_e = _attr("embeddings_output")
    os.environ.pop("LEXTRUST_FAITH_ATTR")
    assert np.abs(ig_e).max() > 10 * max(np.abs(ig_w).max(), 1e-6) or np.abs(gxi_e).max() > 1e-3
