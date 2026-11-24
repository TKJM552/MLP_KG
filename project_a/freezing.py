"""Freeze parts of the GPT-2 model by component (needed for M2 and M3).

Components:
    wte   token embedding table. With tied embeddings this is also the output (unembedding) matrix:
          lm_head.weight and transformer.wte.weight are one tensor, so they freeze together.
    wpe   position embeddings
    attn  attention weights in every block (c_attn = query/key/value, c_proj = output)
    mlp   MLP weights in every block (c_fc, c_proj)
    ln    every LayerNorm (ln_1, ln_2 in each block, and the final ln_f)

Usage:
    from project_a.freezing import freeze, summary
    freeze(lm, ["attn", "mlp"])     # lm is a GPT2LMHeadModel
    print(summary(lm))

    or on the command line:  python main.py ... --freeze attn,mlp

Frozen parameters get no gradient, so AdamW skips them completely: no update and no weight decay.

Row-level freezing (M2): freeze_rows(lm, 50257, 52257) trains only those rows of the token table.
It splits the table into three tensors: frozen rows above, trainable rows, frozen rows below.
A gradient mask on one table would not be enough: AdamW applies weight decay to every row of a
tensor that has a gradient, even rows whose gradient is zero (tested in project_a/m2_checks.py).
The split keeps the table tied: the output layer reads the same three tensors as the input layer.
"""
import re

import torch
import torch.nn.functional as F
from torch import nn

COMPONENTS = ("wte", "wpe", "attn", "mlp", "ln")

_PATTERNS = [
    ("wte", re.compile(r"(^|\.)(transformer\.wte|lm_head)\.")),   # also the split table: wte.above/rows/below
    ("wpe", re.compile(r"(^|\.)transformer\.wpe\.")),
    ("ln", re.compile(r"(^|\.)transformer\.(h\.\d+\.ln_[12]|ln_f)\.")),
    ("attn", re.compile(r"(^|\.)transformer\.h\.\d+\.attn\.")),
    ("mlp", re.compile(r"(^|\.)transformer\.h\.\d+\.mlp\.")),
]


def component_of(name):
    """Map a parameter name to its component. Raises on a name it does not know."""
    for comp, pat in _PATTERNS:
        if pat.search(name):
            return comp
    raise ValueError("parameter '{}' matches no component; update project_a/freezing.py".format(name))


def freeze(lm, components):
    """Set requires_grad=False on the given components and True on the rest. Returns summary(lm)."""
    components = [c.strip() for c in components if c.strip()]
    unknown = set(components) - set(COMPONENTS)
    if unknown:
        raise ValueError("unknown components {}; choose from {}".format(sorted(unknown), COMPONENTS))
    for name, p in lm.named_parameters():
        p.requires_grad = component_of(name) not in components
    s = summary(lm)
    print("freeze:", s)
    return s


def summary(lm):
    """Parameter counts per component: {component: {"params": n, "trainable": n}}."""
    out = {c: {"params": 0, "trainable": 0} for c in COMPONENTS}
    for name, p in lm.named_parameters():  # named_parameters lists a tied tensor once
        c = component_of(name)
        out[c]["params"] += p.numel()
        if p.requires_grad:
            out[c]["trainable"] += p.numel()
    return out


class SplitEmbedding(nn.Module):
    """Token table in three parts: above (frozen), rows (trained), below (frozen).

    weight is the full table, rebuilt from the parts on every call, so the gradient reaches only `rows`.
    """

    def __init__(self, table, start, end):
        super().__init__()
        self.start, self.end = start, end
        self.above = nn.Parameter(table[:start].detach().clone(), requires_grad=False)
        self.rows = nn.Parameter(table[start:end].detach().clone())
        self.below = nn.Parameter(table[end:].detach().clone(), requires_grad=False)

    @property
    def weight(self):
        return torch.cat([self.above, self.rows, self.below])

    @property
    def num_embeddings(self):
        return self.above.shape[0] + self.rows.shape[0] + self.below.shape[0]

    @property
    def embedding_dim(self):
        return self.rows.shape[1]

    def forward(self, ids):
        return F.embedding(ids, self.weight)


class TiedHead(nn.Module):
    """Output layer that scores hidden states against the same SplitEmbedding (tied, no own parameters)."""

    def __init__(self, emb):
        super().__init__()
        object.__setattr__(self, "emb", emb)   # not registered as a submodule: no duplicate parameters

    @property
    def weight(self):
        return self.emb.weight

    def forward(self, h):
        return F.linear(h, self.emb.weight)


def freeze_rows(lm, start, end):
    """Train only rows start..end-1 of the (tied) token table. Freeze everything else. Returns summary(lm).

    Needs tied embeddings. After this, the tie is lm.lm_head.emb is lm.transformer.wte.
    """
    assert lm.lm_head.weight is lm.transformer.wte.weight, "freeze_rows needs tied embeddings"
    emb = SplitEmbedding(lm.transformer.wte.weight, start, end)
    lm.transformer.wte = emb
    lm.lm_head = TiedHead(emb)
    for name, p in lm.named_parameters():
        p.requires_grad = p is emb.rows
    s = summary(lm)
    print("freeze_rows: training rows {}..{} of the token table only;".format(start, end - 1), s)
    return s
