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
"""
import re

COMPONENTS = ("wte", "wpe", "attn", "mlp", "ln")

_PATTERNS = [
    ("wte", re.compile(r"(^|\.)(transformer\.wte|lm_head)\.")),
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
