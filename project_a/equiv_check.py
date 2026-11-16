"""Old vs new PyTorch: does the same code do the same maths?

Run `dump` once in each environment, then `compare` in either:
    <env A python> project_a/equiv_check.py dump --out /tmp/a
    <env B python> project_a/equiv_check.py dump --out /tmp/b [--init-from /tmp/a/init.safetensors]
    python project_a/equiv_check.py compare /tmp/a /tmp/b

`dump` builds the model through the real code path (seed 42), then runs the real training loop for 20 steps on CPU:
no fp16, dropout off (for this test only), batches in file order instead of shuffled, so both environments see the
same 20 batches. It saves the initial weights, the loss at each step, and the final weights.
"""
import argparse
import json
import os
import sys

import pandas as pd
import torch
from safetensors.torch import load_file, save_file

STEPS, BATCH = 20, 64


def dump(a):
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from simpletransformers.seq2seq import Seq2SeqModel, seq2seq_model
    from torch.utils.data import SequentialSampler

    os.makedirs(a.out, exist_ok=True)
    data_dir = "data/composition.2000.200.9.0"
    vocab = json.load(open(os.path.join(data_dir, "vocab.json")))
    train = json.load(open(os.path.join(data_dir, "train.json")))
    n = STEPS * BATCH
    df = pd.DataFrame(train[:n // 2] + train[-n // 2:])[["input_text", "target_text"]]   # one-hop + two-hop

    m = Seq2SeqModel(
        model_type="gpt2", model_name="gpt2", new_tokens=vocab, init_weights=True, use_cuda=False, no_dropout=True,
        ddp_args={"local_rank": -1, "rank": -1, "gpu": None, "world_size": -1, "dist_url": "env://", "dist_backend": "nccl"},
        args={"max_seq_length": 10, "max_length": 10, "block_size": 10, "train_batch_size": BATCH, "learning_rate": 1e-4,
              "gradient_accumulation_steps": 1, "save_steps": 0, "output_dir": os.path.join(a.out, "run"), "manual_seed": 42,
              "fp16": False, "scheduler": "constant_schedule_with_warmup", "weight_decay": 0.1, "warmup_steps": 2000,
              "max_steps": STEPS - 1, "n_layer": 8, "n_inner": None, "n_head": None, "memory_dim": 1536,
              "overwrite_output_dir": True, "reprocess_input_data": True, "mlm": False, "evaluate_during_training": False},
    )
    lm = m.model.lm
    cfg = lm.config
    assert cfg.attn_pdrop == cfg.embd_pdrop == cfg.resid_pdrop == 0.0, "dropout must be off for this test"

    def weights():  # lm_head.weight is the same tensor as transformer.wte.weight: keep one copy
        return {k: v.detach().clone() for k, v in lm.state_dict().items() if k != "lm_head.weight"}

    if a.init_from:
        missing = lm.load_state_dict(load_file(a.init_from), strict=False)
        assert set(missing.missing_keys) <= {"lm_head.weight"} and not missing.unexpected_keys, missing
        assert lm.lm_head.weight is lm.transformer.wte.weight
    save_file(weights(), os.path.join(a.out, "init.safetensors"))

    losses = []
    m.model.register_forward_hook(lambda mod, inp, out: losses.append(float(out.detach())))
    seq2seq_model.RandomSampler = SequentialSampler      # same batch order in both environments
    m.train_model(train_data=df, output_dir=os.path.join(a.out, "run"))
    assert len(losses) == STEPS, len(losses)

    save_file(weights(), os.path.join(a.out, "final.safetensors"))
    json.dump({"torch": torch.__version__, "losses": losses, "init_from": a.init_from}, open(os.path.join(a.out, "losses.json"), "w"))
    print("torch", torch.__version__, "| first loss", losses[0], "| last loss", losses[-1])


def max_diff(fa, fb):
    A, B = load_file(fa), load_file(fb)
    assert A.keys() == B.keys()
    worst, where, identical = 0.0, None, True
    for k in A:
        d = (A[k].double() - B[k].double()).abs().max().item()
        identical &= torch.equal(A[k], B[k])
        if d > worst:
            worst, where = d, k
    return identical, worst, where


def compare(a):
    ja, jb = (json.load(open(os.path.join(d, "losses.json"))) for d in (a.a, a.b))
    print("A: torch {}   B: torch {}{}".format(ja["torch"], jb["torch"], "  (B started from A's initial weights)" if jb["init_from"] else ""))
    ident, worst, where = max_diff(os.path.join(a.a, "init.safetensors"), os.path.join(a.b, "init.safetensors"))
    print("initial weights identical: {}  (largest difference {:.3g}{})".format(ident, worst, " in " + where if where else ""))
    dl = [abs(x - y) for x, y in zip(ja["losses"], jb["losses"])]
    print("loss per step, A vs B:")
    for i, (x, y) in enumerate(zip(ja["losses"], jb["losses"])):
        print("  step {:2d}  {:.7f}  {:.7f}  diff {:.2e}".format(i + 1, x, y, abs(x - y)))
    print("largest loss difference over {} steps: {:.3g}".format(len(dl), max(dl)))
    ident, worst, where = max_diff(os.path.join(a.a, "final.safetensors"), os.path.join(a.b, "final.safetensors"))
    print("final weights identical: {}  largest difference: {:.3g}{}".format(ident, worst, " in " + where if where else ""))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("dump"); d.add_argument("--out", required=True); d.add_argument("--init-from")
    c = sub.add_parser("compare"); c.add_argument("a"); c.add_argument("b")
    args = ap.parse_args()
    dump(args) if args.cmd == "dump" else compare(args)
