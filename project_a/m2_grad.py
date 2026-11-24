"""Exact gradient of the training loss on every trained entity row, for one batch, at one M2 checkpoint.

For the L2 test: AdamW rescales updates, so parameter changes are not gradients. This recomputes them
from the saved rows, the (unchanged) body and the data. Nothing is logged during training.

    python project_a/m2_grad.py --run_dir saved_models/m2-r1 --step 2000 \
        --data_dir data/composition.2000.200.9.0 --batch_seed 0 --out grad.pt
    python project_a/m2_grad.py ... --indices 0,17,4093          # explicit examples (rows of train.json)
    python project_a/m2_grad.py ... --body <dir>                 # body folder on this machine, if the run was elsewhere
    python project_a/m2_grad.py ... --check                      # also a finite-difference check in float64

The loss is the training loss: mean cross-entropy over the answer token and </a> of all examples in the
batch, the question tokens masked, exactly as upstream builds the batch. Differences from a training step:
dropout is off (model.eval()) and it runs in float32 (or float64), not fp16. So the gradient is exact for
the loss without dropout; the update in training also saw dropout noise.

Output (torch.save): {"grad": [n_rows, 768] float32, "loss", "indices", "step", "row_range", "dtype"}.
"""
import argparse
import json
import os
import random
import sys

import pandas as pd
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from project_a import m2  # noqa: E402


def make_batch(seq2seq, items):
    df = pd.DataFrame([[x["input_text"], x["target_text"]] for x in items], columns=["input_text", "target_text"])
    ds = seq2seq.load_and_cache_examples(df)
    rows = [ds[i] for i in range(len(ds))]
    return {k: torch.stack([r[k] for r in rows]) for k in ("target_ids", "lm_labels")}


def loss_on(lm, batch):
    return lm(batch["target_ids"], labels=batch["lm_labels"])[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_dir", required=True)
    ap.add_argument("--step", type=int, required=True)
    ap.add_argument("--data_dir", required=True, help="the run's data (its train.json)")
    ap.add_argument("--body", default=None, help="override the run's --load_body path (checked by sha256)")
    ap.add_argument("--indices", default=None, help="comma-separated rows of train.json")
    ap.add_argument("--batch_seed", type=int, default=0, help="without --indices: 512 random examples from this seed")
    ap.add_argument("--batch_size", type=int, default=512)
    ap.add_argument("--float64", action="store_true")
    ap.add_argument("--check", action="store_true", help="finite-difference check of a few coordinates (float64)")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    m, info = m2.rebuild(args.run_dir, args.data_dir, step=args.step, body_dir=args.body)
    lm = m.model.lm
    lm.eval()
    train = json.load(open(os.path.join(args.data_dir, "train.json")))
    if args.indices:
        idx = [int(i) for i in args.indices.split(",")]
    else:
        idx = random.Random(args.batch_seed).sample(range(len(train)), args.batch_size)
    batch = make_batch(m, [train[i] for i in idx])

    dtype = torch.float64 if (args.float64 or args.check) else torch.float32
    lm.to(dtype)
    rows = lm.transformer.wte.rows
    loss = loss_on(lm, batch)
    (grad,) = torch.autograd.grad(loss, rows)
    print("step {}: loss {:.6f} on {} examples; grad norm {:.6e}; rows with nonzero grad {}/{}".format(
        args.step, loss.item(), len(idx), grad.norm().item(), int((grad != 0).any(1).sum()), grad.shape[0]))

    if args.check:
        g = torch.Generator().manual_seed(1)
        coords = [(int(torch.randint(grad.shape[0], (1,), generator=g)), int(torch.randint(grad.shape[1], (1,), generator=g)))
                  for _ in range(4)]
        # plus the coordinate with the largest gradient, and one of an input entity of example 0
        coords.append(tuple(int(i) for i in divmod(int(grad.abs().argmax()), grad.shape[1])))
        coords.append((int(batch["target_ids"][0, 0]) - info["train_rows"][0], 0))
        eps = 1e-6
        worst = 0.0
        with torch.no_grad():
            for (i, j) in coords:
                old = rows[i, j].item()
                rows[i, j] = old + eps
                lp = loss_on(lm, batch).item()
                rows[i, j] = old - eps
                lm_ = loss_on(lm, batch).item()
                rows[i, j] = old
                fd = (lp - lm_) / (2 * eps)
                rel = abs(fd - grad[i, j].item()) / max(abs(grad[i, j].item()), 1e-12)
                worst = max(worst, rel)
                print("  row {:4d} dim {:3d}: autograd {:+.10e}  finite diff {:+.10e}  rel err {:.1e}".format(
                    i, j, grad[i, j].item(), fd, rel))
        print("finite-difference check:", "ok" if worst < 1e-5 else "FAIL", "(worst rel err {:.1e})".format(worst))

    torch.save({"grad": grad.float(), "loss": loss.item(), "indices": idx, "step": args.step,
                "row_range": info["train_rows"], "dtype": str(dtype), "dropout": False}, args.out)
    print("saved", args.out)


if __name__ == "__main__":
    main()
