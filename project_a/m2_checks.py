"""Checks for M2 (brief project-a-m2-build.md, section 3, tests 1-3). CPU is fine.

    python project_a/m2_checks.py --body ~/mlp-kg-ckpts/composition.2000.200.9.0_0.1_8/checkpoint-300000

  0. AdamW: a zero gradient does not stop weight decay (why a gradient mask is not enough).
  1. R1 setup, 200 real training steps through upstream train_model (batch 512, wd 0.1):
     every frozen tensor bit-identical to the start (body, wpe, relation rows, special rows,
     unused GPT-2 rows), and equal to the M4 checkpoint; only entity rows change.
     Also: the optimizer holds state for the entity rows only, with weight decay 0.1; rows.pt size.
  2. Tying: input and output layer read the same table; logits = h @ table^T exactly;
     an entity row gets gradient from both its input and its output use.
  3. R3: the random body is not M4, and rebuilding it from the seed gives the same bits.
"""
import argparse
import json
import os
import random
import sys
import tempfile
import time

import pandas as pd
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from project_a import m2  # noqa: E402

ROWS = (50257, 52257)
OK = True


def report(name, passed, detail=""):
    global OK
    OK &= bool(passed)
    print("[{}] {} {}".format("ok" if passed else "FAIL", name, detail), flush=True)


def check_adamw_decay():
    w = torch.nn.Parameter(torch.ones(4, 3))
    opt = torch.optim.AdamW([w], lr=1e-2, weight_decay=0.1)
    w.grad = torch.zeros(4, 3)
    w.grad[0] = 1.0                       # only row 0 has gradient; a gradient mask zeroed the others
    opt.step()
    decayed = not torch.equal(w.data[1:], torch.ones(3, 3))
    report("0. AdamW decays rows whose gradient is zero (so a mask alone is not enough)", decayed,
           "row 1 after one step: {}".format(w.data[1].tolist()))


def body_from_file(body_dir):
    from safetensors.torch import load_file
    return load_file(os.path.join(body_dir, "model.safetensors"))


def check_r1(body_dir, data_dir, steps):
    # upstream trains max_steps // steps_per_epoch + 1 epochs, so max_steps = steps - 1 gives one epoch of `steps`
    m = m2.build(data_dir, extra_args={"save_steps": steps, "max_steps": steps - 1, "evaluate_during_training": True,
                                       "predict_during_training": True, "overwrite_output_dir": True})
    out = tempfile.mkdtemp(prefix="m2check_")
    m2.setup(m, *ROWS, body_dir=body_dir, rows_seed=0, output_dir=out)
    lm = m.model.lm
    emb = lm.transformer.wte

    # frozen tensors equal the M4 checkpoint
    sd = body_from_file(body_dir)
    table = sd["transformer.wte.weight"]
    same = torch.equal(emb.above, table[:ROWS[0]]) and torch.equal(emb.below, table[ROWS[1]:])
    for n, p in lm.named_parameters():
        if n.startswith("transformer.wte."):
            continue
        same &= torch.equal(p, sd[n])
    report("1a. frozen tensors at the start equal M4 checkpoint-300000", same)
    report("1b. entity rows were re-initialised (not M4's)", not torch.equal(emb.rows, table[ROWS[0]:ROWS[1]]),
           "std {:.4f}".format(emb.rows.std().item()))

    before = {n: p.detach().clone() for n, p in lm.named_parameters()}
    fp_before = m2.fingerprint(m2.frozen_tensors(lm))

    # 2. tying
    report("2a. tied: lm_head reads transformer.wte (lm_head.emb is transformer.wte)", lm.lm_head.emb is emb)
    ids = torch.tensor([[ROWS[0] + 5, 52300, ROWS[0] + 7]])
    lab = ids.clone()
    lab[0, :1] = -100
    lm.eval()
    out_ = lm(ids, labels=lab, output_hidden_states=True)
    h = out_.hidden_states[-1]
    report("2b. logits == final hidden @ table^T, exactly", torch.equal(out_.logits, h @ emb.weight.T))
    # Row 5 is an input, row 7 a target, row 9 neither. Split the gradient into the output-side part
    # (same forward with the input embeddings detached) and the input-side part (the rest).
    out_.loss.backward()
    g = emb.rows.grad.clone()
    lm.zero_grad(set_to_none=True)
    x = (emb(ids) + lm.transformer.wpe(torch.arange(3))).detach()   # the embedding sum GPT-2 builds
    pos = lm.transformer.wpe.weight[:3].detach()
    loss_out = lm(inputs_embeds=x - pos, labels=lab).loss               # GPT-2 adds wpe itself
    loss_out.backward()
    g_out = emb.rows.grad.clone()
    g_in = g - g_out
    lm.zero_grad(set_to_none=True)
    nz_out = [bool(g_out[i].abs().sum() > 0) for i in (5, 7, 9)]
    nz_in = [bool(g_in[i].abs().max() > 1e-9) for i in (5, 7, 9)]
    report("2c. output side: every entity row gets gradient (target, and all others via the softmax)",
           all(nz_out), "rows 5, 7, 9: {}".format(nz_out))
    report("2d. input side: only the input entity gets gradient", nz_in == [True, False, False],
           "rows 5, 7, 9: {}".format(nz_in))
    lm.train()

    # 1. train through upstream train_model
    train = json.load(open(os.path.join(data_dir, "train.json")))
    random.Random(0).shuffle(train)
    n = steps * 512                         # exactly one epoch of `steps` steps (training only stops at epoch ends)
    df = pd.DataFrame([[x["input_text"], x["target_text"]] for x in train[:n]], columns=["input_text", "target_text"])
    valid = pd.DataFrame([[x["input_text"], x["target_text"]] for x in json.load(open(os.path.join(data_dir, "valid.json")))],
                         columns=["input_text", "target_text"])
    test = json.load(open(os.path.join(data_dir, "test.json")))[::10]
    t = time.time()
    m.train_model(train_data=df, eval_data=valid, test_data=test, output_dir=out)
    dt = time.time() - t

    after = {n_: p.detach() for n_, p in lm.named_parameters()}
    changed = [n_ for n_ in before if not torch.equal(before[n_], after[n_])]
    report("1c. after {} steps only the entity rows changed".format(steps), changed == ["transformer.wte.rows"],
           "changed: {}".format(changed))
    report("1d. frozen fingerprint unchanged (body, wpe, relation, special and unused GPT-2 rows)",
           m2.fingerprint(m2.frozen_tensors(lm)) == fp_before)
    rows_changed = int((before["transformer.wte.rows"] != after["transformer.wte.rows"]).any(1).sum())
    report("1e. entity rows that moved", rows_changed == ROWS[1] - ROWS[0], "{} of {}".format(rows_changed, ROWS[1] - ROWS[0]))

    ck_dir = os.path.join(out, "checkpoint-{}".format(steps))
    ck = torch.load(os.path.join(ck_dir, "rows.pt"), map_location="cpu")
    st = ck["optimizer"]["state"]
    report("1f. optimizer state only for the entity rows", len(st) == 1 and
           list(st.values())[0]["exp_avg"].shape == (ROWS[1] - ROWS[0], 768), "{} state entries".format(len(st)))
    groups = ck["optimizer"]["param_groups"]
    idx = list(st.keys())[0]
    wd = [g_["weight_decay"] for g_ in groups if idx in g_["params"]]
    report("1g. weight decay on the entity rows is 0.1", wd == [0.1], str(wd))
    report("1h. rows.pt holds the trained rows", torch.equal(ck["rows"], after["transformer.wte.rows"]))
    files = {f: os.path.getsize(os.path.join(ck_dir, f)) for f in os.listdir(ck_dir)}
    report("1i. checkpoint files", "rows.pt" in files and not any(f.endswith((".bin", ".safetensors")) for f in files),
           ", ".join("{} {:.1f} MB".format(f, s / 1e6) for f, s in sorted(files.items())))
    print("    {} steps in {:.0f} s ({:.2f} s/step incl. one eval and one predict); run dir {}".format(steps, dt, dt / steps, out))
    return out


def check_r3(body_dir, data_dir, early_dir=None):
    m = m2.build(data_dir)
    m2.setup(m, *ROWS, body_dir=None, rows_seed=0)
    lm = m.model.lm
    sd = body_from_file(body_dir)
    equal = [n for n, p in lm.named_parameters() if not n.startswith("transformer.wte.") and torch.equal(p, sd[n])]
    # LayerNorm weights start at 1 and biases at 0 in any fresh GPT-2, so they match only if M4's never moved
    report("3a. R3 body shares no tensor with M4", not equal, "equal: {}".format(equal))
    # R3's body is M4's step-0 init (same seed, same code path). Trained weights keep a trace of their init,
    # so R3 correlates with M4 a little at 300K and strongly at an early checkpoint.
    w = lm.transformer.h[0].mlp.c_fc.weight
    corr = {}
    for name, d in (("300K", body_dir), ("2K", early_dir)):
        if d and os.path.isdir(d):
            w4 = body_from_file(d)["transformer.h.0.mlp.c_fc.weight"]
            corr[name] = round(torch.corrcoef(torch.stack([w.flatten(), w4.flatten()]))[0, 1].item(), 4)
    report("3b. R3 body is a fresh init (layer-0 MLP weight std 0.02)", abs(w.std().item() - 0.02) < 1e-3,
           "std {:.4f}; correlation with M4 layer-0 MLP at {}".format(w.std().item(), corr))
    fp1 = m2.fingerprint(m2.frozen_tensors(lm))
    m_ = m2.build(data_dir)
    m2.setup(m_, *ROWS, body_dir=None, rows_seed=0)
    fp2 = m2.fingerprint(m2.frozen_tensors(m_.model.lm))
    report("3c. R3 body is reproducible from manual_seed 42", fp1 == fp2, fp1[:16])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--body", required=True, help="M4 checkpoint folder (weights)")
    ap.add_argument("--data_dir", default="data/composition.2000.200.9.0")
    ap.add_argument("--steps", type=int, default=200)
    args = ap.parse_args()
    body = os.path.expanduser(args.body)
    print("\n================ M2 CHECKS ================", flush=True)
    check_adamw_decay()
    check_r3(body, args.data_dir, os.path.join(os.path.dirname(body), "checkpoint-2000"))
    check_r1(body, args.data_dir, args.steps)
    print("ALL M2 CHECKS PASSED" if OK else "SOME M2 CHECKS FAILED")
    sys.exit(0 if OK else 1)


if __name__ == "__main__":
    main()
