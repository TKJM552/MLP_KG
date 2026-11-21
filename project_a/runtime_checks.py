"""Runtime checks before the long M4 run. Builds the model through the same code path as main.py.

    python project_a/runtime_checks.py                      # GPU if there is one, else CPU
    python project_a/runtime_checks.py --checkpoint <dir>   # also check a saved checkpoint

Checks: tied embeddings, parameter count per component, loss mask on one example,
freezing code, and (with --checkpoint) that optimizer and scheduler state were saved.
"""
import argparse
import json
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from simpletransformers.seq2seq import Seq2SeqModel  # noqa: E402
from simpletransformers.seq2seq.seq2seq_utils import preprocess_data_bart  # noqa: E402
from project_a.freezing import COMPONENTS, freeze, summary  # noqa: E402

DDP_OFF = {"local_rank": -1, "rank": -1, "gpu": None, "world_size": -1, "dist_url": "env://", "dist_backend": "nccl"}


def build(data_dir, n_layer, model_name="gpt2", init_weights=True):
    with open(os.path.join(data_dir, "vocab.json")) as f:
        new_tokens = json.load(f)
    return Seq2SeqModel(
        model_type="gpt2", model_name=model_name,
        args={"max_seq_length": 10, "max_length": 10, "block_size": 10, "n_layer": n_layer, "manual_seed": 42,
              "n_inner": None, "n_head": None, "memory_dim": 1536},
        ddp_args=DDP_OFF, new_tokens=new_tokens, init_weights=init_weights,
        use_cuda=torch.cuda.is_available(),
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="data/composition.2000.200.9.0")
    ap.add_argument("--n_layer", type=int, default=8)
    ap.add_argument("--checkpoint", default=None)
    args = ap.parse_args()

    ok = True
    m = build(args.data_dir, args.n_layer)
    lm = m.model.lm
    print("\n================ RUNTIME CHECKS ================")
    print("torch", torch.__version__, "| cuda:", torch.cuda.is_available(),
          "|", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu")

    # 1. tied embeddings
    tied = lm.lm_head.weight is lm.transformer.wte.weight
    print("[{}] tied embeddings: lm_head.weight is transformer.wte.weight -> {}".format("ok" if tied else "FAIL", tied))
    ok &= tied

    # 2. parameter count
    s = summary(lm)
    total = sum(v["params"] for v in s.values())
    vocab_rows, d = lm.transformer.wte.weight.shape
    used_rows = len(json.load(open(os.path.join(args.data_dir, "vocab.json")))) + 1  # +1: <|endoftext|> is the pad token
    print("parameters (a tied tensor is counted once):")
    for c in COMPONENTS:
        print("    {:5s} {:>12,}".format(c, s[c]["params"]))
    print("    total {:>12,}".format(total))
    print("    without token embeddings (the '57M body'): {:,}".format(total - s["wte"]["params"]))
    print("    embedding table: {} rows x {}. Rows the task uses: {}. Unused GPT-2 word rows: {} ({:,} params)".format(
        vocab_rows, d, used_rows, vocab_rows - used_rows, (vocab_rows - used_rows) * d))
    print("    config: n_layer={} n_embd={} n_head={} n_positions={}".format(
        lm.config.n_layer, lm.config.n_embd, lm.config.n_head, lm.config.n_positions))

    # 3. loss mask on one two-hop example: only the answer and </a> carry loss
    m.args.max_length = 10
    ex = preprocess_data_bart(("<e_0><r_0><r_1>", "<e_0><r_0><r_1><e_5></a>", m.lm_tokenizer, m.args))
    labels = ex["lm_labels"].tolist()
    mask_ok = labels[:3] == [-100] * 3 and all(x != -100 for x in labels[3:5]) and labels[5:] == [-100] * 5
    print("[{}] loss mask: ids={} labels={}".format("ok" if mask_ok else "FAIL", ex["target_ids"].tolist(), labels))
    ok &= mask_ok

    # 4. freezing code
    freeze(lm, ["attn", "mlp"])
    s2 = summary(lm)
    fr_ok = (s2["attn"]["trainable"] == 0 and s2["mlp"]["trainable"] == 0
             and s2["wte"]["trainable"] == s2["wte"]["params"] and lm.lm_head.weight.requires_grad)
    freeze(lm, [])
    fr_ok &= all(p.requires_grad for p in lm.parameters())
    print("[{}] freezing code".format("ok" if fr_ok else "FAIL"))
    ok &= fr_ok

    # 5. checkpoint contents
    if args.checkpoint:
        ck = args.checkpoint.rstrip("/")
        files = sorted(os.listdir(ck))
        sizes = {f: os.path.getsize(os.path.join(ck, f)) for f in files}
        print("checkpoint {}: {:.2f} GB".format(ck, sum(sizes.values()) / 1e9))
        for f in files:
            print("    {:28s} {:>8.1f} MB".format(f, sizes[f] / 1e6))
        has = "optimizer.pt" in files and "scheduler.pt" in files
        print("[{}] optimizer.pt and scheduler.pt saved".format("ok" if has else "FAIL"))
        ok &= has
        if has:
            opt = torch.load(os.path.join(ck, "optimizer.pt"), map_location="cpu")
            sch = torch.load(os.path.join(ck, "scheduler.pt"), map_location="cpu")
            steps = {int(v["step"]) for v in opt["state"].values() if "step" in v}
            want = int(ck.split("-")[-1])
            # With fp16 the loss scaler skips an update when gradients overflow (normal, mostly in the first steps).
            # The scheduler still counts that step, so the optimizer's count can be lower than the checkpoint step.
            skipped = want - max(steps) if steps else None
            st_ok = len(steps) == 1 and 0 <= skipped <= max(10, want // 100) and sch["last_epoch"] == want
            print("[{}] scheduler step {} = checkpoint step {}; optimizer updates {} ({} skipped by the fp16 loss scaler)".format(
                "ok" if st_ok else "FAIL", sch["last_epoch"], want, sorted(steps), skipped))
            ok &= st_ok
        m2 = build(args.data_dir, args.n_layer, model_name=ck, init_weights=False)
        tied2 = m2.model.lm.lm_head.weight is m2.model.lm.transformer.wte.weight
        same_shape = m2.model.lm.transformer.wte.weight.shape == lm.transformer.wte.weight.shape
        print("[{}] reloaded checkpoint: tied={} same embedding shape={}".format(
            "ok" if tied2 and same_shape else "FAIL", tied2, same_shape))
        ok &= tied2 and same_shape

    print("================ {} ================".format("ALL CHECKS PASSED" if ok else "SOME CHECKS FAILED"))
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
