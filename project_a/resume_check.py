"""Strict resume check. Goes through the real training code, stops it just before the first resumed update,
and compares what is in memory with what is in the checkpoint files.

    python project_a/resume_check.py          # tiny data, ~1 minute on CPU; uses the GPU (with fp16) if there is one

Run A: train from scratch for 10 steps, save at step 5. Record which examples each step trained on.
Run B: resume from A's step-5 checkpoint, exactly as train.sh does. Stop before the first update.

Exact checks: model weights, AdamW running averages and step counts, optimizer settings, scheduler step.
Then: is the data order restored? (Compare B's first batch with the batch A used at step 6.)
"""
import hashlib
import json
import os
import shutil
import sys
import tempfile

import pandas as pd
import torch
from safetensors.torch import load_file

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from simpletransformers.seq2seq import Seq2SeqModel, seq2seq_model  # noqa: E402

DDP_OFF = {"local_rank": -1, "rank": -1, "gpu": None, "world_size": -1, "dist_url": "env://", "dist_backend": "nccl"}
SAVE_AT, BATCH, N_TRAIN = 5, 64, 640   # 640 / 64 = 10 steps per epoch


class StopBeforeFirstUpdate(Exception):
    pass


def build(model_name, out, vocab, init_weights):
    cuda = torch.cuda.is_available()
    return Seq2SeqModel(
        model_type="gpt2", model_name=model_name, ddp_args=DDP_OFF, new_tokens=vocab,
        init_weights=init_weights, use_cuda=cuda,
        args={  # same values as project_a/train.sh
            "max_seq_length": 10, "max_length": 10, "block_size": 10, "train_batch_size": BATCH, "eval_batch_size": BATCH,
            "learning_rate": 1e-4, "gradient_accumulation_steps": 1, "save_steps": SAVE_AT, "output_dir": out,
            "manual_seed": 42, "fp16": cuda, "scheduler": "constant_schedule_with_warmup", "weight_decay": 0.1,
            "warmup_steps": 2000, "max_steps": 2 * SAVE_AT - 1, "n_layer": 8, "n_inner": None, "n_head": None,
            "memory_dim": 1536, "overwrite_output_dir": True, "reprocess_input_data": True, "mlm": False,
            "evaluate_during_training": False, "save_eval_checkpoints": False, "use_multiprocessing": False,
        },
    )


def record_batches(m, store):
    """Record a fingerprint of every batch the model trains on."""
    orig = m._get_inputs_dict

    def wrapped(batch):
        if m.model.training:
            store.append(hashlib.sha256(batch["target_ids"].numpy().tobytes()).hexdigest()[:12])
        return orig(batch)
    m._get_inputs_dict = wrapped


def main():
    data_dir = "data/composition.2000.200.9.0"
    vocab = json.load(open(os.path.join(data_dir, "vocab.json")))
    train = json.load(open(os.path.join(data_dir, "train.json")))
    train_df = pd.DataFrame(train[:N_TRAIN // 2] + train[-N_TRAIN // 2:])[["input_text", "target_text"]]
    tmp = tempfile.mkdtemp(prefix="resume_check_")
    ok = True
    try:
        # ---------------- run A ----------------
        a_batches = []
        A = build("gpt2", os.path.join(tmp, "A"), vocab, init_weights=True)
        record_batches(A, a_batches)
        A.train_model(train_data=train_df, output_dir=os.path.join(tmp, "A"))
        ckpt = os.path.join(tmp, "A", "checkpoint-{}".format(SAVE_AT))
        saved_opt = torch.load(os.path.join(ckpt, "optimizer.pt"), map_location="cpu")
        saved_sch = torch.load(os.path.join(ckpt, "scheduler.pt"), map_location="cpu")
        saved_w = load_file(os.path.join(ckpt, "model.safetensors"))
        dropout = {k: getattr(A.model.lm.config, k) for k in ("attn_pdrop", "embd_pdrop", "resid_pdrop")}
        del A

        # ---------------- run B: resume, stop before the first update ----------------
        captured = {}
        orig_step = torch.optim.AdamW.step
        orig_sched = seq2seq_model.get_constant_schedule_with_warmup

        def stop_step(self, *a, **k):
            captured["optimizer"] = self
            raise StopBeforeFirstUpdate()

        def keep_sched(*a, **k):
            captured["scheduler"] = orig_sched(*a, **k)
            return captured["scheduler"]

        b_batches = []
        B = build(ckpt, os.path.join(tmp, "B"), vocab, init_weights=False)
        record_batches(B, b_batches)
        torch.optim.AdamW.step = stop_step
        seq2seq_model.get_constant_schedule_with_warmup = keep_sched
        try:
            B.train_model(train_data=train_df, output_dir=os.path.join(tmp, "B"))
            raise RuntimeError("training finished without an optimizer step")
        except StopBeforeFirstUpdate:
            pass
        finally:
            torch.optim.AdamW.step = orig_step
            seq2seq_model.get_constant_schedule_with_warmup = orig_sched

        print("\n================ STRICT RESUME CHECK ================")
        print("device:", B.device, "| fp16:", B.args.fp16)

        def report(name, good, detail=""):
            nonlocal ok
            ok &= bool(good)
            print("[{}] {} {}".format("ok" if good else "FAIL", name, detail))

        # 1. model weights
        live_w = {k: v.detach().cpu() for k, v in B.model.lm.state_dict().items()}
        bad = [k for k, v in saved_w.items() if not torch.equal(v, live_w[k])]
        report("model weights equal the checkpoint file exactly", not bad, "({} tensors)".format(len(saved_w)))
        report("embeddings still tied after reload", B.model.lm.lm_head.weight is B.model.lm.transformer.wte.weight)

        # 2. optimizer state
        live_opt = captured["optimizer"].state_dict()
        n_tensors, mism = 0, []
        for idx, st in saved_opt["state"].items():
            for key, val in st.items():
                n_tensors += 1
                lv = live_opt["state"][idx][key]
                same = torch.equal(val, lv.cpu()) if torch.is_tensor(val) else val == lv
                if not same:
                    mism.append((idx, key))
        report("AdamW running averages (exp_avg, exp_avg_sq) and step counts equal the file exactly",
               not mism and len(live_opt["state"]) == len(saved_opt["state"]),
               "({} values over {} parameter tensors)".format(n_tensors, len(saved_opt["state"])))
        steps = {int(st["step"]) for st in live_opt["state"].values()}
        report("AdamW step count is {}".format(SAVE_AT), steps == {SAVE_AT}, str(sorted(steps)))
        report("optimizer settings (lr, betas, eps, weight decay, parameter grouping) equal the file",
               live_opt["param_groups"] == saved_opt["param_groups"],
               "lr={:.3g}".format(live_opt["param_groups"][0]["lr"]))

        # 3. scheduler
        live_sch = captured["scheduler"].state_dict()
        report("scheduler step equals the file", live_sch["last_epoch"] == saved_sch["last_epoch"] == SAVE_AT
               and live_sch["_step_count"] == saved_sch["_step_count"], "(step {})".format(live_sch["last_epoch"]))

        # 4. randomness: reported, not pass/fail
        print("\n--- randomness (reported, not a pass/fail check) ---")
        same_batch = b_batches[0] == a_batches[SAVE_AT]
        print("data order restored on resume: {}".format("YES" if same_batch else "NO"))
        print("    batch A trained on at step {}: {}   first batch B trains on: {}".format(SAVE_AT + 1, a_batches[SAVE_AT], b_batches[0]))
        print("dropout is on during training: {}".format(dropout))
        print("checkpoint files: {}".format(sorted(os.listdir(ckpt))))
        print("    no random-number state and no fp16 scaler state is saved, so dropout masks are not restored either.")
        print("================ {} ================".format("STATE RESTORED EXACTLY" if ok else "SOME CHECKS FAILED"))
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
