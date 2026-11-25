"""M2: frozen body, train only the entity rows of the token table. Used by main.py --train_rows.

    R1: --load_body <M4 checkpoint-300000>, M4's graph
    R2: --load_body <M4 checkpoint-300000>, new graph (seed 43)
    R3: no --load_body: the body is the fresh init from --manual_seed (42), M4's graph

What setup() does, in order:
  1. (R1, R2) load the body weights from a model folder into the freshly built model. Weights only:
     main.py builds the model from "gpt2" with --init_weights, so upstream loads no optimizer and
     starts the step counter at 0 (loading a checkpoint folder directly would resume it).
  2. Re-initialise the trained rows: normal(0, 0.02), GPT-2's init, from their own generator
     (--rows_seed), so R1, R2 and R3 start from identical entity vectors.
  3. Split the table and freeze everything else (freezing.freeze_rows).
  4. Write <output_dir>/m2_info.json: body source and its sha256, a fingerprint of every frozen tensor,
     the rows' seed and the fingerprint of their initial values.

Checkpoints (save_rows replaces upstream save_model): <output_dir>/checkpoint-<step>/rows.pt with the
trained rows, their AdamW state and the scheduler state. Nothing else; the body is not saved again.
"""
import hashlib
import json
import os

import torch

from project_a.freezing import freeze_rows

INIT_STD = 0.02  # GPT-2 initializer_range


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fingerprint(tensors):
    """sha256 over the exact bytes of named tensors, in name order."""
    h = hashlib.sha256()
    for name in sorted(tensors):
        t = tensors[name].detach().cpu().contiguous()
        h.update(name.encode())
        h.update(str(tuple(t.shape)).encode())
        h.update(t.view(torch.uint8).numpy().tobytes() if t.numel() else b"")
    return h.hexdigest()


def frozen_tensors(lm):
    return {n: p for n, p in lm.named_parameters() if not p.requires_grad}


def load_body(lm, body_dir):
    """Load weights from body_dir/model.safetensors into lm (strict, apart from the tied lm_head)."""
    from safetensors.torch import load_file
    path = os.path.join(body_dir, "model.safetensors")
    sd = load_file(path)
    missing, unexpected = lm.load_state_dict(sd, strict=False)
    missing = [k for k in missing if k != "lm_head.weight" and not k.endswith(".attn.bias") and not k.endswith(".attn.masked_bias")]
    assert not missing and not unexpected, "body load: missing {} unexpected {}".format(missing, unexpected)
    assert lm.lm_head.weight is lm.transformer.wte.weight
    return path


def check_token_ids(tokenizer, start, end):
    ids = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "token_ids.json")))
    lo, hi = ids["entity_id_range"]
    assert (start, end) == (lo, hi + 1), "--train_rows {}:{} is not the entity range {}..{}".format(start, end, lo, hi)
    for tok, i in list(ids["entities"].items())[:5] + list(ids["entities"].items())[-5:]:
        assert tokenizer.convert_tokens_to_ids(tok) == i, (tok, i)


def build(data_dir, n_layer=8, manual_seed=42, use_cuda=False, extra_args=None):
    """A fresh model through the same Seq2SeqModel path and arguments as main.py / train.sh (for scripts)."""
    from simpletransformers.seq2seq import Seq2SeqModel
    with open(os.path.join(data_dir, "vocab.json")) as f:
        new_tokens = json.load(f)
    # main.py's model_args with train.sh's values (keep in step with main.py)
    args = {"reprocess_input_data": True,   # never reuse a cached dataset: R1 and R2 data have the same size
            "overwrite_output_dir": False, "max_seq_length": 10, "max_length": 10, "max_gen_length": None,
            "block_size": 10, "train_batch_size": 512, "eval_batch_size": 512, "gradient_accumulation_steps": 1,
            "learning_rate": 1e-4, "num_train_epochs": 20, "save_eval_checkpoints": False, "save_steps": 0,
            "use_multiprocessing": False, "output_dir": "output_dir/", "manual_seed": manual_seed, "fp16": False,
            "truncation": True, "dataloader_num_workers": 0, "use_multiprocessed_decoding": False,
            "save_best_model": False, "save_model_every_epoch": False, "save_epoch_interval": 0,
            "scheduler": "constant_schedule_with_warmup", "weight_decay": 0.1, "evaluate_during_training": False,
            "predict_during_training": False, "mlm": False, "warmup_steps": 2000, "max_steps": 0,
            "n_layer": n_layer, "n_inner": None, "n_head": None, "memory_dim": 1536}
    args.update(extra_args or {})
    ddp = {"local_rank": -1, "rank": -1, "gpu": None, "world_size": -1, "dist_url": "env://", "dist_backend": "nccl"}
    return Seq2SeqModel(model_type="gpt2", model_name="gpt2", args=args, ddp_args=ddp, new_tokens=new_tokens,
                        init_weights=True, use_cuda=use_cuda)


def rebuild(run_dir, data_dir, step=None, body_dir=None):
    """Model of an M2 run as it was at `step` (rows from checkpoint-<step>/rows.pt), on CPU.

    body_dir overrides the run's --load_body path (e.g. a run made on the pod, rebuilt on the Mac).
    Checks that the body is bit-identical to the one the run trained with (frozen_fingerprint).
    """
    info = json.load(open(os.path.join(run_dir, "m2_info.json")))
    a = info["args"]
    m = build(data_dir, n_layer=a["n_layer"], manual_seed=a["manual_seed"])
    start, end = info["train_rows"]
    if a["load_body"]:
        body_dir = body_dir or a["load_body"]
        sha = sha256_file(os.path.join(body_dir, "model.safetensors"))
        assert sha == info["body"]["model.safetensors sha256"], "body file differs from the run's"
    else:
        body_dir = None
    setup(m, start, end, body_dir=body_dir, rows_seed=info["rows_seed"])
    lm = m.model.lm
    got = fingerprint(frozen_tensors(lm))
    assert got == info["frozen_fingerprint"], "body differs from the run's body: {} vs {}".format(got, info["frozen_fingerprint"])
    if step is not None:
        ck = torch.load(os.path.join(run_dir, "checkpoint-{}".format(step), "rows.pt"), map_location="cpu")
        assert ck["train_rows"] == [start, end]
        with torch.no_grad():
            lm.transformer.wte.rows.copy_(ck["rows"])
    return m, info


def setup(seq2seq, start, end, body_dir=None, rows_seed=0, output_dir=None, args=None):
    lm = seq2seq.model.lm
    check_token_ids(seq2seq.lm_tokenizer, start, end)
    info = {"train_rows": [start, end], "rows_seed": rows_seed, "rows_init": "normal(0, {})".format(INIT_STD)}
    if body_dir:
        path = load_body(lm, body_dir)
        info["body"] = {"source": os.path.abspath(path), "model.safetensors sha256": sha256_file(path)}
    else:
        info["body"] = {"source": "random init, torch.manual_seed({}) (upstream --init_weights path)".format(
            seq2seq.args.manual_seed)}
    g = torch.Generator().manual_seed(rows_seed)
    with torch.no_grad():
        w = lm.transformer.wte.weight
        w[start:end] = torch.randn(end - start, w.shape[1], generator=g) * INIT_STD
    info["freeze"] = freeze_rows(lm, start, end)
    info["frozen_fingerprint"] = fingerprint(frozen_tensors(lm))
    info["rows_init_fingerprint"] = fingerprint({"rows": lm.transformer.wte.rows})
    if args is not None:
        info["args"] = vars(args)
    # The table has rows with no token (padding to a multiple of 8, id 52463). A random body (R3) can predict
    # one, and upstream's decode then crashes on None. Decode such ids to a placeholder: a wrong answer.
    tok = seq2seq.lm_tokenizer
    _id2tok = tok._convert_id_to_token
    tok._convert_id_to_token = lambda i: _id2tok(i) if _id2tok(i) is not None else "<no_token_{}>".format(i)
    seq2seq.save_model = lambda output_dir=None, optimizer=None, scheduler=None, model=None, results=None: \
        save_rows(seq2seq, output_dir, optimizer, scheduler)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
        with open(os.path.join(output_dir, "m2_info.json"), "w") as f:
            json.dump(info, f, indent=1, default=str)
    print("m2 setup:", json.dumps({k: v for k, v in info.items() if k != "args"}, default=str))
    return info


def _to_cpu(obj):
    if torch.is_tensor(obj):
        return obj.detach().cpu().clone()
    if isinstance(obj, dict):
        return {k: _to_cpu(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return type(obj)(_to_cpu(v) for v in obj)
    return obj


def save_rows(seq2seq, output_dir, optimizer, scheduler):
    emb = seq2seq.model.lm.transformer.wte
    os.makedirs(output_dir, exist_ok=True)
    step = int(os.path.basename(output_dir.rstrip("/")).split("-")[1])
    torch.save({
        "step": step,
        "train_rows": [emb.start, emb.end],
        "rows": emb.rows.detach().cpu().clone(),
        "optimizer": _to_cpu(optimizer.state_dict()) if optimizer is not None else None,
        "scheduler": scheduler.state_dict() if scheduler is not None else None,
    }, os.path.join(output_dir, "rows.pt"))
