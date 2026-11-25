# Project A code

Fork of [OSU-NLP-Group/GrokkedTransformer](https://github.com/OSU-NLP-Group/GrokkedTransformer) (Wang et al. 2024, arXiv 2405.15071) at commit `734ca65`.
Everything we added is in `project_a/`. The only upstream file changed is `main.py` (flags `--no_cuda`, `--freeze`, and for M2 `--train_rows`, `--load_body`, `--rows_seed`).

**Differences from the paper's setup:** PyTorch 2.1.2 instead of 1.13.1, CUDA 12.1 instead of 11.6, and the GPU model. The port needed no code change. Model code, hyperparameters, data recipe, dropout and checkpoint plan are unchanged. `equiv_check.py` compares the two PyTorch versions (see `PROJECT_LOG.md`).

## Data

| | |
|---|---|
| Script | `project_a/gen_composition.py` (port of `composition.ipynb`) |
| **Seed** | **42** (`np.random.seed(42)`, `random.seed(42)`) |
| Generated | 2026-11-16, all six ϕ values, into `data/composition.2000.200.<phi>/` |
| Used now | ϕ = 9.0 only |

Data is not in git. Regenerate it, then verify it against the committed fingerprints: `shasum -a 256 -c project_a/data_sha256sums.txt` (on Linux: `sha256sum -c`). The same seed gives byte-identical files on numpy 1.26 and 2.3. Each dataset folder also gets `stats.json` (counts).

Counts (same graph for every ϕ):

| | count |
|---|---|
| Entities / relations / vocabulary | 2,000 / 200 / 2,206 tokens |
| One-hop (atomic) facts | 40,000 = 38,000 ID + 2,000 OOD (95:5) |
| Two-hop facts with both hops ID | 721,638: 718,076 available for training, 3,562 held out |
| Two-hop facts with both hops OOD | 1,986 (the OOD test set) |
| Two-hop facts with one OOD hop | 76,376, dropped as in the notebook |
| Training set at ϕ = 9.0 | 382,000 = 40,000 one-hop + 342,000 two-hop |
| Test probes | 3,000 each of `id_atomic`, `train_inferred`, `test_inferred_iid`; 2,000 `ood_atomic`; 1,986 `test_inferred_ood` |

Two changes from the notebook, both for reproducibility:
1. The seed. The notebook sets none.
2. ID and OOD facts are listed in graph order. The notebook loops over a Python `set` of strings, and that order changes on every Python launch, so a seed alone would not make it repeatable.

## Things the upstream code does that are easy to miss

- **The model has 97.8M parameters, not ~57M.** The blocks are 57.5M. The token embedding table adds 40.3M, because upstream keeps all 50,257 GPT-2 word rows and appends our 2,206 tokens. The task uses 2,207 rows.
- **Embeddings are tied.** `lm_head.weight is transformer.wte.weight` is True at runtime. Freezing or training one does the same to the other.
- **`--max_steps` is not exact.** The loop only stops at the end of an epoch. At ϕ = 9.0 an epoch is 747 steps, so a 300K run ends at step 300,294. The last checkpoint is at 300,000.
- **Accuracy is only measured at checkpoints.** Each checkpoint folder gets `all_items.json` with the model's answers to the test probes.
- **Resuming:** pass the checkpoint folder as `--model_name_or_path`, without `--init_weights` and without a trailing slash (a trailing slash silently restarts the step counter at 0). `train.sh` handles this. Optimizer and scheduler state are restored. The data shuffle order, dropout randomness and the fp16 scaler are not, so a resumed run is equivalent but not bit-identical (`resume_check.py` shows this).
- **Dropout is on** (0.1, GPT-2's default). The upstream command does not pass `--no_dropout`.
- **Loss** is on the answer token and `</a>` only. The question tokens are masked with -100.

## Running

On the Mac (no GPU needed):
```bash
PY=/opt/anaconda3/envs/grok21/bin/python          # Python 3.10, torch 2.1.2 CPU, vendored packages (env `grok` = torch 1.13.1, kept for comparison)
$PY project_a/gen_composition.py                  # regenerate the data
$PY project_a/runtime_checks.py                   # tied embeddings, parameter count, loss mask, freezing
TINY=1 PYTHON=$PY bash project_a/smoke_test.sh    # 100 CPU steps: train, checkpoint, resume
```

On the GPU box (RunPod pod, On-Demand, one L40 or L40S; also fine: 4090, H100, any Ampere card; any recent PyTorch template; container disk 20 GB, volume 100 GB at `/workspace`).
**Not** RTX 5090, RTX PRO 6000, RTX PRO 4500, B200 or B300: those need torch 2.7 or newer, and setup refuses them.
The template's own Python and PyTorch are never used. `box_setup.sh` builds our own Python 3.10 + `torch==2.1.2+cu121` environment in `/root/grok/venv`.
The repo, data, checkpoints, logs, pip cache and Hugging Face login live under `/workspace`, because the container disk is wiped whenever the pod stops. The Python environment is the exception: it lives on the local disk (`/root/grok`), because `/workspace` is a network disk that is about 100 times slower for small files. After a restart, `box_setup.sh` rebuilds it (about 15 minutes). `project_a/env.sh` sets the paths; every script sources it.

```bash
# on the Mac
bash project_a/push_to_box.sh root@<ip> <port> ~/.ssh/<key>

# on the box
cd /workspace/MLP_KG
bash project_a/box_setup.sh                       # env, tmux, rsync; fails loudly unless Python 3.10, torch 2.1.2+cu121, supported GPU, fp16 pass, data intact
source project_a/env.sh                           # in every new shell: puts our Python first, caches under /workspace
python project_a/runtime_checks.py
bash project_a/smoke_test.sh                      # one epoch (747 steps) + resume + runtime checks
python project_a/resume_check.py                  # strict resume check with fp16
huggingface-cli login                             # Tolga, by hand, fine-grained WRITE token. Never in chat, never in a file here
python project_a/hf_upload.py --selftest          # 1 MB dummy file to TKJM552/mlp-kg-m4-checkpoints (must already exist)
bash project_a/launch_m4.sh                       # training + uploader, each in its own tmux session
python project_a/curve.py --dir saved_models/composition.2000.200.9.0_0.1_8    # accuracy table so far
python project_a/hf_upload.py --verify --dir saved_models/composition.2000.200.9.0_0.1_8   # after the run. Terminate the pod only if it says SAFE
```

**Disconnects.** Training and the uploader run inside `tmux` (a terminal that keeps running on the box). An SSH drop or a sleeping Mac does not affect them.
Reattach with `tmux attach -t m4` (training) or `tmux attach -t m4-upload` (uploader). Detach again with Ctrl-b, then d. Or just read the log: `tail -c 300 saved_models/composition.2000.200.9.0_0.1_8.log`.

**After a pod restart.** The container disk is wiped, so `tmux`, `rsync` and running processes are gone. `/workspace` is intact. Two commands bring the run back:
```bash
cd /workspace/MLP_KG && bash project_a/box_setup.sh     # reinstalls tmux and rsync, rebuilds the Python environment (~15 min)
bash project_a/launch_m4.sh resume                      # continues from the newest complete checkpoint, restarts the uploader
```
The Hugging Face login is kept (it is stored under `/workspace`).

**Uploader rules.** It is a separate process: a Hugging Face outage cannot stop training. A failed upload is retried every minute until it works. It never deletes local checkpoints; they stay on the pod until `--verify` passes and Tolga terminates the pod.

Continue a finished run towards 2M steps:
```bash
source project_a/env.sh; OUT=saved_models/composition.2000.200.9.0_0.1_8
tmux new-session -d -s m4 "OUT=$OUT RESUME_FROM=$OUT/checkpoint-300000 MAX_STEPS=2000000 bash project_a/train.sh > saved_models/resume.log 2>&1"
```

## Files

| File | What it does |
|---|---|
| `gen_composition.py` | Seeded data generation with sanity checks |
| `train.sh` | The one training command. Paper hyperparameters fixed, the rest from environment variables |
| `launch_m4.sh` | M4 run in tmux: 300K steps, checkpoints every 2K to 40K then every 10K. `resume` continues after a restart |
| `smoke_test.sh` | Short run + resume check. `TINY=1` for CPU |
| `runtime_checks.py` | Tied embeddings, parameter count, loss mask, checkpoint contents |
| `curve.py` | Accuracy per checkpoint, `curve.csv`, replication summary, steps per second |
| `resume_check.py` | Stops a resumed run before its first update and compares memory with the checkpoint files, exactly |
| `hf_upload.py` | Uploads each checkpoint to a private Hugging Face repo as it is saved; `--verify` checks all 46 afterwards |
| `token_ids.json` | Ids of the real tokens (entities, relations, `</a>`), for analysis |
| `freezing.py` | Freeze by component: `wte`, `wpe`, `attn`, `mlp`, `ln`. Also `main.py --freeze attn,mlp`. `freeze_rows`: train only some rows of the tied table (M2) |
| `m2.py`, `m2_run.sh` | M2: frozen body, train only entity rows. `BODY=<M4 checkpoint> bash project_a/m2_run.sh r1` (or `r2`, `r3`). Saves `rows.pt` only |
| `m2_checks.py` | M2 tests: frozen tensors bit-identical after training, tying, R3 body, AdamW decay |
| `m2_grad.py` | Exact gradient on every entity row for one batch at one M2 checkpoint (for L2). `--check` = finite differences |
| `m2_curves.py` | M2 loss and accuracy curves for several runs |
| `env.sh` | Paths: on the box, everything under `/workspace`. Does nothing on the Mac |
| `box_setup.sh`, `push_to_box.sh`, `constraints-torch21.txt` | GPU box setup. Provider-neutral: host, port and key are arguments |
| `equiv_check.py` | Old vs new PyTorch: same 20 training steps in both, compare losses and weights |
| `constraints.txt` | Pins of the old torch 1.13.1 env (`grok`), kept for comparison |
| `logs/` | One-page experiment logs. `TEMPLATE.md` is the blank form |
