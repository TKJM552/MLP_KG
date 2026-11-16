# Project A code

Fork of [OSU-NLP-Group/GrokkedTransformer](https://github.com/OSU-NLP-Group/GrokkedTransformer) (Wang et al. 2024, arXiv 2405.15071) at commit `734ca65`.
Everything we added is in `project_a/`. The only upstream file changed is `main.py` (two new flags: `--no_cuda`, `--freeze`).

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
PY=/opt/anaconda3/envs/grok/bin/python            # Python 3.10, torch 1.13.1 CPU, vendored packages
$PY project_a/gen_composition.py                  # regenerate the data
$PY project_a/runtime_checks.py                   # tied embeddings, parameter count, loss mask, freezing
TINY=1 PYTHON=$PY bash project_a/smoke_test.sh    # 100 CPU steps: train, checkpoint, resume
```

On the GPU box (vast.ai, Ampere GPU: A100, A6000 or 3090; image `pytorch/pytorch:1.13.1-cuda11.6-cudnn8-runtime`; at least 100 GB disk):
```bash
bash project_a/push_to_vast.sh <port> <host>      # from the Mac
bash project_a/vast_setup.sh                      # on the box: install, check GPU and data
bash project_a/smoke_test.sh                      # one epoch (747 steps) + resume + runtime checks
python project_a/resume_check.py                  # strict resume check with fp16 on the GPU
huggingface-cli login                             # Tolga, by hand, with a WRITE token. Never put the token in a file here
export HF_REPO=TKJM552/mlp-kg-m4-checkpoints      # private model repo, created on first use
bash project_a/launch_m4.sh                       # the 300K-step M4 run + checkpoint uploader, in the background
python project_a/hf_upload.py --verify --dir saved_models/composition.2000.200.9.0_0.1_8   # after the run, before destroying the box
python project_a/curve.py --dir saved_models/composition.2000.200.9.0_0.1_8    # accuracy table so far
```

Continue a run (for example towards 2M steps):
```bash
OUT=saved_models/composition.2000.200.9.0_0.1_8 RESUME_FROM=$OUT/checkpoint-300000 MAX_STEPS=2000000 \
  nohup bash project_a/train.sh > saved_models/resume.log 2>&1 &
```

## Files

| File | What it does |
|---|---|
| `gen_composition.py` | Seeded data generation with sanity checks |
| `train.sh` | The one training command. Paper hyperparameters fixed, the rest from environment variables |
| `launch_m4.sh` | M4 run: 300K steps, checkpoints every 2K to 40K then every 10K |
| `smoke_test.sh` | Short run + resume check. `TINY=1` for CPU |
| `runtime_checks.py` | Tied embeddings, parameter count, loss mask, checkpoint contents |
| `curve.py` | Accuracy per checkpoint, `curve.csv`, replication summary, steps per second |
| `resume_check.py` | Stops a resumed run before its first update and compares memory with the checkpoint files, exactly |
| `hf_upload.py` | Uploads each checkpoint to a private Hugging Face repo as it is saved; `--verify` checks all 46 afterwards |
| `token_ids.json` | Ids of the real tokens (entities, relations, `</a>`), for analysis |
| `freezing.py` | Freeze by component: `wte`, `wpe`, `attn`, `mlp`, `ln`. Also `main.py --freeze attn,mlp` |
| `vast_setup.sh`, `push_to_vast.sh`, `constraints.txt` | GPU box setup |
| `logs/` | One-page experiment logs. `TEMPLATE.md` is the blank form |
