# Google Colab Setup & Execution Guide (M4 + M2 Clean Rerun)

## 1. PyTorch 2.x + Modern Colab Compatibility Summary

The upstream Wang et al. (2024) repository vendors `transformers==4.37.0.dev0` (with custom GPT-2 flags) and `simpletransformers==0.64.3`. Tested locally on **Python 3.11 + PyTorch 2.15.0 + NumPy 2.4.6 + tokenizers 0.23.3 + huggingface-hub 2.5.0 + datasets 5.2.0 + pandas 3.1.2**, the codebase runs cleanly on modern Colab GPUs (PyTorch 2.x + CUDA 12.x, Python 3.10–3.12) **without downgrading PyTorch or creating a custom conda/venv**.

Minimal compatibility fixes applied in this clean repo:
1. `transformers/src/transformers/dependency_versions_table.py` & `transformers/setup.py`: removed outdated upper bounds `<0.19` on `tokenizers` and `<1.0` on `huggingface-hub` so vendored `transformers` installs cleanly via `pip install --no-deps -e ./transformers`.
2. `simpletransformers/simpletransformers/seq2seq/seq2seq_model.py`:
   - Uses modern `torch.amp.autocast("cuda")` / `torch.amp.GradScaler("cuda")` with fallback to `torch.cuda.amp`.
   - Wraps `torch.load(..., weights_only=False)` for PyTorch 2.6+ compatibility when loading `optimizer.pt`, `scheduler.pt`, `scaler.pt`, and `rows.pt`.
   - Filters optimizer parameter groups by `p.requires_grad` (critical so frozen M2 body weights are never decayed by AdamW).
   - Fixes exact `max_steps` termination, trailing-slash checkpoint resume parsing, CSV history preservation on resume, `UnboundLocalError` when `evaluate_during_training=False`, and avoids downloading 548MB pretrained GPT-2 weights when `--init_weights` is set.
   - Adds safe decoding (`_safe_decode_ids`) for padded/unmapped vocab IDs (`>= len(tokenizer)`, e.g., token ID `52463`) so R3 random frozen bodies never crash during generation.

---

## 2. One-Cell Colab Environment Setup

```bash
# 1. Clone repo (replace with your GitHub URL once pushed)
git clone <YOUR_CLEAN_RERUN_REPO_URL> clean_rerun
cd clean_rerun

# 2. Install vendored packages without overwriting Colab's CUDA PyTorch
pip install --no-deps --no-build-isolation -e ./transformers -e ./simpletransformers
pip install -q huggingface-hub tensorboard

# 3. Authenticate with Hugging Face (private checkpoint backup repo)
export HF_REPO="<your-username>/<private-repo-name>"
export HF_TOKEN="<your-hf-write-token>"   # or run: huggingface-cli login

# 4. Generate deterministic seed-42 (M4/R1/R3) and seed-43 (R2) datasets
python rerun/gen_data.py --seed 42 --phi 9.0
python rerun/gen_data.py --seed 43 --phi 9.0

# 5. Verify dataset SHA-256s match local manifests
cat data/composition.2000.200.9.0_seed42/manifest.json
cat data/composition.2000.200.9.0_seed43/manifest.json
```

---

## 3. Running M4 (8-Layer GPT-2, 300K Steps, 46 Checkpoints)

Fresh start or automatic resume (local first, then automatic download from private HF repo after a Colab disconnect):

```bash
python rerun/train_m4.py \
  --data_dir data/composition.2000.200.9.0_seed42 \
  --output_dir saved_models/m4_seed42_phi9.0_wd0.1_L8 \
  --hf_repo "$HF_REPO" \
  --hf_prefix m4 \
  --resume \
  --prune_local
```

> Omit `--prune_local` if you have plenty of Colab disk (~40+ GB free for 46 full checkpoints). With `--prune_local`, heavy weight/optimizer binaries from older **verified-uploaded** checkpoints are removed while ALWAYS keeping the newest checkpoint, the final 300K checkpoint, and every checkpoint's `all_items.json`.

### M4 Accuracy Curves & Circuit Replication

```bash
# Aggregate all 5 splits across all checkpoints
python rerun/eval_curves.py \
  --run_dir saved_models/m4_seed42_phi9.0_wd0.1_L8

# Paper circuit replication (logit lens + causal tracing) on selected checkpoints
python rerun/circuit_eval.py \
  --data_dir data/composition.2000.200.9.0_seed42 \
  --run_dir saved_models/m4_seed42_phi9.0_wd0.1_L8 \
  --steps 10000 40000 100000 200000 300000 \
  --num_examples 300 \
  --save_path saved_models/m4_seed42_phi9.0_wd0.1_L8/circuit_results.json
```

---

## 4. Running M2 Frozen-Body Arms (R1, R2, R3 — 100K Steps, 80 Lightweight Checkpoints Each)

Let `M4_CKPT=saved_models/m4_seed42_phi9.0_wd0.1_L8/checkpoint-300000` (or fetch from HF via `python rerun/hf_sync.py resume --remote_run_prefix m4 --output_dir saved_models/m4_seed42_phi9.0_wd0.1_L8`).

```bash
# R1: Grokked M4 frozen body + seed-42 graph
python rerun/train_m2.py \
  --run_name R1 \
  --load_body "$M4_CKPT" \
  --data_dir data/composition.2000.200.9.0_seed42 \
  --output_dir saved_models/m2_R1 \
  --rows_seed 0 \
  --hf_repo "$HF_REPO" \
  --hf_prefix m2_R1 \
  --resume

# R2: Grokked M4 frozen body + fresh seed-43 graph
python rerun/train_m2.py \
  --run_name R2 \
  --load_body "$M4_CKPT" \
  --data_dir data/composition.2000.200.9.0_seed43 \
  --output_dir saved_models/m2_R2 \
  --rows_seed 0 \
  --hf_repo "$HF_REPO" \
  --hf_prefix m2_R2 \
  --resume

# R3: Fresh random seed-42 frozen body + seed-42 graph
python rerun/train_m2.py \
  --run_name R3 \
  --data_dir data/composition.2000.200.9.0_seed42 \
  --output_dir saved_models/m2_R3 \
  --rows_seed 0 \
  --hf_repo "$HF_REPO" \
  --hf_prefix m2_R3 \
  --resume

# Aggregate curves for all three M2 arms
for arm in R1 R2 R3; do
  python rerun/eval_curves.py --run_dir "saved_models/m2_${arm}"
done
```
