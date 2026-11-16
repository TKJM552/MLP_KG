# Project A: M4 training kickoff (brief for Claude Code)

Written 2026-11-11 from a planning chat with Tolga. Read this whole file before doing anything.
Tolga's style: short sentences, no flattery, push back if something doesn't make sense, explain jargon in plain English.

## Background
- Goal: find where facts live (MLP vs attention vs embeddings) in a grokked transformer, and test whether training acts like message passing. Informal collaboration with Yihong Chen (Oxford).
- Full context lives in Tolga's wiki: `~/Documents/llm-wiki`. Read `wiki/projects/mlp-to-knowledge-graph.md` (Project A hub) and `wiki/sources/src-2024-05-grokked-transformers.md`. Follow the wiki's `CLAUDE.md` if you edit it. Do not copy code into the wiki.
- Base: Wang et al. 2024, "Grokked Transformers are Implicit Reasoners" (arXiv 2405.15071). Code: https://github.com/OSU-NLP-Group/GrokkedTransformer
- The model variants are M1 (frozen, analysis only), M2 (freeze body, train embeddings), M3 (freeze attention, train embeddings + MLP), M4 (train everything). This task is **M4 only**.

## Hard facts (checked)
- Wang's checkpoint and data links (OneDrive) return 404. No mirror. Regenerate the data and train from scratch.
- The repo pins `torch==1.13.1+cu116`, plus vendored `transformers` and `simpletransformers` (install both with `pip install -e`). Python <= 3.10.
- `composition.ipynb` uses only numpy and tqdm. It sets **no random seed**. It builds 2000 entities and 200 relations, with 20 outgoing relations per entity, and holds out 5% of atomic facts as OOD. It writes one dataset per ϕ in [18.0, 12.6, 9.0, 7.2, 5.4, 3.6], named `composition.2000.200.<phi>`.
- Paper hyperparameters: GPT-2 style, 8 layers, 768 dimensions, 12 heads, AdamW, lr 1e-4, batch 512, weight decay 0.1, 2000 warm-up steps, constant schedule after warm-up.
- Loss is only on target tokens: the prefix is masked with -100 in `simpletransformers/seq2seq/seq2seq_utils.py`.
- Input and output embeddings are tied by default (read in the code, not yet confirmed at runtime).
- The repo has no freezing code. `--no_mlp` and `--share_mlp` flags exist.
- Checkpoint flags in `main.py`: `--save_step` (regular interval), `--save_step_dense` plus `--save_step_dense_interval` (extra saves every N steps up to step X; the default interval is 2000).

## Decisions already made by Tolga (do not reopen without a reason)
1. Compute: vast.ai, on an **Ampere GPU** (A100, A6000 or 3090). CUDA 11.6 does not support 4090 or H100. Keep the repo's pinned versions. Port to modern PyTorch only if Tolga asks.
2. Dataset: ϕ = 9.0 (the value used for the paper's circuit analysis, Fig. 4). ϕ is the number of training two-hop facts divided by the number of ID atomic facts.
3. First run: **300K steps**, saving optimizer state, so it can be extended towards 2M later. The constant learning rate makes resuming clean.
4. Tied embeddings, as in the repo. If Yihong later wants M2 untied, M4 will be retrained untied.

## Steps
Steps 1, 2 and 8 need no GPU: do them on Tolga's Mac first. Steps 3, 4, 6 and 7 need the rented GPU. Tolga rents it himself; ask him for SSH access when the no-GPU steps are done. Before he rents, write the setup and launch scripts so paid GPU time is not spent on writing code.

1. **Clone and read.** Clone the repo into a new code folder. (Tolga: pick the folder; this is Project A's code repo.) Read `main.py`, `composition.ipynb`, `eval_qa.py` and the training loop in `simpletransformers/simpletransformers/seq2seq/seq2seq_model.py`.
2. **Seeded data.** Make a copy of `composition.ipynb` (or a script) that sets `np.random.seed(...)` and `random.seed(...)` at the top. Record the seed in a README. Generate all six ϕ datasets, but only ϕ = 9.0 is used now. Sanity-check the counts: about 40K atomic facts, with 95:5 ID:OOD.
3. **Environment on vast.ai.** Use an image such as `pytorch/pytorch:1.13.1-cuda11.6-cudnn8-runtime`. Install the vendored packages. Run a ~200-step smoke test.
4. **Runtime checks before the long run:**
   - `model.lm_head.weight is model.transformer.wte.weight` should be True (tied embeddings).
   - The parameter count should be about 57-60M.
   - Optimizer state is saved with each checkpoint. Check that resuming from a checkpoint works.
5. **Checkpoint schedule (confirmed by Tolga, 2026-11-16).** Every 2K steps up to 40K (catches the memorisation phase), then every 10K steps to 300K. That's about 50 checkpoints at roughly 0.7 GB each with optimizer state, or about 35 GB total. Later analysis (M1, gradient-based message-passing tests, and M2/M3 starting from the M4 body) needs these snapshots.
6. **Launch M4** using the README command with the decisions above: `--max_steps 300000`, `--weight_decay 0.1`, `--n_layer 8`, `--fp16`, `--init_weights`, `--add_tokens`, plus the checkpoint flags. Log train accuracy, ID test accuracy and OOD test accuracy over steps.
7. **Replication check.** Expect training accuracy near 100% early (around 14K steps at ϕ = 7.2 in the paper, probably sooner at 9.0). ID test accuracy should rise much later, to near-perfect. OOD should stay near 0%. If ID hasn't grokked by 300K, report it; don't silently extend.
8. **While M4 trains (no Yihong input needed):**
   - Write generic freezing code (set `requires_grad=False` by component: embeddings, attention, MLP, LayerNorm). It is needed for M2/M3 later.
   - Create the one-page experiment log template Yihong asked for: date, hypothesis, setup, expected, observed, gut feeling. Fill it in for this run.

## Waiting on Yihong (don't decide these)
- Should M2 untie embeddings? (This affects whether M4 is retrained.)
- Do M2 and M3 start from the trained M4 body?
- Which falsifiable test of "training is message passing" (L2) to run.
- Which localisation method to use (edge patching is Claude's current lean, not a decision).

## When done
Report back to Tolga with: the seed, dataset stats, the runtime check results, GPU type, cost per hour, steps per second, and the grokking curve. Add a dated `**Tolga:**`/result note to the wiki's Project A page following the wiki's CLAUDE.md, including a link to the code repo.
