# MLP_KG

This repository investigates whether grokked transformers separate factual knowledge from multi-hop reasoning, and what form the stored Knowledge Graph takes inside the MLP weights. It is built on a clean fork of [`OSU-NLP-Group/GrokkedTransformer`](https://github.com/OSU-NLP-Group/GrokkedTransformer) (Wang et al., 2024, [`arXiv:2405.15071`](https://arxiv.org/abs/2405.15071), commit `734ca65`), with PyTorch 2.x and CUDA 12–13 compatibility fixes in the vendored `transformers/` and `simpletransformers/` directories.

## The task

All experiments use the synthetic two-hop KG composition benchmark from Wang et al. (2024). Each randomly sampled graph has 2,000 entities, 200 relations, and 40,000 one-hop atomic facts (out-degree 20 per entity), split 95% ID (38,000) and 5% OOD (2,000). Two-hop inferred facts are sampled at ratio $\phi = 9.0$ (`342,000` two-hop pairs alongside the `40,000` atomic facts in `train.json`). We train an 8-layer GPT-2 (`n_head=12`, `d_model=768`, 97.8M parameters, tied `wte`/`lm_head`) from scratch with AdamW (`weight_decay=0.1`).

One upstream quirk is worth noting before reading any loss curves: `valid.json` is identical to `test_inferred_ood`, carried over verbatim from `composition.ipynb`. Validation loss tracks OOD two-hop failure rather than held-out IID generalization.

## Main findings

Full numbers, per-checkpoint tables, and provenance hashes live in [PROJECT_LOG.md](PROJECT_LOG.md) and the six experiment logs under `logs/`.

| Experiment | Target KG | Steps | Held-out IID | Notes |
| --- | --- | ---: | ---: | --- |
| `M4` (baseline) | `seed 42` | 300K | `98.43%` | `0.24%` OOD; Layer-5 bridge circuit replicated |
| `M2-R1` (frozen M4 body, train 2K entity rows) | `seed 42` | 100K | `99.73%` | Peak `99.80%`; `100.0%` (`2,000/2,000`) 1-to-1 NN recovery |
| `M2-R2` (frozen M4 body, train 2K entity rows) | `seed 43` | 100K | `2.13%` | `41.80%` 1-hop; fails 2-hop transfer |
| `M2-R3` (frozen random body, train 2K entity rows) | `seed 42` | 100K | `0.97%` | `1.73%` 1-hop |
| `M3-R2` (frozen M4 attn + `ln_1` + `wpe`) | `seed 43` | 100K | `95.50%` | Outpaces scratch M4 (`88.37%` at 100K) |
| `M3-R3` (frozen random attn + `ln_1` + `wpe`) | `seed 43` | 100K | `22.27%` | Still slowly rising (`11.03%` at 40K to `22.27%` at 100K) |
| `M3-inv-R2` (frozen M4 MLPs + `ln_2`/`ln_f` + `wte`) | `seed 43` | 100K | `2.47%` | Memorizes `99.97%` `train_inferred`, fails IID |
| `M3-inv-R3` (frozen random MLPs + `ln_2`/`ln_f` + `wte`) | `seed 43` | 100K | `2.80%` | Matches `M3-inv-R2` on IID |
| `M4-MP` (`mp_wd=1.0`, explicit full-KG MP) | `seed 42` | 150K | `96.90%` | Separate branch; `88.17%` at `mp_wd=0.1`, `95.07%` for M4 |

### Baseline replication and frozen-body recovery (M4, M2)

Our `seed 42` baseline (`M4`) memorizes the training splits by 12K steps and groks held-out two-hop IID composition to `98.43%` at 300K, while `test_inferred_ood` stays at `0.24%`. The Layer-5 bridge circuit from Wang et al. replicates across checkpoints: Layer-5 `r2` logit-lens MRR climbs from `0.002` at 12K to `0.988` at 300K, and causal `mrr_drop` at $S[5, r_1]$ grows nearly 10x from `0.068` to `0.631`.

In M2, we freeze 98.43% of M4's parameters (`96.25M`) and retrain only the 2,000 tied entity rows (`1.54M` parameters) from a fresh random initialization (`rows_seed=0`) for 100K steps. On the same `seed 42` graph (`R1`), the model matches M4's 300K accuracy by 5K steps, peaks at `99.80%` IID (86K), and finishes at `99.73%`. The retrained entity vectors recover `100.0%` (`2,000/2,000`) 1-to-1 nearest-neighbor identity against M4 at `0.854` mean cosine (`~31.3°`). On a fresh `seed 43` KG independently sampled from the same distribution (`R2`), held-out IID stalls at `2.13%` (even though 1-hop reaches `41.80%`), and a frozen random body (`R3`) gets `0.97%`. M4's body is tightly bound to the `seed 42` graph, so re-indexing entity embeddings alone cannot carry two-hop reasoning to a new graph.

### Attention transfers, MLPs hold the graph (M3, M3-inv)

To locate which weights bind the model to `seed 42`, we split the freeze on the fresh `seed 43` KG for 100K steps. Freezing M4's attention blocks, `ln_1`, and `wpe` while retraining MLPs and task `wte` (`M3-R2`) reaches `95.50%` IID, ahead of full M4 from scratch at 100K (`88.37%`). Keeping the same trainable setup with frozen random attention (`M3-R3`) reaches `22.27%`.

Freezing the other side gives the opposite outcome: keeping M4's MLPs, `ln_2`/`ln_f`, and `wte` fixed while training attention (`M3-inv-R2`) memorizes `99.97%` of `train_inferred` on `seed 43`, yet gets only `2.47%` IID. Frozen random MLPs and `wte` (`M3-inv-R3`) land at the same `2.80%`.

![M3 and M3-inv learning curves on seed 43](results/figures/m3_double_dissociation_curves.png)

Four caveats apply here. `M3` has roughly 2x as many trainable parameters as `M3-inv` (`39.48M` vs. `19.70M`), `M3-inv` freezes MLPs and `wte` jointly rather than one at a time, each arm uses a single seed, and `M3-R3` is still slowly rising at 100K (`11.03%` at 40K, `16.57%` at 80K, `22.27%` at 100K). Even accounting for those limits, grokked attention transfers compositional routing to the new `seed 43` graph while grokked MLPs and `wte` do not.

### What the Knowledge Graph looks like inside the MLPs

Probing `M4` across `12K`, `40K`, `110K`, and `300K` steps shows a two-stage MLP store: `MLP_2..4` compute Hop 1 and `MLP_5..7` compute Hop 2, bridged by `L5` attention. On strictly matched `fixed_300k_pairs` (`N=100`), position-1 activation patching drops from `82%` at `L4` to `5%` after `L5`.

At `L4`, incoming ID edges `(h, r1) -> b` collapse onto a compressed ~78-D canonical node-prototype manifold (PCA participation ratio drops from `152.5` to `77.7`, with `99.5%` 2,000-way leave-one-out 1-NN accuracy). Over grokking, cosine alignment between the `L4` prototype and the unembedding `wte` drops from `0.725` to `0.436`. That leaves a large off-unembedding component for `L5` attention to read. Exact closed-form MLP Jacobians rule out both a TransE translation (`0.07%` 1-NN) and a single global linear matrix $W_r$ per relation (`1.5%` 1-NN). `MLP_4` is a sparse, local, rank-~40 `(h, r)`-specific piecewise-linear lookup that projects onto that shared node manifold.

OOD composition fails through a double miss. On `OOD-ID` paths, Hop 1 lands at only `3.5%` 1-NN to the `L4` ID manifold (and resolves about two layers late), missing the `L5` attention bridge. On `ID-OOD` paths, the bridge entity arrives cleanly at position 2, yet `MLP_5..7` fails to retrieve the tail `t`.

![MLP-KG geometry and exact Jacobians across grokking](results/figures/mlp_kg_step3_geometry.png)

To test whether this prototype manifold drives two-hop predictions, we applied rank-1 ROME edits using strictly 1-hop prompts and checked exact top-1 flips (`t -> t'` out of 52,464 tokens) on downstream 2-hop queries:

- Standard cross-entropy ROME in `MLP_4.c_proj` edits the 1-hop fact to `100%` yet flips `0.0%` of downstream 2-hop answers, because its update aligns with the unembedding (`cos = 0.665`) and misses the off-unembedding bridge directions.
- Targeting the 1-hop `L4` entity prototype in `MLP_4.c_proj` flips `98.5%` (`133/135`) of shared-`r2` paths and `99.88%` (`802/803`) of non-shared-`r2'` paths at `300K` (vs. `15.6%` at `12K`), with `0/10,000` unrelated 1-hop breakages and `2/9,850` unrelated 2-hop breakages.
- Pure 1-hop Hop-2 edits in `[MLP_6, 7]` propagate to `55.7%` under a scale-matched natural margin and `82.5%` under a fixed margin, with `0/10,000` unrelated 1-hop breakages and `0.00%` `same-r2, diff-b` bleed.
- The same causal edit replicates on the fresh `seed 43` graph in `M3-R2@100K`. Under frozen M4 attention, Hop-1 handoff shifts earlier to `MLP_2`, where the 1-hop prototype edit flips `99.25%` (`132/133`) of shared-`r2` paths and `99.51%` (`815/819`) of non-shared-`r2'` paths, with `0/9,650` (`0.00%`) unrelated 2-hop breakages.

![Causal rank-1 ROME edits on M4@300K vs M4@12K](results/figures/mlp_kg_step2_causal_edits.png)

### Separate branch: explicit full-KG message passing (M4-MP)

In a separate gradient-dynamics branch, we decoupled the 2,000 entity rows from minibatch backprop and updated them solely through an explicit full-KG message-passing loop over all 382,000 training edges every 100 body steps (`mp_every=100`, giving 1,500 entity updates over 150K body steps). With `mp_wd=0.1` (10x weaker cumulative decay on entities), IID reaches `88.17%` at 150K. Matching cumulative entity weight decay (`mp_wd=1.0`) brings IID to `96.90%` at 150K, ahead of standard M4's `95.07%` at the same step. Entity norms compress radially while effective rank stays flat.

## Repository layout and logs

```text
.
├── PROJECT_LOG.md          # Master index of verified results, manifests, and figure table
├── logs/                   # Experiment write-ups (6 logs covering M4, M2, M3, M4-MP, Steps 1-3)
├── rerun/                  # Data generation, training wrappers, local verifiers, probes, plotting
├── results/                # Tracked CSV/JSON metrics, dataset manifests, and figures/
├── main.py                 # Training entry point (modified from upstream for M2/M3/M3-inv hooks)
├── transformers/           # Vendored transformers==4.37.0.dev0 (PyTorch 2.x / modern deps fixes)
└── simpletransformers/     # Vendored simpletransformers==0.64.3 (PyTorch 2.x / freeze fixes)
```

Experiment logs:

1. [M4 clean rerun ($\phi = 9.0$) and Wang et al. circuit replication](logs/2026-12-02-m4-phi9-and-circuit.md)
2. [M2 frozen-body entity-only intervention (R1, R2, R3)](logs/2026-12-03-m2-frozen-body.md)
3. [M3 and M3-inv asymmetric component dissociation on seed 43](logs/2026-12-06-m3-and-m3-inv.md)
4. [M4-MP explicit full-KG message passing (`mp_wd=0.1` and `mp_wd=1.0`)](logs/2026-12-10-m4-explicit-mp.md)
5. [MLP-KG localization, ID vs. OOD microscope, and causal rank-1 ROME edits (Steps 1–2)](logs/2026-12-10-mlp-kg-localization-and-edits.md)
6. [MLP-KG geometry, exact Jacobians, and cross-graph replication on M3-R2 (Step 3)](logs/2026-12-12-mlp-kg-geometry-and-m3.md)

## Reproducing the experiments

Install the vendored packages without overwriting your existing PyTorch/CUDA build (see [rerun/COLAB_SETUP.md](rerun/COLAB_SETUP.md) for Colab and Hugging Face checkpoint-sync details):

```bash
pip install --no-deps --no-build-isolation -e ./transformers -e ./simpletransformers
pip install huggingface-hub tensorboard
```

Generate the deterministic `seed 42` and `seed 43` datasets (SHA-256 hashes can be checked against `results/manifests/`):

```bash
python rerun/gen_data.py --seed 42 --phi 9.0
python rerun/gen_data.py --seed 43 --phi 9.0
```

Train the baseline (`M4`), frozen-body (`M2`), component-dissociation (`M3`, `M3-inv`), and explicit message-passing (`M4-MP`) runs:

```bash
# M4 baseline (300K steps, seed 42)
python rerun/train_m4.py \
  --data_dir data/composition.2000.200.9.0_seed42 \
  --output_dir saved_models/m4_seed42_phi9.0_wd0.1_L8

M4_CKPT=saved_models/m4_seed42_phi9.0_wd0.1_L8/checkpoint-300000

# M2 frozen-body arms (100K steps, 2,000 tied entity rows only)
python rerun/train_m2.py --run_name R1 --load_body "$M4_CKPT" \
  --data_dir data/composition.2000.200.9.0_seed42 --output_dir saved_models/m2/R1 --rows_seed 0
python rerun/train_m2.py --run_name R2 --load_body "$M4_CKPT" \
  --data_dir data/composition.2000.200.9.0_seed43 --output_dir saved_models/m2/R2 --rows_seed 0
python rerun/train_m2.py --run_name R3 \
  --data_dir data/composition.2000.200.9.0_seed42 --output_dir saved_models/m2/R3 --rows_seed 0

# M3 (frozen attention + ln_1 + wpe) and M3-inv (frozen MLPs + ln_2/ln_f + wte) on seed 43
python rerun/train_m3.py --run_name R2 --load_body "$M4_CKPT" \
  --data_dir data/composition.2000.200.9.0_seed43 --output_dir saved_models/m3_R2 --m3_init_seed 0
python rerun/train_m3.py --run_name R3 \
  --data_dir data/composition.2000.200.9.0_seed43 --output_dir saved_models/m3_R3 --m3_init_seed 0
python rerun/train_m3_inv.py --run_name R2 --load_body "$M4_CKPT" \
  --data_dir data/composition.2000.200.9.0_seed43 --output_dir saved_models/m3_inv_R2 --m3_init_seed 0
python rerun/train_m3_inv.py --run_name R3 \
  --data_dir data/composition.2000.200.9.0_seed43 --output_dir saved_models/m3_inv_R3 --m3_init_seed 0

# M4-MP explicit full-KG message passing (150K steps, matched cumulative entity decay)
python rerun/train_m4_mp.py \
  --data_dir data/composition.2000.200.9.0_seed42 \
  --output_dir saved_models/m4_mp_wd1.0 \
  --max_steps 150000 --mp_every 100 --mp_wd 1.0
```

Run the entity-alignment and MLP-KG analysis scripts against saved checkpoints:

```bash
python rerun/m2_entity_alignment.py \
  --m4_safetensors "$M4_CKPT/model.safetensors" \
  --m2_root saved_models/m2 \
  --m2_info_json results/m2/R1/m2_info.json \
  --step 100000 \
  --save_path results/m2/entity_row_alignment.json

python rerun/mlp_kg_localize.py \
  --data_dir data/composition.2000.200.9.0_seed42 \
  --ckpt_dir saved_models/m4_seed42_phi9.0_wd0.1_L8 \
  --steps 12000 40000 110000 300000 \
  --save_path results/mlp_kg/step1_localize.json

python rerun/mlp_kg_edit.py \
  --data_dir data/composition.2000.200.9.0_seed42 \
  --ckpt_dir saved_models/m4_seed42_phi9.0_wd0.1_L8 \
  --steps 300000 12000 \
  --save_path results/mlp_kg/step2_edit.json

python rerun/mlp_kg_geometry.py \
  --data_dir_seed42 data/composition.2000.200.9.0_seed42 \
  --data_dir_seed43 data/composition.2000.200.9.0_seed43 \
  --m4_ckpt_dir saved_models/m4_seed42_phi9.0_wd0.1_L8 \
  --m4_steps 12000 40000 110000 300000 \
  --m3_pt_path saved_models/m3_R2/checkpoint-100000/m3_trainable.pt \
  --save_path results/mlp_kg/step3_geometry_and_m3.json
```

You can regenerate every figure in `results/figures/` from the tracked JSON and CSV files without downloading model checkpoints:

```bash
python rerun/plot_results.py
python rerun/plot_m3_results.py
python rerun/plot_m4_mp_results.py
python rerun/plot_mlp_kg_steps12.py
python rerun/plot_mlp_kg_step3.py
```

## Upstream codebase and citation

This project builds on [`OSU-NLP-Group/GrokkedTransformer`](https://github.com/OSU-NLP-Group/GrokkedTransformer) (commit `734ca65`). If you use the upstream task, training code, or circuit methodology, cite Wang et al. (2024):

```bibtex
@inproceedings{wang2024grokked,
    title={Grokked Transformers are Implicit Reasoners: A Mechanistic Journey to the Edge of Generalization},
    author={Boshi Wang and Xiang Yue and Yu Su and Huan Sun},
    booktitle={The Thirty-eighth Annual Conference on Neural Information Processing Systems},
    year={2024},
    url={https://arxiv.org/pdf/2405.15071}
}
```
