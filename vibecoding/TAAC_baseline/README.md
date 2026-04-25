# PCVRHyFormer Baseline — Code Explanation Report

This document explains the baseline model under `baseline_run_001/` for the Tencent Advertising Algorithm Competition. The task is **Post-Click Conversion Rate (PCVR)** prediction: given user features, item (ad) features, and multiple historical behavior sequences, predict whether the user will convert after a click.

The baseline implements a hybrid Transformer named **PCVRHyFormer** that mixes tabular (non-sequence) features with multi-domain sequence modeling via cross-attention and a "RankMixer"-style token-boosting block.

---

## 1. File Layout

| File | Role |
|------|------|
| `model.py` | All neural-network components and the top-level `PCVRHyFormer`. |
| `dataset.py` | Parquet streaming `IterableDataset`, schema parsing, time bucketing. |
| `train.py` | CLI entrypoint: argument parsing, data loading, model construction. |
| `trainer.py` | Training loop, dual optimizers, validation, checkpointing, early stop. |
| `utils.py` | Helpers (e.g., `sigmoid_focal_loss`, EarlyStopping). |
| `run.sh` | Launch script with the active hyperparameter configuration. |
| `ns_groups.json` | Semantic feature-grouping config used by `GroupNSTokenizer` (optional). |

---

## 2. Models / Classes in Use

All component classes live in `model.py`. References use `file:line`.

### Top-level model
- `PCVRHyFormer` (model.py:1192) — main model: tokenize tabular features → embed sequences → query generation → stacked HyFormer blocks → classifier.

### NS (Non-Sequence) Tokenizers — convert tabular features into a small set of tokens
- `GroupNSTokenizer` (model.py:988) — groups discrete features by ID and projects each group into one NS token; group definitions come from `ns_groups.json`.
- `RankMixerNSTokenizer` (model.py:1070) — concatenates all embeddings, splits into N equal chunks, and projects each chunk independently. Active config uses this.

### Attention / Positional encoding
- `RotaryEmbedding` (model.py:25) — precomputes RoPE cos/sin tables.
- `RoPEMultiheadAttention` (model.py:116) — multi-head self-attention with optional RoPE; uses `F.scaled_dot_product_attention`.
- `CrossAttention` (model.py:243) — queries cross-attend to sequence tokens; configurable LayerNorm modes.

### Building blocks
- `SwiGLU` (model.py:99) — gated linear unit (`x1 * SiLU(x2)`).
- `RankMixerBlock` (model.py:314) — parameter-free token mixing (via reshape/transpose) + per-token FFN; modes: `full`, `ffn_only`, `none`.

### Sequence encoders (pluggable per HyFormer block)
- `SwiGLUEncoder` (model.py:502) — attention-free SwiGLU + residual.
- `TransformerEncoder` (model.py:544) — Pre-LN Transformer with RoPE self-attention + FFN.
- `LongerEncoder` (model.py:616) — adaptive top-K compression: cross-attention if `L > top_k`, else self-attention; optional causal mask.
- `create_sequence_encoder` (model.py:811) — factory returning one of the above.

### Query / orchestrator
- `MultiSeqQueryGenerator` (model.py:414) — for each sequence domain: concat NS tokens with mean-pooled sequence, then independent FFNs produce `num_queries` query tokens per domain.
- `MultiSeqHyFormerBlock` (model.py:850) — one block:
  1. Sequence evolution (per-domain encoder)
  2. Query decoding (per-domain cross-attention)
  3. Token fusion + RankMixer boosting on the concatenated token set.

---

## 3. Architecture Diagram

```
Inputs
 ├─ user_int_feats, user_dense_feats
 ├─ item_int_feats, item_dense_feats
 └─ seq_a, seq_b, seq_c, seq_d  (+ lengths, time buckets)
        │
        ▼
 ┌──────────────────────────────────────────┐
 │ NS Tokenizer (Group | RankMixer)         │  → NS tokens (B, num_ns, D)
 │ Sequence Embedding + TimeBucket Embedding│  → seq tokens per domain (B, L_i, D)
 └──────────────────────────────────────────┘
        │
        ▼
 MultiSeqQueryGenerator  → query tokens per domain (B, num_queries, D)
        │
        ▼
 ┌──────────────────────────────────────────┐
 │  MultiSeqHyFormerBlock × num_hyformer_blocks
 │   ├─ Sequence Encoder (SwiGLU/Transformer/Longer)
 │   ├─ CrossAttention (queries ← sequences)
 │   └─ RankMixerBlock (token mixing + FFN)
 └──────────────────────────────────────────┘
        │
        ▼
 Concat all query tokens → MLP projection → Classifier → logits (B, action_num)
        │
        ▼
 BCE / Focal Loss
```

---

## 4. Function & Class Definitions

### `dataset.py`
- `FeatureSchema` (dataset.py:43) — maps feature IDs to `(offset, length)` slices in flattened tensors.
- `PCVRParquetDataset` (dataset.py:135) — `IterableDataset` over Parquet shards; reads via Arrow record batches with pre-allocated NumPy buffers.
- `PCVRParquetDataset._load_schema` (dataset.py:272) — parses `schema.json` into a `FeatureSchema`.
- `PCVRParquetDataset._convert_batch` (dataset.py:505) — converts an Arrow batch into the model input dict; bucketizes time deltas via `BUCKET_BOUNDARIES` (65 buckets).
- `get_pcvr_data` (dataset.py:672) — factory returning train/valid `DataLoader`s; supports row-group-based train/valid splits.

### `train.py`
- `build_feature_specs` (train.py:27) — builds `(vocab_size, offset, length)` tuples from `FeatureSchema`, used to size embedding tables.
- `parse_args` (train.py:41) — full CLI with environment-variable overrides.
- `main` (train.py:208) — load data → load `ns_groups.json` (or default singletons) → build `PCVRHyFormer` → instantiate `PCVRHyFormerRankingTrainer` → `trainer.train()`.

### `trainer.py`
- `PCVRHyFormerRankingTrainer.__init__` (trainer.py:38) — sets up the **dual optimizers** (Adagrad for sparse embeddings, AdamW for dense parameters), loss, metrics.
- `PCVRHyFormerRankingTrainer.train` (trainer.py:289) — outer loop over epochs/steps, with optional step-level validation, early stopping, and sparse-parameter cold restart.
- `PCVRHyFormerRankingTrainer._train_step` (trainer.py:402) — forward, loss, backward, gradient clipping (`max_norm=1.0`), optimizer step.
- `PCVRHyFormerRankingTrainer.evaluate` (trainer.py:430) — validation pass; reports AUC and binary log-loss.
- `PCVRHyFormerRankingTrainer._handle_validation_result` (trainer.py:218) — checkpoint persistence + EarlyStopping update.
- `PCVRHyFormerRankingTrainer._write_sidecar_files` (trainer.py:128) — copies `schema.json`, `ns_groups.json`, `train_config.json` next to `model.pt`.

### `utils.py`
- `sigmoid_focal_loss` (utils.py:260) — focal loss with configurable `alpha`, `gamma`; selectable via `--loss_type focal`.
- EarlyStopping helper (used by trainer).

---

## 5. Data Flow

```
Parquet shards (+ schema.json)
        │
        ▼  PCVRParquetDataset._convert_batch
Tensor dict per batch:
  user_int_feats   : (B, user_int_dim)
  user_dense_feats : (B, user_dense_dim)
  item_int_feats   : (B, item_int_dim)
  item_dense_feats : (B, item_dense_dim)
  seq_{a,b,c,d}    : (B, S_per_domain, L_i)
  seq_*_len        : (B,)
  seq_*_time_bucket: (B, L_i)   # 65 discretized buckets
  label            : (B,)
        │
        ▼  PCVRHyFormer.forward (model.py:1634)
1. NS Tokenize user/item integer feats          → (B, num_ns, D)
2. Embed sequences + add time-bucket embeddings → (B, L_i, D) per domain
3. MultiSeqQueryGenerator                       → (B, num_queries, D) per domain
4. for _ in num_hyformer_blocks:
       Sequence encoder → CrossAttention(queries ← seq) → RankMixer
5. Concat queries → MLP → Classifier            → logits (B, action_num)
        │
        ▼
Loss (BCE or Focal) → backward → dual-optimizer step
```

---

## 6. Training Procedure

- **Dual optimizers**
  - Sparse (embedding tables): `Adagrad`, default `lr=0.05`, `weight_decay=0.0`.
  - Dense (everything else): `AdamW`, default `lr=1e-4`, `betas=(0.9, 0.98)`.
- **Loss** (selected by `--loss_type`, train.py:138)
  - `bce` (default): `F.binary_cross_entropy_with_logits`.
  - `focal`: `sigmoid_focal_loss` (utils.py:260).
- **Gradient clipping**: `max_norm=1.0` (trainer.py:422).
- **Scheduler**: none — constant LRs.
- **Validation**: end of every epoch; optionally every `--eval_every_n_steps` steps. Metrics: AUC (sklearn) and binary log-loss.
- **Early stopping**: `patience=5` epochs without AUC improvement.
- **Sparse cold-restart**: after epoch N, embeddings whose vocab > `seq_id_threshold` are re-initialized and their Adagrad state is rebuilt — a regularization trick (trainer.py:355).
- **Checkpointing**: best-AUC checkpoint saved as `model.pt` plus sidecar `schema.json`, `ns_groups.json`, `train_config.json`. Naming: `global_step{N}.layer={L}.head={H}.hidden={D}[.best_model]`.
- **Distributed**: not configured — single-device training.

---

## 7. Key Hyperparameters (defaults from `train.py`)

| Flag | Default | Meaning |
|------|--------:|---------|
| `--d_model` | 64 | Backbone hidden dim. |
| `--emb_dim` | 64 | Per-embedding-table dim. |
| `--num_queries` | 1 | Query tokens per sequence domain. |
| `--num_hyformer_blocks` | 2 | Stacked HyFormer block depth. |
| `--num_heads` | 4 | Attention heads. |
| `--hidden_mult` | 4 | FFN expansion multiplier. |
| `--dropout_rate` | 0.01 | Base dropout (seq-id dropout = 2×). |
| `--seq_top_k` | 50 | Compression length for `LongerEncoder`. |
| `--rank_mixer_mode` | `full` | `full` / `ffn_only` / `none`. |
| `--emb_skip_threshold` | 0 | Skip embeddings for vocab above this. |
| `--seq_id_threshold` | 10000 | Threshold for extra dropout / cold-restart. |
| `--batch_size` | 256 | Mini-batch size. |
| `--num_epochs` | 999 | Hard upper bound; early-stop usually fires sooner. |
| `--patience` | 5 | Early-stopping patience. |
| `--num_workers` | 16 | DataLoader workers. |

---

## 8. `run.sh` — Active Configuration

The active command in `run.sh`:

```bash
python3 train.py \
    --ns_tokenizer_type rankmixer \
    --user_ns_tokens 5 \
    --item_ns_tokens 2 \
    --num_queries 2 \
    --ns_groups_json "" \
    --emb_skip_threshold 1000000 \
    --num_workers 8
```

Flag-by-flag:
- `--ns_tokenizer_type rankmixer` — use `RankMixerNSTokenizer` (concat-then-split) instead of group-based.
- `--user_ns_tokens 5`, `--item_ns_tokens 2` — produce 5 user NS tokens + 2 item NS tokens (7 total).
- `--num_queries 2` — 2 query tokens per sequence domain.
- `--ns_groups_json ""` — disable group config (RankMixer doesn't need it).
- `--emb_skip_threshold 1000000` — features with vocab > 1M get zero vectors instead of an embedding table (memory saver).
- `--num_workers 8` — 8 DataLoader workers.

A commented alternative in `run.sh` uses `--ns_tokenizer_type group` with `ns_groups.json`; that path requires `num_queries=1` to satisfy a `d_model` divisibility constraint of `RankMixerBlock`'s `full` mode.

---

## 9. `ns_groups.json`

Defines **semantic groupings** for the `GroupNSTokenizer` alternative path. Schema:

```json
{
  "user_ns_groups": { "U1": [fid, ...], "U2": [...], ... },
  "item_ns_groups": { "I1": [fid, ...], "I2": [...], ... }
}
```

The shipped file declares 7 user groups (U1–U7) and 4 item groups (I1–I4); when `GroupNSTokenizer` is active, each group becomes one NS token. **Not used by the active RankMixer config** — it is loaded only when `--ns_tokenizer_type group` and `--ns_groups_json <path>` are set.

Constraint when using `group` mode + `rank_mixer_mode=full`: the total token count
`T = num_queries × num_sequences + num_ns` must divide `d_model`.

---

## 10. Loss Functions

| `--loss_type` | Implementation | Notes |
|---------------|----------------|-------|
| `bce` (default) | `F.binary_cross_entropy_with_logits` | Standard binary classification loss. |
| `focal` | `sigmoid_focal_loss` (utils.py:260) | Configurable `alpha` / `gamma` to down-weight easy negatives — useful for the highly imbalanced PCVR target. |

---

## 11. Summary of Design Patterns

- **Modular sequence encoders** — swap `SwiGLUEncoder` / `TransformerEncoder` / `LongerEncoder` per block via a single factory.
- **Two-track optimization** — Adagrad on giant sparse embeddings, AdamW on dense weights.
- **Cold-restart regularization** — periodically re-initialize high-cardinality embeddings.
- **Optional RoPE** — improves positional awareness in self-attention.
- **Pre-allocated NumPy buffers** in the dataset for high-throughput Parquet streaming.
- **Hybrid token set** — small NS-token summary of tabular features fused with sequence tokens through cross-attention and RankMixer-style token mixing.
