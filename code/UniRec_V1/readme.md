# KDD Cup 2026 TAAC — PCVRHyFormer 改进版

本仓库基于官方 Baseline（PCVRHyFormer）进行了三项针对性改进，涵盖数据预处理、损失函数和模型架构三个维度。

---

## 目录

- [改动说明](#改动说明)
  - [1. dataset.py — seq_a 稀疏序列压缩](#1-datasetpy--seq_a-稀疏序列压缩)
  - [2. trainer.py + train.py — 类别不平衡损失函数](#2-trainerpy--trainpy--类别不平衡损失函数)
  - [3. model.py + train.py — UniRECBlock 双向 NS↔S 交叉注意力](#3-modelpy--trainpy--unirecblock-双向-ns↔s-交叉注意力)
- [模型整体流程](#模型整体流程)
  - [数据流](#数据流)
  - [PCVRHyFormer 网络结构](#pcvrhyformer-网络结构)
  - [Block 内部结构对比](#block-内部结构对比)
- [训练启动命令示例](#训练启动命令示例)
- [关键超参数速查](#关键超参数速查)

---

## 改动说明

### 1. `dataset.py` — seq_a 稀疏序列压缩

**文件**：`dataset.py`，`_convert_batch` 方法

**问题**：`domain_a`（对应 `seq_a`）是一条稀疏行为序列，0 代表"该时刻无行为"而非填充符。原始序列中位数长度约为 578，但真正有效的非零位置仅约 23 个（约 4% 非零率）。若将全部 578 个位置都送入 Attention，约 95% 的 Token 是纯噪声，既浪费计算资源，也会稀释有效信息。

**改动**：在 `_convert_batch` 的 OOB 检查之后、写入 `result[domain]` 之前，插入稀疏压缩逻辑：

1. 对每个用户，对所有 sideinfo 字段做 OR（`np.any(out[i] != 0, axis=0)`），得到每个位置是否有效；
2. 取非零位置的前 `max_len` 个（序列按 新→旧 存储，无需排序，前面的即为最近行为）；
3. 用 Fancy Indexing（总是返回副本）将有效位置原地覆写到 `out[i, :, :keep]`，其余置零；
4. 重新计算 `lengths[i] = keep`；
5. 将保留的索引存入 `valid_indices_per_user`，供时间戳对齐步骤使用，确保 `ts_padded[i]` 与压缩后的 `out[i]` 对齐。

**效果**：`seq_a` 的有效 Token 数从 ~578 压缩到 ~23（上限为 `max_len`），建议设置 `--seq_max_lens seq_a:64`。

---

### 2. `trainer.py` + `train.py` — 类别不平衡损失函数

**文件**：`trainer.py`（`__init__` 与 `_train_step`）、`train.py`（新增 CLI 参数）

**问题**：数据集正样本率约 12.4%，负样本率约 87.6%，严重不平衡。原始 BCE 不加权会导致梯度被负样本主导，Focal Loss 的 `focal_alpha` 默认值 0.1 也配错了方向。

**改动**：

| 项目 | Baseline | 改进后 |
|------|----------|--------|
| `focal_alpha` 默认值 | `0.1` | `0.875`（≈负样本率） |
| BCE `pos_weight` | 无 | `pos_weight ≈ 7.0`（负样本率/正样本率）|
| CLI 参数 | 无 `--pos_weight` | 新增 `--pos_weight`，默认 `7.0` |

`_train_step` 中 BCE 路径：

```python
pw = torch.tensor([self.pos_weight], device=logits.device, dtype=logits.dtype)
loss = F.binary_cross_entropy_with_logits(logits, label, pos_weight=pw)
```

**向后兼容**：`trainer.py` 中 `pos_weight` 默认 `1.0`（不加权），`train.py` 中 CLI 默认 `7.0`；设置 `--pos_weight 1.0` 可恢复原始行为。

---

### 3. `model.py` + `train.py` — `UniRECBlock` 双向 NS↔S 交叉注意力

**文件**：`model.py`（新增 `UniRECBlock` 类，约 200 行）、`train.py`（新增 `--block_type` 参数）

**问题**：Baseline 的 `MultiSeqHyFormerBlock` 中，NS Token 通过 RankMixer 的无参 Token Mixing 被动更新，无法主动从行为序列中读取信息；序列 Token 也不会获得 NS Token 的反馈。

**改动**：实现 `UniRECBlock`，每层执行四步（全部使用 Pre-LN + 残差）：

```
Step 1 — S 自注意力：每条序列独立运行自己的 Encoder
                      (B, L_i, D) → (B, L_i', D)

Step 2 — NS per-token FFN：Nns 个独立的 LN + FFN，无权重共享
                            (B, Nns, D) → (B, Nns, D)

Step 3a — NS←S 交叉注意力：ns_tokens 作 Q，seq_tokens_i 作 KV
Step 3b — S←NS 交叉注意力：seq_tokens_i 作 Q，ns_tokens 作 KV

向量门控 g = σ(W · [h_S ; h_NS ; h_S⊙h_NS])  ∈ ℝ^D
        ns+ = g × mean_seq(Δ_NS)
    seq_i += (1-g) × Δ_S_i

Step 4 — Q Token 交叉注意力：从更新后的 seq tokens 中解码
```

**`--block_type` 切换**：

```bash
# 使用原始 Baseline Block
python train.py --block_type hyformer

# 使用新 UniRECBlock
python train.py --block_type unirec
```

两个 Block 类同时保留，接口完全一致，便于消融实验。`UniRECBlock` 无 Token Mixing 步骤，因此**不受** `d_model % T == 0` 的整除约束。

---

## 模型整体流程

### 数据流

```
Parquet 文件 (*.parquet + schema.json)
        │
        ▼
FeatureSchema 解析
  ├── user_int_schema    (离散用户特征)
  ├── item_int_schema    (离散物品特征)
  ├── user_dense_schema  (连续用户特征)
  ├── item_dense_schema  (连续物品特征)
  └── seq_domains        {seq_a, seq_b, seq_c, seq_d}
        │
        ▼
_convert_batch (Arrow RecordBatch → PyTorch Tensor)
  ├── 整数特征 OOB 裁剪
  ├── seq_a 稀疏压缩 ← [改进1]
  │     OR 找非零位置 → 截取前 max_len 个 → 重算 seq_len
  ├── 时间戳 → 时间桶 (BUCKET_BOUNDARIES 分段)
  └── 返回 ModelInput(user_int, item_int, user_dense, item_dense,
                        seq_data, seq_lens, seq_time_buckets)
```

### PCVRHyFormer 网络结构

```
ModelInput
    │
    ├─ user_int_feats  ──► UserNSTokenizer ──────────────────┐
    │    (Embedding + GroupProj / RankMixerProj)             │
    ├─ user_dense_feats ► Linear + LN ─────────────────────►  NS Tokens
    ├─ item_int_feats  ──► ItemNSTokenizer ─────────────────►  (B, Nns, D)
    └─ item_dense_feats ► Linear + LN ─────────────────────┘
    
    ├─ seq_{a,b,c,d}  ──► Embedding (per feature) + Linear+LN
    │    + time_bucket ──► Embedding → add to seq tokens
    │                      → Seq Tokens (B, L_i, D)
    
    ▼
MultiSeqQueryGenerator
    NS Tokens → (per-sequence Linear) → Q Tokens (B, Nq, D) × S

    ▼
┌──────────────────────────────────────────────────────────┐
│  HyFormer Block × num_hyformer_blocks                    │
│                                                          │
│  选项 A: MultiSeqHyFormerBlock (--block_type hyformer)   │
│    S Encoder → RankMixerBlock (Token Mixing + NS FFN)    │
│    → Q CrossAttention                                    │
│                                                          │
│  选项 B: UniRECBlock (--block_type unirec) ← [改进3]    │
│    S Encoder → NS per-token FFN                          │
│    → 双向 NS↔S CrossAttention + 向量门控                 │
│    → Q CrossAttention                                    │
└──────────────────────────────────────────────────────────┘

    ▼
Q Tokens concat → Linear + LN → d_model
    ▼
MLP Head (2层) → logit (B, 1)
    ▼
Loss (BCE with pos_weight / Focal Loss) ← [改进2]
```

### Block 内部结构对比

| 步骤 | MultiSeqHyFormerBlock | UniRECBlock |
|------|-----------------------|-------------|
| S 编码 | 序列 Encoder（相同） | 序列 Encoder（相同） |
| NS 更新 | RankMixer Token Mixing（无参） | 独立 per-token FFN（有参） |
| NS←S 信息流 | 无显式路径 | NS←S 交叉注意力 |
| S←NS 信息流 | 无 | S←NS 交叉注意力 + 向量门控 |
| Q 解码 | CrossAttention（相同） | CrossAttention（相同） |
| `d_model%T` 约束 | 需要（full 模式） | 不需要 |

---

## 训练启动命令示例

```bash
# 基础训练（使用全部改进，推荐）
python train.py \
    --data_dir /path/to/data \
    --ckpt_dir /path/to/ckpt \
    --log_dir  /path/to/log \
    --seq_max_lens seq_a:64,seq_b:256,seq_c:512,seq_d:512 \
    --loss_type bce \
    --pos_weight 7.0 \
    --block_type unirec \
    --d_model 64 \
    --num_hyformer_blocks 2

# 使用 Focal Loss 替代 BCE
python train.py ... --loss_type focal --focal_alpha 0.875 --focal_gamma 2.0

# 恢复 Baseline 行为（不加权 BCE + 原始 Block）
python train.py ... --loss_type bce --pos_weight 1.0 --block_type hyformer

# 消融：仅改 seq_a 压缩，其余保持 Baseline
python train.py ... --seq_max_lens seq_a:64 --pos_weight 1.0 --block_type hyformer
```

---

## 关键超参数速查

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `--seq_max_lens` | `seq_a:256,...` | 各域序列截断长度；建议 `seq_a:64` |
| `--loss_type` | `bce` | `bce` 或 `focal` |
| `--pos_weight` | `7.0` | BCE 正样本权重；`1.0` = 无加权 |
| `--focal_alpha` | `0.875` | Focal Loss α；应 ≈ 负样本率 |
| `--focal_gamma` | `2.0` | Focal Loss γ |
| `--block_type` | `hyformer` | `hyformer`（原始）或 `unirec`（双向）|
| `--rank_mixer_mode` | `full` | `full` / `ffn_only` / `none`（仅 hyformer 有效）|
| `--d_model` | `64` | Backbone 隐层维度 |
| `--num_hyformer_blocks` | `2` | Block 堆叠层数 |
| `--num_heads` | `4` | 多头注意力头数 |
| `--use_rope` | `False` | 是否启用 RoPE 位置编码 |
