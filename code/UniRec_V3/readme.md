# KDD Cup 2026 TAAC — PCVRHyFormer 改进版

本仓库基于官方 Baseline（PCVRHyFormer）进行了三项针对性改进，涵盖数据预处理、损失函数和模型架构三个维度。

---

## 目录

- [改动说明](#改动说明)
  - [0. model.py — seq embedding：hash embedding 替换 zero-skip](#0-modelpy--seq-embedding：hash-embedding-替换-zero-skip)
  - [1. dataset.py — seq_a 稀疏序列压缩](#1-datasetpy--seq_a-稀疏序列压缩)
  - [2. trainer.py + train.py — 类别不平衡损失函数](#2-trainerpy--trainpy--类别不平衡损失函数)
  - [3. model.py + train.py — UniRECBlock 双向 NS↔S 交叉注意力](#3-modelpy--trainpy--unirecblock-双向-ns↔s-交叉注意力)
  - [4. model.py + train.py + infer.py — UniRec_V3](#4-modelpy--trainpy--inferpyunirecv3)
- [模型整体流程](#模型整体流程)
  - [数据流](#数据流)
  - [PCVRHyFormer 网络结构](#pcvrhyformer-网络结构)
  - [Block 内部结构对比](#block-内部结构对比)
- [训练启动命令示例](#训练启动命令示例)
- [关键超参数速查](#关键超参数速查)

---

## 改动说明

### 0. `model.py` — seq embedding：hash embedding 替换 zero-skip

**文件**：`model.py`（`_make_seq_embs`、`_embed_seq_domain`、`__init__` 日志段）

**问题**：原始 baseline 对 `vocab_size > emb_skip_threshold`（默认 100 万）的特征
直接跳过，对应位置输出全零向量，信号完全丢失。受影响特征：

| 序列域 | 被跳过特征数 |
|--------|------------|
| seq_b  | 1          |
| seq_c  | 3          |

**改动**：超大 vocab 特征改用 **hash embedding**，`vocab_size` 固定为 500,000，
原始 ID 通过取模映射进桶表，保留信号同时控制显存开销。

```
旧版（zero-skip）                  新版（hash embedding）
─────────────────                  ──────────────────────
vocab > threshold                  vocab > threshold
  ↓                                  ↓
append(None)                       nn.Embedding(500_001, emb_dim, padding_idx=0)
  ↓                                  ↓ lookup 前
输出全零向量                        ids = ids % 500_000
信息全部丢失                        ids[ids == 0] = 1   # 0 专用于真实 padding
                                    输出有意义向量
```

| 对比项 | 旧版 | 新版 |
|--------|------|------|
| 超大 vocab 特征处理 | 输出全零，梯度为零 | hash 取模，参与梯度更新 |
| seq_b / seq_c 丢失特征数 | 4 个 | 0 个 |
| 新增 embedding 参数量 | 0 | 4 × 500,001 × emb_dim |
| 显存相对全量表 | 节省（但信息丢失） | 节省且保留信息 |
| `padding_idx=0` 安全性 | N/A | 取模为 0 的 ID 重映射到 1，不冲突 |
| `emb_skip_threshold` 参数 | 保留 | 保留（语义改为"切换 hash 的阈值"）|
| 外部调用接口 | — | 不变 |

**代码变更位置**：

| 位置 | 内容 |
|------|------|
| 第 11 行 | 新增常量 `HASH_VOCAB_SIZE = 500_000` |
| `_make_seq_embs` | 超大 vocab 分支建 hash embedding，新增 `is_hash` 返回值 |
| `__init__` | 新增 `self._seq_is_hash` 字典 |
| `_embed_seq_domain` | 新增 `is_hash` 参数；hash 特征 lookup 前先取模 |
| 初始化日志 | seq 域改为 "hash-embedded X/Y features"；NS 日志不变 |

---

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
  ns   += g     × mean_seq(Δ_NS)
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

### 4. `model.py` + `train.py` + `infer.py` — UniRec_V3

**文件**：`model.py`（`UniRECBlock.forward`、`PCVRHyFormer.__init__`、`_run_multi_seq_blocks`）、`train.py`（新增两个 CLI 参数）、`infer.py`（`_FALLBACK_MODEL_CFG`）

UniRec_V3 在 V2（`UniRECBlock`）基础上做了两处结构性改进，通过两个新参数控制，完全向后兼容。

---

#### 改进一：并行双向 cross-attention（`--interaction_mode`）

**V2 的问题（`serial` 模式）：**

V2 中 Step 4 的 Q Token 只从 `enriched_seq` 读取信息，丢失了经 NS↔S 交互后沉淀在 `enriched_NS` 里的 item-side 信号。

```
V2（serial）
─────────────────────────────
Step 3a: Δ_NS  = CrossAttn(Q=NS,  KV=seq)
Step 3b: Δ_seq = CrossAttn(Q=seq, KV=NS)

enriched_NS  = NS  + g * Δ_NS
enriched_seq = seq + (1-g) * Δ_seq

Step 4: Q = CrossAttn(Q=q_tokens, KV=enriched_seq)
                                      ↑ enriched_NS 信息被完全丢弃
```

**V3 的方案（`parallel` 模式，新默认）：**

Step 4 将 `enriched_seq` 与 `enriched_NS` 拼接后作为 KV，Q Token 同时读取两个来源，两路信息都不丢失。RoPE 在此步关闭（NS Token 无位置语义，拼进去会引入错误的位置偏置）。

```
V3（parallel）
─────────────────────────────
Step 3a/3b: 同 V2，KV 均使用原始（Pre-Step-3）值，互不依赖

enriched_NS  = NS  + g * Δ_NS
enriched_seq = seq + (1-g) * Δ_seq

Step 4: combined_kv = cat([enriched_seq, enriched_NS], dim=1)  # (B, L+Nns, D)
        combined_mask = cat([seq_padding_mask, zeros(B, Nns)], dim=1)
        Q = CrossAttn(Q=q_tokens, KV=combined_kv, rope=None)
                                      ↑ enriched_NS 信息得到保留
```

| 对比项 | V2（serial） | V3（parallel） |
|--------|-------------|---------------|
| Step 4 KV 来源 | `enriched_seq` only | `cat([enriched_seq, enriched_NS])` |
| enriched_NS 信息是否进入 Q | 否 | 是 |
| Step 4 RoPE | 传递（seq 侧有位置编码） | 关闭（混合 KV 中 NS 无位置） |
| padding mask 处理 | `seq_mask` (B, L) | `cat([seq_mask, zeros(B, Nns)])` |
| 新增参数/层 | — | 无（复用已有 `cross_attns`） |

**切换方式**：

```bash
python train.py --block_type unirec --interaction_mode parallel   # V3（默认）
python train.py --block_type unirec --interaction_mode serial     # 退回 V2 行为
```

---

#### 改进二：target-query 预测 head（`--use_target_query_head`）

**V2 的问题（flat linear head）：**

V2 将所有序列的 Q Token 拼接后过一个 `Linear(Nq*S*D → D)` 线性层，然后送入分类器。这个线性层把所有 Q Token 对齐到同一个固定投影，无法感知"当前要预测的 item 是什么"，预测结果与 target item 特征脱钩。

```
V2 flat head
─────────────────────────────────────────
all_q = cat(curr_qs, dim=1)      # (B, Nq*S, D)
output = output_proj(all_q.view(B, -1))  # Linear(Nq*S*D → D) + LN
logits = classifier(output)
```

**V3 的方案（target-query head，新默认）：**

将最后一层 block 输出的 item NS Token（`curr_ns` 中属于 item 侧的 `num_item_ns` 个 slot）做 mean-pool，得到 target item 的向量表示，以此作为 Q 对 `all_q`（行为信号汇总）做交叉注意力，让最终预测显式依赖 target item。

```
V3 target-query head
─────────────────────────────────────────
all_q = cat(curr_qs, dim=1)        # (B, Nq*S, D)

# curr_ns layout: [user_ns | (user_dense?) | item_ns | (item_dense?)]
item_ns = curr_ns[:, item_ns_start : item_ns_start + num_item_ns, :]
target_query = item_ns.mean(dim=1, keepdim=True)   # (B, 1, D)

# item 主动读取行为信号
target_out = CrossAttn(Q=target_query, KV=all_q)   # (B, 1, D)
output = LayerNorm(target_out.squeeze(1))           # (B, D)
logits = classifier(output)
```

| 对比项 | V2 flat head | V3 target-query head |
|--------|-------------|---------------------|
| 预测是否感知 target item | 否（固定线性投影） | 是（item NS token 作 Q） |
| output_proj 层 | 使用 | 不使用 |
| 新增模块 | — | `target_cross_attn` (CrossAttention) + `target_head_norm` (LN) |
| 分类器输入形状 | (B, D) | (B, D)，接口不变 |

**切换方式**：

```bash
python train.py --use_target_query_head       # V3（默认）
python train.py --no_target_query_head        # 退回 V2 flat head
```

---

#### 参数汇总与 fallback 策略

| 参数 | 默认值 | `infer.py` fallback | 说明 |
|------|--------|--------------------|----|
| `--interaction_mode` | `parallel` | `serial` | fallback 用 serial 兼容旧 ckpt |
| `--use_target_query_head` | `True` | `False` | fallback 用 False 兼容旧 ckpt |

`infer.py` 的 `_FALLBACK_MODEL_CFG` 在 `train_config.json` 缺失时使用，两个 fallback 均设为旧版行为，保证旧 checkpoint 可直接推理。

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
│  选项 B: UniRECBlock V2 (--block_type unirec)             │
│    S Encoder → NS per-token FFN                          │
│    → 双向 NS↔S CrossAttention + 向量门控                 │
│    → Q CrossAttention (KV=enriched_seq only)             │
│                                                          │
│  选项 C: UniRECBlock V3 (unirec + parallel) ← [改进4]   │
│    同 V2 Steps 1-3，但 Step 4 Q 读 cat([seq, NS])        │
│    → target-query head (item NS × all_q)                 │
└──────────────────────────────────────────────────────────┘

    ▼
Q Tokens concat → [V2] Linear + LN → d_model
                   [V3] item_NS mean-pool → CrossAttn(Q=item, KV=all_q) → LN → d_model
    ▼
MLP Head (2层) → logit (B, 1)
    ▼
Loss (BCE with pos_weight / Focal Loss) ← [改进2]
```

### Block 内部结构对比

| 步骤 | MultiSeqHyFormerBlock | UniRECBlock V2 (serial) | UniRECBlock V3 (parallel) |
|------|-----------------------|------------------------|--------------------------|
| S 编码 | 序列 Encoder | 序列 Encoder（同） | 序列 Encoder（同） |
| NS 更新 | RankMixer Token Mixing（无参） | 独立 per-token FFN | 独立 per-token FFN（同） |
| NS←S 信息流 | 无 | NS←S 交叉注意力 | NS←S 交叉注意力（同） |
| S←NS 信息流 | 无 | S←NS 交叉注意力 + 向量门控 | S←NS 交叉注意力 + 向量门控（同） |
| Step 4 Q 解码 KV | enriched_seq | enriched_seq only | cat([enriched_seq, enriched_NS]) |
| Step 4 RoPE | 有 | 有 | 关闭（混合 KV 无统一位置） |
| 预测 head | 线性投影 (Nq*S*D→D) | 线性投影（同） | target-query CrossAttn |
| `d_model%T` 约束 | 需要（full 模式） | 不需要 | 不需要 |

---

## 训练启动命令示例

```bash
# 全部改进（UniRec V3 + hash emb + seq_a 压缩 + 加权 BCE，推荐）
python train.py \
    --data_dir /path/to/data \
    --ckpt_dir /path/to/ckpt \
    --log_dir  /path/to/log \
    --seq_max_lens seq_a:64,seq_b:256,seq_c:512,seq_d:512 \
    --loss_type bce \
    --pos_weight 7.0 \
    --block_type unirec \
    --interaction_mode parallel \
    --use_target_query_head \
    --emb_skip_threshold 1000000 \
    --d_model 64 \
    --num_hyformer_blocks 2

# 消融：仅用 UniRec V2（serial head）
python train.py ... --block_type unirec --interaction_mode serial --no_target_query_head

# 消融：仅用 parallel cross-attn，不用 target-query head
python train.py ... --block_type unirec --interaction_mode parallel --no_target_query_head

# 使用 Focal Loss 替代 BCE
python train.py ... --loss_type focal --focal_alpha 0.875 --focal_gamma 2.0

# 恢复 Baseline 行为（不加权 BCE + 原始 Block）
python train.py ... --loss_type bce --pos_weight 1.0 --block_type hyformer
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
| `--interaction_mode` | `parallel` | `parallel`（V3）或 `serial`（V2 旧版）；仅 unirec 有效 |
| `--use_target_query_head` | `True` | 启用 target-query head；`--no_target_query_head` 回退 V2 |
| `--rank_mixer_mode` | `full` | `full` / `ffn_only` / `none`（仅 hyformer 有效）|
| `--d_model` | `64` | Backbone 隐层维度 |
| `--num_hyformer_blocks` | `2` | Block 堆叠层数 |
| `--num_heads` | `4` | 多头注意力头数 |
| `--use_rope` | `False` | 是否启用 RoPE 位置编码 |

