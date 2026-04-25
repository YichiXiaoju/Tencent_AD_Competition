# TAAC_baseline 代码深度解读

本文档对 `TAAC_baseline/` 目录下整套 baseline 代码进行深入剖析，从「整体架构 → 数据流 → 模块职责 → 关键函数」层层递进地理解这套腾讯广告大赛 baseline 的实现。

---

## 一、项目概览

**任务**: 后点击转化率预估 (Post-Click Conversion Rate, **PCVR**) — 二分类
**核心模型**: **PCVRHyFormer** —— 一种"多序列 HyFormer + RankMixer 令牌混合"的混合 Transformer
**入口**: `run.sh` → `train.py` → `trainer.py` → `model.py` / `dataset.py`

文件清单（7 个）：

| 文件 | 作用 |
|---|---|
| `run.sh` | 训练启动脚本，封装一组默认超参 |
| `train.py` | 主入口，CLI 解析、数据/模型组装 |
| `trainer.py` | 训练循环、验证、双优化器、早停、ckpt |
| `model.py` | PCVRHyFormer 主体（约 1700 行） |
| `dataset.py` | Parquet 流式数据集（约 760 行） |
| `utils.py` | logger / EarlyStopping / focal loss / set_seed |
| `ns_groups.json` | 非序列特征的语义分组配置 |

---

## 二、整体数据流（End-to-End）

```
Parquet 文件 (schema.json 描述结构)
        │
        ▼
PCVRParquetDataset (IterableDataset)         # dataset.py
  · 按 RowGroup 流式读取
  · 预分配 numpy buffer，一次写入
  · 多值特征 padding、时间戳分桶
  · buffer_batches 内做 shuffle
        │
        ▼
DataLoader (num_workers, pin_memory)
        │
        ▼   batch dict → ModelInput
PCVRHyFormer.forward                         # model.py
  ① NS Tokenization        (用户/物品的非序列特征 → ns_tokens)
  ② Sequence Embedding     (seq_a/b/c/d，可加 time-bucket 嵌入)
  ③ Query Generation       (基于 ns + 各序列均值生成 query token)
  ④ HyFormer Blocks × N    (序列演化 → 跨注意力解码 → RankMixer 混合)
  ⑤ Output Projection      (拼接所有 query token → 投影到 D)
  ⑥ Classifier             (MLP → action_num logits)
        │
        ▼
Loss (BCE 或 Focal)
        │
        ▼
双优化器：Adagrad(sparse embeddings) + AdamW(dense params)
梯度裁剪 max_norm=1.0
        │
        ▼
Validation: AUC + LogLoss → EarlyStopping → 保存 best ckpt + sidecar 文件
```

---

## 三、模块详解

### 3.1 `run.sh` — 启动脚本

设置 `PYTHONPATH`，执行 `python train.py` 并注入默认参数。
当前激活配置（示例）：
- `--ns_tokenizer_type rankmixer`
- `--user_ns_tokens 5 --item_ns_tokens 2 --num_queries 2`
- `--emb_skip_threshold 1000000`（vocab 超过百万的特征跳过 embedding）
- `--num_workers 8`

注释里另有一组用 `GroupNSTokenizer`（依赖 `ns_groups.json`）的方案，需保证 `d_model % (num_queries*num_sequences + num_ns) == 0`。

---

### 3.2 `train.py` — 主入口

#### 关键函数
- **`build_feature_specs(schema, per_position_vocab_sizes) → List[(vocab_size, offset, length)]`**
  把 `FeatureSchema` 中的每个特征转换为 embedding 规格三元组。多值特征取该范围内最大词表。
- **`parse_args()`**
  约 50 个 CLI 参数，分 7 类：路径、训练、数据、模型、损失、稀疏优化器、embedding 控制 / NS tokenizer。
- **`main()`**
  1. 解析参数 + 创建目录 + 设种子 + 初始化 logger
  2. `get_pcvr_data()` 装载训练 / 验证 DataLoader
  3. 加载或构造 `ns_groups`（"singleton" 模式即每特征一组）
  4. 构造 `PCVRHyFormer`
  5. 实例化 `PCVRHyFormerRankingTrainer` 并 `train()`

---

### 3.3 `dataset.py` — Parquet 流水线

#### 核心类
- **`FeatureSchema`**: 维护 `(fid, offset, length)` 列表，做特征 → 张量切片定位。
- **`PCVRParquetDataset(IterableDataset)`**: 流式读取，预分配 buffer。
- **`BUCKET_BOUNDARIES`**: 64 个时间分桶边界（5 秒 → 1 年），共 65 桶（含 padding=0）。

#### 关键函数
- **`__init__`**: 扫描所有 parquet 文件，记录 RowGroup 列表，预分配
  ```
  _buf_user_int : (B, user_int_total_dim)  int64
  _buf_item_int : (B, item_int_total_dim)
  _buf_user_dense / _buf_item_dense : float32
  _buf_seq[domain] : (B, num_sideinfo_fids, seq_max_len)
  _buf_seq_tb[domain] : (B, seq_max_len)   # 时间桶 id
  _buf_seq_lens[domain] : (B,)
  ```
- **`__iter__`**: 多 worker 时按 `worker_id` 切分 RowGroup；可选 buffer_batches 级 shuffle。
- **`_convert_batch`**: 把一个 PyArrow batch 写到预分配 buffer，关键步骤：
  - 用户/物品整数特征：直接拷贝；多值特征调用 `_pad_varlen_int_column`。
  - dense 特征：float pad。
  - 序列：一次性收集 `(offsets, values, vocab_size)`，单 pass 写入 `(B, F, L)`。
  - 时间分桶：`bucket = searchsorted(BUCKET_BOUNDARIES, current_ts - seq_ts) + 1`，padding 处置 0。
- **`_pad_varlen_int_column`**: 多值整数列 → `(B, max_len)`，非正值置 0 作为 padding。
- **`get_pcvr_data`**: 按 RowGroup 比例切分 train/valid，构造 DataLoader（`batch_size=None` 因为 dataset 已自行 batch）。

---

### 3.4 `model.py` — PCVRHyFormer 主体

#### 输入数据结构
```python
class ModelInput(NamedTuple):
    user_int_feats   : (B, user_int_dim)
    item_int_feats   : (B, item_int_dim)
    user_dense_feats : (B, user_dense_dim)
    item_dense_feats : (B, item_dense_dim)
    seq_data         : {domain: (B, num_sideinfo_fids, seq_len)}
    seq_lens         : {domain: (B,)}
    seq_time_buckets : {domain: (B, seq_len)}
```

#### 子模块

**(a) RoPE 旋转位置编码**
- `RotaryEmbedding`: 预计算 `cos/sin` 缓存。
- `RoPEMultiheadAttention`: K 必应用 RoPE，Q 可选；带 sigmoid 门控（`out *= σ(W_g(query))`）；NaN-safe；用 `F.scaled_dot_product_attention` 内核。

**(b) 三种序列编码器（`seq_encoder_type` 选择）**
1. **`SwiGLUEncoder`**: 纯 SwiGLU FFN，无注意力，最快。
2. **`TransformerEncoder`**: 标准 self-attn + RoPE + Pre-LN FFN。
3. **`LongerEncoder`**: 序列超过 `top_k` 时只取最近 `top_k` 个 token 做 cross-attn (Q=最近 top_k, K/V=全序列)，可选 causal mask。

**(c) `RankMixerBlock` — 令牌混合块**
- 模式 `full`: 要求 `d_model % T == 0`（T 为令牌总数），通过 reshape + transpose 做**无参**的 token mixing，再过一个 per-token FFN + 残差。
- 模式 `ffn_only`: 只 FFN。
- 模式 `none`: 恒等。

**(d) 两种 NS Tokenizer**
- **`GroupNSTokenizer`**: 按 `ns_groups.json` 分组，每组拼接 emb → 投影 → 一个 token，输出 `(B, num_groups, D)`。
- **`RankMixerNSTokenizer`**: 把所有特征 emb 拼成长向量 → 切成 `num_ns_tokens` 等长块 → 各自投影。**令牌数与组数解耦**，更灵活。

**(e) `MultiSeqQueryGenerator`**
对每个序列 domain i：
```
global_info_i = LN([ns_tokens.flatten() ; mean_pool(seq_i)])
q_i_j = FFN_{i,j}(global_info_i),  j = 0..num_queries-1
```
返回 `q_tokens_list: List[(B, Nq, D)]`，长度 = 序列数。

**(f) `MultiSeqHyFormerBlock` — 一层 HyFormer**
4 步：
1. **序列演化**: 每个序列各过一次 `seq_encoder`。
2. **查询解码**: query 通过 cross-attention 从演化后的序列里抽信息。
3. **令牌融合**: `[q_seq0, q_seq1, ..., q_seqS, ns]` 拼接。
4. **查询增强**: 经 `RankMixerBlock`，再切回各自 query / ns。

**(g) `PCVRHyFormer.forward(inputs) → (B, action_num)`**
```
user_ns = user_ns_tokenizer(user_int)
item_ns = item_ns_tokenizer(item_int)
ns_tokens = concat([user_ns, user_dense_proj, item_ns, item_dense_proj])

seq_tokens_list = [embed_domain(d) for d in seq_domains]   # 含 time-bucket emb 可选
q_list = query_generator(ns_tokens, seq_tokens_list, masks)

for blk in blocks:
    q_list, ns_tokens, seq_tokens_list, masks = blk(q_list, ns_tokens, seq_tokens_list, masks)

out = output_proj(concat(q_list).flatten(1))      # (B, D)
return classifier(out)                            # (B, action_num)
```

**(h) 重要工具方法**
- `get_sparse_params() / get_dense_params()`: 把所有 embedding 表参数和其它 dense 参数分开 → 双优化器。
- `reinit_high_cardinality_params(threshold)`: "MultiEpoch" 冷重启高基数 embedding。
- `predict()`: 关闭 dropout 的推理路径。

---

### 3.5 `trainer.py` — 训练流程

#### `PCVRHyFormerRankingTrainer`
- 双优化器：
  - `Adagrad(sparse_params, lr=sparse_lr=0.05)` ← 适合稀疏 embedding。
  - `AdamW(dense_params, lr=1e-4, betas=(0.9, 0.98))` ← 用于 attention/FFN 等 dense 模块。
- `train()` 主循环：
  - 每 step 调 `_train_step`：forward → loss(BCE 或 focal) → backward → `clip_grad_norm_(1.0)` → 两个 optimizer 各自 step。
  - 可按 `eval_every_n_steps` 在 step 粒度做验证；epoch 结束再验证一次。
  - **稀疏冷重启**: 满 `reinit_sparse_after_epoch` 后，把 vocab 超过阈值的 embedding 重新初始化，并保留低基数参数的 Adagrad 状态。
- `evaluate()` → `(AUC, logloss)`；自动过滤 NaN 预测（防梯度爆炸污染指标）。
- `_handle_validation_result`: AUC 提升才写盘，并写 sidecar：
  - `schema.json`、`ns_groups.json`、`train_config.json` 一并落到 ckpt 目录，方便后续推理还原。
- ckpt 目录命名形如 `global_step2500.layer=2.head=4.hidden=64.best_model`。

---

### 3.6 `utils.py` — 工具

- **`LogFormatter` / `create_logger`**: 含累计运行时间前缀的 logger，文件写 DEBUG，stderr 输出 INFO。
- **`EarlyStopping`**: 监控 AUC（越大越好），patience 次未提升即停；同时把最佳 `state_dict` 缓存在内存。
- **`set_seed`**: 设置 random / numpy / torch / cuDNN 全套种子，关闭 cudnn benchmark 以求可复现。
- **`sigmoid_focal_loss`**:
  ```
  p_t       = p·y + (1-p)·(1-y)
  focal_w   = (1 - p_t)^γ
  α_t       = α·y + (1-α)·(1-y)
  loss      = α_t · focal_w · BCE
  ```
  默认 `α=0.1, γ=2.0`，对易分负样本降权。

---

### 3.7 `ns_groups.json` — 非序列特征分组

- 用户侧 7 组 (U1~U7)、物品侧 4 组 (I1~I4)，每组列出该组包含的 `feature_id`。
- `GroupNSTokenizer` 据此每组产出一个语义 token；`RankMixerNSTokenizer` 模式下文件可不需要。
- 关键约束：`d_model` 必须能被 `T = num_queries × num_sequences + num_ns` 整除。

---

## 四、关键技巧速览

| 技巧 | 作用 |
|---|---|
| **时间分桶** (65 桶, 5s → 1y) | 把相对时间戳变成可学习离散嵌入 |
| **RoPE** | 序列位置编码，cos/sin 预缓存提速 |
| **RankMixer 无参 token mixing** | reshape+transpose 实现跨令牌信息流，零参数 |
| **双优化器** | Adagrad 给 embedding，AdamW 给 dense |
| **稀疏冷重启 (MultiEpoch)** | 周期性重置高基数 embedding，缓解过拟合 |
| **LongerEncoder 截尾压缩** | 长序列只取最近 top_k token 参与 cross-attn |
| **Focal Loss** | 类别极不均衡场景下削弱 easy negatives |
| **emb_skip_threshold** | 超大词表特征跳过 embedding 表，省显存 |
| **预分配 numpy buffer** | 数据流水线零分配，CPU 友好 |
| **buffer_batches shuffle** | 流式 IterableDataset 也能做局部 shuffle |
| **NaN-safe attention / 评估过滤 NaN** | 防爆炸梯度污染训练 / 指标 |

---

## 五、推荐的进一步阅读路径

1. 先读 `model.py` 顶部的 `ModelInput` 和 `PCVRHyFormer.forward` 主线。
2. 再回到 `dataset.py` 的 `_convert_batch` 看每种特征如何写入 buffer。
3. 然后看 `trainer.py` 的 `_train_step` / `evaluate` / 稀疏冷重启逻辑。
4. 想调整网络结构时聚焦 `MultiSeqHyFormerBlock` 与三种 `seq_encoder`。
5. 想做特征工程时看 `FeatureSchema` + `ns_groups.json` + `RankMixerNSTokenizer`。
