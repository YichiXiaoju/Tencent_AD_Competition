# TAAC_baseline 代码逐行级深度解读

> 任务：腾讯广告大赛 **PCVR (Post-Click Conversion Rate)** —— 二分类
> 模型：**PCVRHyFormer**（多序列 HyFormer + RankMixer 令牌混合）
> 代码总量：约 3.7K 行（model.py 1714 + dataset.py 763 + trainer.py 494 + train.py 362 + utils.py 288 + run.sh 28 + ns_groups.json 27）

---

## 目录

- [0. 整体架构与数据流](#0-整体架构与数据流)
- [1. run.sh — 启动脚本](#1-runsh--启动脚本)
- [2. ns_groups.json — 非序列特征语义分组](#2-ns_groupsjson--非序列特征语义分组)
- [3. utils.py — 工具函数](#3-utilspy--工具函数)
- [4. dataset.py — Parquet 流水线](#4-datasetpy--parquet-流水线)
- [5. train.py — 主入口](#5-trainpy--主入口)
- [6. model.py — PCVRHyFormer 模型主体](#6-modelpy--pcvrhyformer-模型主体)
- [7. trainer.py — 训练流程](#7-trainerpy--训练流程)
- [8. 关键设计思想总结](#8-关键设计思想总结)

---

## 0. 整体架构与数据流

```
┌────────────────────────────────────────────────────────────────────────────┐
│ Parquet 文件目录 + schema.json                                             │
│   schema.json 描述特征布局：                                               │
│     user_int  : [[fid, vocab_size, dim], ...]   # 用户整数特征             │
│     user_dense: [[fid, dim], ...]                # 用户稠密特征 (float)    │
│     item_int  : [[fid, vocab_size, dim], ...]   # 物品整数特征             │
│     seq       : {domain: {prefix, ts_fid, features: [[fid, vs], ...]}}     │
└────────────────────────────────────────────────────────────────────────────┘
        │
        ▼
┌──────────────────────────────────────────────────────────────────┐
│ PCVRParquetDataset (IterableDataset, dataset.py)                 │
│   ① 扫描 *.parquet, 列出全部 RowGroup                             │
│   ② 根据 num_workers 切分 RowGroup                                │
│   ③ 预分配 numpy buffer (B, dim) 一次写入                         │
│   ④ 多值整数列 padding（≤0 → 0）                                  │
│   ⑤ 时间序列分桶：searchsorted(BUCKET_BOUNDARIES, Δt)             │
│   ⑥ buffer_batches 内 row-level shuffle                          │
│   ⑦ yield batch_dict                                              │
└──────────────────────────────────────────────────────────────────┘
        │
        ▼  DataLoader(num_workers, pin_memory, persistent_workers)
        │
        ▼  ModelInput NamedTuple
┌──────────────────────────────────────────────────────────────────┐
│ PCVRHyFormer.forward (model.py)                                  │
│  ① NS Tokenize:  user_int  → user_ns_tokenizer  → (B, Nu, D)     │
│                  item_int  → item_ns_tokenizer  → (B, Ni, D)     │
│                  user_dense → Linear+LN+SiLU    → (B, 1, D)      │
│                  → ns_tokens (B, num_ns, D)                      │
│  ② Seq Embed:    seq[domain] (B, F, L) → emb_lookup→cat→proj→GeLU│
│                  + time_bucket_embedding                         │
│                  → seq_tokens_list[i] (B, L, D)                  │
│  ③ Query Gen:    每个 domain：                                   │
│                  global_info = LN([ns.flat ; mean_pool(seq_i)])  │
│                  q_i,j = FFN(global_info)                        │
│                  → q_tokens_list[i] (B, Nq, D)                   │
│  ④ HyFormer × N (num_hyformer_blocks)                            │
│       a) seq_encoder_i(seq_i)  ← swiglu/transformer/longer       │
│       b) cross_attn_i(q_i, evolved_seq_i)  ← decode              │
│       c) concat([decoded_q_0..S-1, ns]) (B, Nq*S+num_ns, D)      │
│       d) RankMixerBlock: token_mixing + per-token FFN + 残差     │
│       e) split 回 q_tokens_list / ns_tokens                      │
│  ⑤ Output:  cat(q_tokens_list).flatten → MLP → (B, D)            │
│  ⑥ Classifier: Linear→LN→SiLU→Drop→Linear → (B, action_num)      │
└──────────────────────────────────────────────────────────────────┘
        │
        ▼
┌──────────────────────────────────────────────────────────────────┐
│ Loss & Optimization (trainer.py)                                 │
│  · BCEWithLogitsLoss 或 sigmoid_focal_loss (α=0.1, γ=2)          │
│  · clip_grad_norm_(max_norm=1.0, foreach=False)                  │
│  · 双优化器：                                                     │
│      Adagrad(sparse_params, lr=0.05)  ← 所有 nn.Embedding         │
│      AdamW(dense_params, lr=1e-4, betas=(0.9, 0.98))             │
│  · 周期性稀疏冷重启（MultiEpoch trick）                            │
└──────────────────────────────────────────────────────────────────┘
        │
        ▼
┌──────────────────────────────────────────────────────────────────┐
│ Validation: AUC (sklearn) + LogLoss (BCE)                        │
│  · NaN 预测过滤                                                   │
│  · EarlyStopping(patience=5, monitor=AUC↑)                        │
│  · 写 best ckpt + sidecar (schema/ns_groups/train_config)         │
└──────────────────────────────────────────────────────────────────┘
```

**核心维度记号**：
- `B` = batch_size（默认 256）
- `D` = d_model（默认 64，骨干隐维度）
- `S` = num_sequences（=4：seq_a/b/c/d）
- `Nq` = num_queries（默认 1，每序列 query 数）
- `num_ns` = NS token 总数（用户 NS + 1*has_user_dense + 物品 NS + 1*has_item_dense）
- `T` = `Nq * S + num_ns`，**`d_model % T == 0`** 是 RankMixer `full` 模式的硬约束

---

## 1. `run.sh` — 启动脚本

```bash
#!/bin/bash
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"   # 脚本所在的绝对路径
export PYTHONPATH="${SCRIPT_DIR}:${PYTHONPATH}"  # 让 train.py 能 import dataset/model/...
```

**激活配置（RankMixer NS Tokenizer）**：
```bash
python3 -u "${SCRIPT_DIR}/train.py" \
    --ns_tokenizer_type rankmixer \   # 用 RankMixerNSTokenizer
    --user_ns_tokens 5 \              # 用户侧产 5 个 NS token
    --item_ns_tokens 2 \              # 物品侧产 2 个 NS token
    --num_queries 2 \                 # 每个序列 domain 生成 2 个 query
    --ns_groups_json "" \             # 不需要分组文件
    --emb_skip_threshold 1000000 \    # vocab 超百万的特征不建 embedding 表
    --num_workers 8 \                 # DataLoader 并行 worker
    "$@"                              # 透传命令行参数
```

**算 T 验证**：当前激活配置下 `T = 2*4 + (5 + 1 + 2 + 0) = 16`，`d_model=64`，`64 % 16 == 0` ✓。

注释配置（GroupNSTokenizer）需 `T = 1*4 + (7+1+4+0) = 16`，同样满足。

---

## 2. `ns_groups.json` — 非序列特征语义分组

仅在 `--ns_tokenizer_type group` 时生效。文件结构：

```json
{
  "user_ns_groups": {
    "U1": [1, 15],                    // 7 组用户分组
    "U2": [48, 49, 89, 90, 91],
    ...
    "U7": [3, 4, 55, 56, ...]
  },
  "item_ns_groups": {
    "I1": [11, 13],                   // 4 组物品分组
    ...
    "I4": [9, 10]
  }
}
```

数字为 `feature_id` (fid)。`train.py:259-262` 把 fid 转为 `schema.entries` 中的位置索引：

```python
user_fid_to_idx = {fid: i for i, (fid, _, _) in enumerate(pcvr_dataset.user_int_schema.entries)}
user_ns_groups = [[user_fid_to_idx[f] for f in fids] for fids in cfg['user_ns_groups'].values()]
```

JSON 中 `_` 开头的键是注释，被忽略。

---

## 3. `utils.py` — 工具函数

### 3.1 `LogFormatter` (utils.py:15-44)

自定义 `logging.Formatter`，输出格式 `<日期> <时间> - H:MM:SS - <message>`：
- `__init__` 记下 `self.start_time = time.time()` 作为"运行开始锚点"。
- `format()` 用 `record.created - self.start_time` 算出累计运行时长 `timedelta`。
- 多行消息会缩进对齐到第一行 message 起点（前缀长度 + 3 个空格）。

### 3.2 `create_logger(filepath)` (utils.py:47-96)

构造根 logger，挂两个 handler：
- **FileHandler**（DEBUG 级，写入 `filepath`，模式 `"w"` 即覆盖）
- **StreamHandler**（INFO 级，输出到 stderr）

两者共享同一个 `LogFormatter` 实例（保证日志/控制台时间一致）。最后给 logger 挂上 `reset_time()` 方法，允许在数据加载完成后"清零"运行时长锚点。

### 3.3 `EarlyStopping` (utils.py:99-233)

监控**越大越好**的指标（AUC）。

- `__init__(checkpoint_path, label="", patience=5, verbose=False, delta=0)`：状态字段：
  - `counter`：连续未提升次数
  - `best_score`：历史最好分数（None = 还未被喂数据）
  - `early_stop`：bool，用作主循环退出信号
  - `best_model`：内存中的 `state_dict()` 深拷贝
  - `best_saved_score`：最近一次写盘时的分数（trainer 用它判 IO 跳过）
  - `best_extra_metrics`：附带指标（如 `best_val_logloss`）
  - `delta`：阈值，要求 `score > best_score + delta` 才算提升

- `__call__(score, model, extra_metrics)` 逻辑分三支：
  1. **首次喂入** (`best_score is None`)：直接写盘并深拷贝。注意 `best_saved_score` **被显式设为 0.0**（不是 score），这给后续"AUC 已经写过盘吗"判定留出空间。
  2. **未提升**：`counter += 1`，打印 `earlyStopping counter: X / Y`，达到 patience 翻转 `early_stop = True`。
  3. **提升**：重置 `counter = 0`，更新 `best_score`、`best_extra_metrics`、`best_model`、写盘。

- `save_checkpoint(score, model)`：`os.makedirs(os.path.dirname(...), exist_ok=True)`，然后 `torch.save(model.state_dict(), self.checkpoint_path)`，最后把 `score` 记到 `self.best_saved_score`。

### 3.4 `set_seed(seed)` (utils.py:236-257)

依次设：`random.seed → PYTHONHASHSEED → np.random → torch.manual_seed → torch.cuda.manual_seed → torch.cuda.manual_seed_all → torch.backends.cudnn.deterministic = True`。

注：**不**设 `cudnn.benchmark = False`（会降速），这里只关闭"非确定性内核"，未追求完全 bitwise 复现。

### 3.5 `sigmoid_focal_loss(logits, targets, alpha=0.1, gamma=2.0, reduction='mean')` (utils.py:260-288)

公式实现：

```python
p          = sigmoid(logits)                                    # 预测概率
bce        = BCEWithLogits(logits, targets, reduction='none')   # 基础损失
p_t        = p*y + (1-p)*(1-y)                                  # 真类概率
focal_w    = (1 - p_t)**gamma                                   # 难样本聚焦
alpha_t    = alpha*y + (1-alpha)*(1-y)                          # 类别平衡
loss       = alpha_t * focal_w * bce                            # 综合
```
- `alpha=0.1` ⇒ 正样本权重 0.1，负样本 0.9 ⇒ 适合**正样本极少**的场景（PCVR 转化率低）。
- `gamma=2.0` ⇒ 容易分对的样本（p_t 接近 1）权重被压到 0。

---

## 4. `dataset.py` — Parquet 流水线

### 4.1 `FeatureSchema` (dataset.py:43-103)

数据结构：
- `entries: List[(fid, offset, length)]`：按插入顺序记录每个特征。
- `total_dim: int`：累计特征维度。
- `_fid_to_entry: Dict[fid, (offset, length)]`：fid → 张量切片的 O(1) 查找。

方法：
- `add(feature_id, length)`：追加，`offset = total_dim` → 累加 length。
- `get_offset_length(fid)`：用于按 fid 反查张量范围。
- `feature_ids` 属性：返回 fid 列表（保持插入顺序）。
- `to_dict()` / `from_dict()`：JSON 序列化/反序列化。

### 4.2 模块级常量 (dataset.py:107-132)

```python
torch.multiprocessing.set_sharing_strategy('file_system')
```
关键的全局副作用：默认 PyTorch 在 worker 间共享张量是用 `/dev/shm`（内存盘），多 worker 时会撑爆；改成 `file_system` 用文件方式共享。

```python
BUCKET_BOUNDARIES = np.array([5, 10, 15, 20, 25, 30, 35, 40, 45, 50, 55, 60,    # 12 个：5s..60s
                              120, 180, ..., 600,                                # 9 个：2..10 分
                              900, 1200, ..., 3600,                              # 11 个：15..60 分
                              5400, 7200, ..., 21600,                            # 11 个：1.5..6 小时
                              32400, 43200, ..., 86400,                          # 6 个：9..24 小时
                              172800, 259200, ..., 604800,                       # 6 个：2..7 天
                              1123200, 1641600, 2160000, 2592000,                # 13天..30天
                              4320000, 6048000, 7776000,                         # 50/70/90 天
                              11664000, 15552000,                                # 135/180 天
                              31536000], dtype=np.int64)                         # 1 年
NUM_TIME_BUCKETS = len(BUCKET_BOUNDARIES) + 1   # = 65（含 padding=0）
```

### 4.3 `PCVRParquetDataset.__init__` (dataset.py:145-270)

参数（均默认值合理）：
| 参数 | 默认 | 含义 |
|---|---|---|
| `parquet_path` | — | 目录或单文件 |
| `schema_path` | — | schema.json 路径 |
| `batch_size` | 256 | 决定 buffer 形状 |
| `seq_max_lens` | None | 每 domain 序列截断（默认全 256）|
| `shuffle` | True | 是否打乱 |
| `buffer_batches` | 20 | shuffle 缓冲（按 batch 计）|
| `row_group_range` | None | (start,end) 切分 RowGroup |
| `clip_vocab` | True | OOB id → 0 (False 则报错) |
| `is_training` | True | True 时 label = (label_type == 2)，否则全 0 |

构建步骤：
1. **文件清单**：`parquet_path` 是目录则 `glob('*.parquet')`，否则当单文件用。
2. **OOB 统计字典**：`self._oob_stats = {}`，键 `(group, col_idx)`，值 `{count, max, min_oob, vocab}`。
3. **RowGroup 列表**：遍历每个 file，调 `pq.ParquetFile(f).metadata.num_row_groups` 得到 RG 总数；`self._rg_list = [(file, rg_idx, num_rows), ...]`。`row_group_range` 切片在此完成。
4. **schema 加载**：`self._load_schema(schema_path, seq_max_lens)`。
5. **列索引**：从第一个 parquet 文件读出 `schema_arrow.names`，建 `self._col_idx = {name: i}`，避免每行做字符串查表。
6. **预分配 numpy buffer**（dataset.py:217-229）：
   ```python
   B = batch_size
   self._buf_user_int   = np.zeros((B, user_int_total_dim), dtype=int64)
   self._buf_item_int   = np.zeros((B, item_int_total_dim), dtype=int64)
   self._buf_user_dense = np.zeros((B, user_dense_total_dim), dtype=float32)
   for domain in seq_domains:
       self._buf_seq[d]      = np.zeros((B, num_sideinfo_fids[d], max_len[d]), int64)
       self._buf_seq_tb[d]   = np.zeros((B, max_len[d]), int64)
       self._buf_seq_lens[d] = np.zeros(B, int64)
   ```
7. **特征处理"计划"预编译**（避免每 batch 重复算）：
   ```python
   self._user_int_plan = []  # [(col_idx, dim, offset, vocab_size), ...]
   offset = 0
   for fid, vs, dim in self._user_int_cols:
       ci = self._col_idx.get(f'user_int_feats_{fid}')
       self._user_int_plan.append((ci, dim, offset, vs))
       offset += dim
   # item_int_plan / user_dense_plan 同理
   ```
8. **序列计划**：`self._seq_plan[domain] = (side_plan, ts_ci)`，其中 `side_plan` 是 `[(col_idx, slot, vocab_size), ...]`，`slot` 是 sideinfo 在 buffer 第二维上的位置。

### 4.4 `_load_schema` (dataset.py:272-330)

读 schema.json 并构建 4 个 `FeatureSchema`：
- `user_int_schema`：从 `raw['user_int']` 列表逐项 `add(fid, dim)`，同时把 `vocab_size` 重复 `dim` 次推到 `user_int_vocab_sizes`（多值特征每个位置一个 vs）。
- `item_int_schema`：同上。
- `user_dense_schema`：从 `raw['user_dense']`。
- `item_dense_schema`：**空**（baseline 数据没有 item dense 特征，但保留接口）。

序列：`raw['seq']` 是 `{domain: {prefix, ts_fid, features: [[fid, vs], ...]}}`：
- `seq_domains` = sorted(domain keys)（保证确定性顺序）。
- `sideinfo_fids[d]` = 去掉 `ts_fid` 后的 fid 列表。
- `seq_domain_vocab_sizes[d]` = sideinfo 对应 vocab 列表（用来建 embedding）。
- `_seq_maxlen[d]` = 用户参数 `seq_max_lens.get(domain, 256)`。

### 4.5 `__iter__` (dataset.py:337-361)

```python
worker_info = torch.utils.data.get_worker_info()
rg_list = self._rg_list
if worker_info is not None and worker_info.num_workers > 1:
    rg_list = [rg for i, rg in enumerate(rg_list)
               if i % worker_info.num_workers == worker_info.id]   # 取模分配
```
每个 worker 只读自己负责的 RG。

```python
for file_path, rg_idx, _ in rg_list:
    pf = pq.ParquetFile(file_path)
    for batch in pf.iter_batches(batch_size=self.batch_size, row_groups=[rg_idx]):
        batch_dict = self._convert_batch(batch)
        if self.shuffle and self.buffer_batches > 1:
            buffer.append(batch_dict)
            if len(buffer) >= self.buffer_batches:
                yield from self._flush_buffer(buffer)
                buffer = []
        else:
            yield batch_dict
if buffer:
    yield from self._flush_buffer(buffer)
del buffer; gc.collect()
```

### 4.6 `_flush_buffer(buffer)` (dataset.py:363-384)

把缓冲里 N 个 batch 的张量在第 0 维上拼起来，做行级 `randperm` 打乱，再切回 batch_size 大小输出：

```python
merged = {}
for k in buffer[0].keys():
    if isinstance(buffer[0][k], torch.Tensor):
        merged[k] = torch.cat([b[k] for b in buffer], dim=0)
    else:
        non_tensor_keys[k] = buffer[0][k]   # 非张量字段（如 _seq_domains）只取第一份
total_rows = merged['label'].shape[0]
rand_idx = torch.randperm(total_rows) if self.shuffle else torch.arange(total_rows)
for i in range(0, total_rows, self.batch_size):
    end = min(i + self.batch_size, total_rows)
    yield {k: v[rand_idx[i:end]] for k, v in merged.items()} | non_tensor_keys
```

### 4.7 `_record_oob` (dataset.py:388-421)

OOB（out-of-bound）= 整数特征值 ≥ vocab_size。
- `oob_mask = arr >= vocab_size`，无 OOB 直接返回。
- 累计统计：`count, max, min_oob`。
- `clip_vocab=True` 则 `arr[oob_mask] = 0`（治标）；False 则 raise。

### 4.8 `_pad_varlen_int_column` / `_pad_varlen_float_column` (dataset.py:445-503)

把 PyArrow 的 `ListArray` 填到固定形状：
```python
offsets = arrow_col.offsets.to_numpy()      # (B+1,) 边界
values  = arrow_col.values.to_numpy()       # 一维数组
padded  = np.zeros((B, max_len), int64)
for i in range(B):
    s, e = offsets[i], offsets[i+1]
    raw_len = e - s
    if raw_len <= 0: continue
    use_len = min(raw_len, max_len)
    padded[i, :use_len] = values[s:s + use_len]
    lengths[i] = use_len
padded[padded <= 0] = 0    # ≤0（含 -1 missing）统一视为 padding
return padded, lengths
```
注：`_pad_varlen_column` 是兼容性别名 = `_pad_varlen_int_column`。

### 4.9 `_convert_batch` (dataset.py:505-669) ★ 核心

**(1) meta 字段**：
```python
B = batch.num_rows
timestamps = batch.column(self._col_idx['timestamp']).to_numpy().astype(int64)  # 当前样本时间
if self.is_training:
    labels = (batch.column(self._col_idx['label_type']).fill_null(0)
              .to_numpy().astype(int64) == 2).astype(int64)   # 转化标签
else:
    labels = np.zeros(B, int64)
user_ids = batch.column(self._col_idx['user_id']).to_pylist()
```

**(2) user_int**（dataset.py:524-542）：
```python
user_int = self._buf_user_int[:B]; user_int[:] = 0     # 复用 buffer
for ci, dim, offset, vs in self._user_int_plan:
    col = batch.column(ci)
    if dim == 1:
        arr = col.fill_null(0).to_numpy().astype(int64)
        arr[arr <= 0] = 0
        if vs > 0:
            self._record_oob('user_int', ci, arr, vs)   # 统计/clip
        else:
            arr[:] = 0                                   # vs==0 强制 0（无 vocab 信息）
        user_int[:, offset] = arr
    else:
        padded, _ = self._pad_varlen_int_column(col, dim, B)
        if vs > 0: self._record_oob('user_int', ci, padded, vs)
        else: padded[:] = 0
        user_int[:, offset:offset+dim] = padded
```
**(3) item_int**：与 user_int 镜像。
**(4) user_dense**：循环调 `_pad_varlen_float_column` 直接拷贝。

**(5) result 字典骨架**（dataset.py:573-582）：
```python
result = {
    'user_int_feats':  torch.from_numpy(user_int.copy()),
    'user_dense_feats':torch.from_numpy(user_dense.copy()),
    'item_int_feats':  torch.from_numpy(item_int.copy()),
    'item_dense_feats':torch.zeros(B, 0, dtype=float32),     # 空占位
    'label':           torch.from_numpy(labels),
    'timestamp':       torch.from_numpy(timestamps),
    'user_id':         user_ids,
    '_seq_domains':    self.seq_domains,
}
```
注意**必须 `.copy()`**：`from_numpy` 是 zero-copy 共享内存，但 dataset 复用 buffer，不拷贝下次循环就会覆盖。

**(6) 序列特征处理**（dataset.py:584-668）：

对每个 domain（seq_a/b/c/d）：

(a) 准备 buffer 视图：
```python
out     = self._buf_seq[domain][:B];      out[:]     = 0
lengths = self._buf_seq_lens[domain][:B]; lengths[:] = 0
```

(b) "融合写入"：先收集所有 sideinfo 列的 `(offsets, values, vs, ci)`，再单 pass 写入 3D buffer：
```python
col_data = [(col.offsets.to_numpy(), col.values.to_numpy(), vs, ci)
            for ci, slot, vs in side_plan for col in [batch.column(ci)]]
for c, (offs, vals, vs, ci) in enumerate(col_data):
    for i in range(B):
        s, e = offs[i], offs[i+1]
        rl = e - s
        if rl <= 0: continue
        ul = min(rl, max_len)
        out[i, c, :ul] = vals[s:s+ul]
        if ul > lengths[i]: lengths[i] = ul     # 取所有 sideinfo 中最大长度作 seq_len
```

(c) 清理：`out[out <= 0] = 0`；`vs==0` 的 slice 强制清零（防 IndexError）。

(d) 写入 result：
```python
result[domain]            = torch.from_numpy(out.copy())     # (B, F, L)
result[f'{domain}_len']   = torch.from_numpy(lengths.copy()) # (B,)
```

(e) 时间分桶（dataset.py:631-665）：
```python
if ts_ci is not None:
    ts_padded = np.zeros((B, max_len), int64)
    # 把 ts 列也 padding 到 (B, max_len)
    for i in range(B):
        s, e = ts_offs[i], ts_offs[i+1]
        rl = e - s
        if rl <= 0: continue
        ul = min(rl, max_len)
        ts_padded[i, :ul] = ts_vals[s:s+ul]

    ts_expanded = timestamps.reshape(-1, 1)       # (B, 1)
    time_diff = np.maximum(ts_expanded - ts_padded, 0)   # (B, max_len) 当前-序列
    raw_buckets = np.clip(np.searchsorted(BUCKET_BOUNDARIES, time_diff.ravel()),
                          0, len(BUCKET_BOUNDARIES) - 1)  # 防越界
    buckets = raw_buckets.reshape(B, max_len) + 1  # +1 让 0 留给 padding
    buckets[ts_padded == 0] = 0                    # padding 位置桶=0
    time_bucket[:] = buckets
result[f'{domain}_time_bucket'] = torch.from_numpy(time_bucket.copy())
```
**搜桶细节**：`searchsorted` 返回 `[0, 64]`；夹到 `[0, 63]` 后 `+1` ⇒ `[1, 64]`，加上 padding=0 总桶数恰好 65 = `NUM_TIME_BUCKETS`，与模型侧 `nn.Embedding(num_embeddings=65)` 完美对齐。

### 4.10 `get_pcvr_data` (dataset.py:672-763)

```python
random.seed(seed)
pq_files = sorted(glob('*.parquet'))
rg_info = [(f, i, n_rows) for f in pq_files for i, n_rows in enumerate(...)]
total_rgs = len(rg_info)
n_valid_rgs = max(1, int(total_rgs * valid_ratio))    # 取尾部
n_train_rgs = total_rgs - n_valid_rgs
if train_ratio < 1.0:
    n_train_rgs = max(1, int(n_train_rgs * train_ratio))   # 训练集只取前 N%
```

构造两个 dataset：
- **train_dataset**：`row_group_range=(0, n_train_rgs)`, `shuffle=True`, `buffer_batches=20`。
- **valid_dataset**：`row_group_range=(n_train_rgs, total_rgs)`, `shuffle=False`, `buffer_batches=0`。

DataLoader 关键点：`batch_size=None`（dataset 已经返回 batch dict），`pin_memory=use_cuda`。训练 loader 用 `persistent_workers=True, prefetch_factor=2`，验证 loader 用 `num_workers=0`（数据量小，避免开销）。

---

## 5. `train.py` — 主入口

### 5.1 `build_feature_specs(schema, per_position_vocab_sizes)` (train.py:27-38)

把 `FeatureSchema` 翻译为模型用的 `[(vocab_size, offset, length), ...]`：

```python
specs = []
for fid, offset, length in schema.entries:
    vs = max(per_position_vocab_sizes[offset:offset + length])  # 多值特征取最大
    specs.append((vs, offset, length))
return specs
```

`per_position_vocab_sizes` 由 `_load_schema` 在 dataset.py:282 处生成（`vs` 重复 `dim` 次）。多值特征理论上每个 slot 共享同 vocab，所以 max 等价于任意一个。

### 5.2 `parse_args()` (train.py:41-205)

按七个段落组织（**仅列与默认值不同或关键的**）：

**(1) 路径**：`--data_dir / --schema_path / --ckpt_dir / --log_dir`，环境变量 `TRAIN_DATA_PATH/TRAIN_CKPT_PATH/TRAIN_LOG_PATH/TRAIN_TF_EVENTS_PATH` **覆盖**命令行。

**(2) 训练**：
- `--batch_size 256`
- `--lr 1e-4` (AdamW dense)
- `--num_epochs 999` (依靠 EarlyStopping 退出)
- `--patience 5`
- `--seed 42`
- `--device` 自动 cuda/cpu

**(3) 数据流水线**：
- `--num_workers 16`
- `--buffer_batches 20`
- `--train_ratio 1.0 / --valid_ratio 0.1`
- `--eval_every_n_steps 0`（0 = 仅 epoch 末验证）
- `--seq_max_lens 'seq_a:256,seq_b:256,seq_c:512,seq_d:512'`

**(4) 模型**：
- `--d_model 64 / --emb_dim 64`
- `--num_queries 1 / --num_hyformer_blocks 2 / --num_heads 4`
- `--seq_encoder_type {swiglu, transformer, longer}`，默认 `transformer`
- `--hidden_mult 4 / --dropout_rate 0.01`
- `--seq_top_k 50 / --seq_causal False`（仅 longer 用）
- `--action_num 1`
- `--use_time_buckets True`（`--no_time_buckets` 关闭）
- `--rank_mixer_mode {full, ffn_only, none}` 默认 full
- `--use_rope False / --rope_base 10000.0`

**(5) Loss**：`--loss_type {bce, focal}`，`--focal_alpha 0.1`，`--focal_gamma 2.0`。

**(6) 稀疏优化**：
- `--sparse_lr 0.05`（Adagrad）
- `--sparse_weight_decay 0.0`
- `--reinit_sparse_after_epoch 1`：从第 N epoch 末起做冷重启
- `--reinit_cardinality_threshold 0`：vocab > 阈值的 emb 才重启（0 = 永不重启）

**(7) Embedding 控制**：
- `--emb_skip_threshold 0`：vocab > 阈值的特征不建 embedding 表（前向输出零向量）
- `--seq_id_threshold 10000`：seq 内 vocab > 阈值的特征额外加 `dropout(rate*2)`

**(8) NS Tokenizer**：
- `--ns_groups_json` 默认 `./ns_groups.json`，文件不存在则**每特征独立一组**
- `--ns_tokenizer_type {group, rankmixer}` 默认 rankmixer
- `--user_ns_tokens 0 / --item_ns_tokens 0`（0 = 用 group 数）

### 5.3 `main()` (train.py:208-358)

逐步：

1. **目录与日志**：`mkdir -p ckpt_dir log_dir tf_events_dir`、`set_seed(args.seed)`、`create_logger(<log_dir>/train.log)`、记下 `vars(args)` 全部超参，启动 TensorBoard `SummaryWriter`。

2. **schema 路径**：默认 `<data_dir>/schema.json`。

3. **解析 seq_max_lens**：把 `'seq_a:256,seq_b:256'` 分隔解析成 dict。

4. **数据加载**：`get_pcvr_data(...)` 返回 `train_loader, valid_loader, pcvr_dataset`（第三个用于读 schema）。

5. **NS 分组**：见 5.4 节。

6. **特征 spec**：
   ```python
   user_int_feature_specs = build_feature_specs(pcvr_dataset.user_int_schema,
                                                 pcvr_dataset.user_int_vocab_sizes)
   item_int_feature_specs = build_feature_specs(pcvr_dataset.item_int_schema,
                                                 pcvr_dataset.item_int_vocab_sizes)
   ```

7. **构建 model**：把 25+ 个超参打包为 `model_args` dict，调 `PCVRHyFormer(**model_args).to(device)`。

8. **打印模型规模**：
   ```python
   T = num_queries * num_sequences + num_ns
   logging.info(f"... num_ns={num_ns}, T={T}, d_model={d_model}, ...")
   total_params = sum(p.numel() for p in model.parameters())
   ```

9. **EarlyStopping**：
   ```python
   early_stopping = EarlyStopping(
       checkpoint_path=os.path.join(args.ckpt_dir, "placeholder", "model.pt"),
       patience=args.patience, label='model')
   ```
   `placeholder` 之后会被 trainer 改写成 `global_step{N}.layer=L.head=H.hidden=D.best_model`。

10. **ckpt_params**：`{layer, head, hidden}` ⇒ 用于命名 ckpt 子目录。

11. **构造 trainer 并 `trainer.train()`**，最后 `writer.close()`。

### 5.4 NS 分组转换 (train.py:255-268)

```python
if args.ns_groups_json and os.path.exists(args.ns_groups_json):
    with open(args.ns_groups_json) as f:
        cfg = json.load(f)
    user_fid_to_idx = {fid: i for i, (fid, _, _) in enumerate(pcvr_dataset.user_int_schema.entries)}
    item_fid_to_idx = {fid: i for i, (fid, _, _) in enumerate(pcvr_dataset.item_int_schema.entries)}
    user_ns_groups = [[user_fid_to_idx[f] for f in fids] for fids in cfg['user_ns_groups'].values()]
    item_ns_groups = [[item_fid_to_idx[f] for f in fids] for fids in cfg['item_ns_groups'].values()]
else:
    # 兜底：每特征一组
    user_ns_groups = [[i] for i in range(len(pcvr_dataset.user_int_schema.entries))]
    item_ns_groups = [[i] for i in range(len(pcvr_dataset.item_int_schema.entries))]
```

---

## 6. `model.py` — PCVRHyFormer 模型主体

代码组织（按行号大致）：
1. `ModelInput`（11-18）
2. RoPE 工具（26-92）
3. 基础模块：`SwiGLU`、`RoPEMultiheadAttention`、`CrossAttention`（100-312）
4. `RankMixerBlock`（315-412）
5. `MultiSeqQueryGenerator`（415-494）
6. 三种序列编码器 + `create_sequence_encoder`（502-842）
7. `MultiSeqHyFormerBlock`（850-980）
8. `GroupNSTokenizer` / `RankMixerNSTokenizer`（988-1189）
9. `PCVRHyFormer` 主类（1192-1714）

### 6.1 `ModelInput` NamedTuple (model.py:11-18)

```python
class ModelInput(NamedTuple):
    user_int_feats:    torch.Tensor      # (B, user_int_total_dim)
    item_int_feats:    torch.Tensor      # (B, item_int_total_dim)
    user_dense_feats:  torch.Tensor      # (B, user_dense_total_dim)
    item_dense_feats:  torch.Tensor      # (B, 0) 在本数据集
    seq_data:          dict              # {domain: (B, F, L)}
    seq_lens:          dict              # {domain: (B,)}
    seq_time_buckets:  dict              # {domain: (B, L)}
```

### 6.2 RotaryEmbedding (model.py:26-64)

构造时预算 `inv_freq` 与 `(cos_cached, sin_cached)`：
```python
inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2).float() / dim))     # (dim//2,)
t        = torch.arange(max_seq_len)                                    # (max_seq_len,)
freqs    = torch.outer(t, inv_freq)                                     # (max_seq_len, dim//2)
emb      = torch.cat([freqs, freqs], dim=-1)                            # (max_seq_len, dim)
cos_cached = emb.cos().unsqueeze(0)                                     # (1, max_seq_len, dim)
sin_cached = emb.sin().unsqueeze(0)
```
全部 `register_buffer(persistent=False)`：参与 .to(device) 但不进 state_dict。

`forward(seq_len, device)` 只做切片：`cos_cached[:, :seq_len, :].to(device)`。**不做动态扩展** ⇒ `torch.compile()` 友好。

### 6.3 `rotate_half` 与 `apply_rope_to_tensor` (model.py:67-92)

```python
def rotate_half(x):
    x1, x2 = x[..., :x.shape[-1]//2], x[..., x.shape[-1]//2:]
    return torch.cat([-x2, x1], dim=-1)

def apply_rope_to_tensor(x, cos, sin):     # x: (B, H, L, head_dim)
    L = x.shape[2]
    cos_ = cos[:, :L, :].unsqueeze(1)      # (1, 1, L, head_dim)
    sin_ = sin[:, :L, :].unsqueeze(1)
    return x * cos_ + rotate_half(x) * sin_
```

### 6.4 `SwiGLU` (model.py:100-114)

```python
class SwiGLU(nn.Module):
    def __init__(self, d_model, hidden_mult=4):
        hidden_dim = d_model * hidden_mult
        self.fc     = nn.Linear(d_model, 2 * hidden_dim)   # 一次得到 (x1, x2)
        self.fc_out = nn.Linear(hidden_dim, d_model)
    def forward(self, x):
        x = self.fc(x)
        x1, x2 = x.chunk(2, dim=-1)
        return self.fc_out(x1 * F.silu(x2))                # gate = SiLU(x2)
```

### 6.5 `RoPEMultiheadAttention` (model.py:117-241) ★

构造：5 个 `nn.Linear(d_model, d_model)` ⇒ `W_q / W_k / W_v / W_o / W_g`（gate）。
**特殊初始化**：`W_g.weight = 0; W_g.bias = 1` ⇒ 训练初期 `sigmoid(W_g(query)) = sigmoid(1) ≈ 0.731`，相当于"预热"门控不直接关掉信号。

forward 步骤（model.py:182-241）：
1. **线性投影**：Q/K/V = W_q/k/v(query/key/value)，shape `(B, L, D)`。
2. **多头 reshape**：`view(B, L, H, head_dim).transpose(1, 2)` ⇒ `(B, H, L, head_dim)`。
3. **RoPE 应用**：
   ```python
   if rope_cos is not None:
       K = apply_rope_to_tensor(K, rope_cos, rope_sin)        # K 永远旋
       if self.rope_on_q:
           q_cos = q_rope_cos if q_rope_cos is not None else rope_cos
           q_sin = q_rope_sin if q_rope_sin is not None else rope_sin
           Q = apply_rope_to_tensor(Q, q_cos, q_sin)          # Q 可选用专用 RoPE
   ```
4. **构造 attn_mask**：`key_padding_mask (B, Lk)` 取反扩展为 `(B, H, Lq, Lk)` 给 SDPA；附加 `attn_mask`（causal）合并。
5. **计算**：`F.scaled_dot_product_attention(Q, K, V, attn_mask=..., dropout_p=...)`。
6. **NaN 防护**：`out = torch.nan_to_num(out, nan=0.0)`（全 padding 时 softmax 是 NaN，置 0 后残差不会污染）。
7. **门控输出**：
   ```python
   out = out.transpose(1,2).contiguous().view(B, Lq, d_model)
   G = self.W_g(query)                # (B, Lq, D)
   out = out * torch.sigmoid(G)       # element-wise gate
   out = self.W_o(out)
   return out, None
   ```

### 6.6 `CrossAttention` (model.py:244-312)

包装 `RoPEMultiheadAttention(rope_on_q=False)`（cross-attn 时 Q 来自 query token，没有"位置"对应的 RoPE）。Pre-LN 模式下：
```python
residual = query
query    = self.norm_q(query)
key_value= self.norm_kv(key_value)
out, _   = self.attn(query, key_value, key_value, key_padding_mask=mask, rope_cos=..., rope_sin=...)
out      = residual + out
```

### 6.7 `RankMixerBlock` (model.py:315-412) ★ 关键新组件

三种模式：
- `'none'`：恒等映射，`__init__` 不建任何子模块。
- `'ffn_only'`：仅 per-token FFN（pre-LN + GELU + Dropout + post-LN 残差）。
- `'full'`：先 token mixing，再 FFN。**要求 `d_model % T == 0`**，记 `d_sub = d_model // T`。

`token_mixing(Q)` (model.py:358-382)：完全无参的 reshape+transpose：
```python
B, T, D = Q.shape
Q_split   = Q.view(B, T, self.T, self.d_sub)        # (B, T, T, d_sub)
Q_rewired = Q_split.transpose(1, 2).contiguous()    # (B, T, T, d_sub) — token/head 轴互换
Q_hat     = Q_rewired.view(B, T, D)
```

forward (model.py:384-412)：
```python
if self.mode == 'none':  return Q
Q_hat = self.token_mixing(Q) if self.mode=='full' else Q
x = self.norm(Q_hat)               # Pre-LN
x = self.fc1(x); x = F.gelu(x); x = self.dropout(x)
Q_e = self.fc2(x)
Q_boost = Q + Q_e                  # 残差用原 Q
Q_boost = self.post_norm(Q_boost)  # Post-LN（双 LN 增强稳定性）
return Q_boost
```

### 6.8 `MultiSeqQueryGenerator` (model.py:415-494)

输入：`ns_tokens (B, num_ns, D)`、`seq_tokens_list[i] (B, L_i, D)`、`seq_padding_masks[i] (B, L_i)`。

构造：
```python
global_info_dim = (num_ns + 1) * d_model       # ns 全部 + 一个 mean-pool seq
self.global_info_norm = nn.LayerNorm(global_info_dim)
self.query_ffns_per_seq = ModuleList of S × ModuleList of Nq × Sequential(
    Linear(global_info_dim, d_model*hidden_mult), SiLU(),
    Linear(d_model*hidden_mult, d_model), LayerNorm(d_model))
```
注意是 **S × Nq 个独立 FFN**（不共享）。

forward：
```python
ns_flat = ns_tokens.view(B, -1)                          # (B, num_ns*D)
for i in range(S):
    valid_mask = ~seq_padding_masks[i]                   # True = 有效
    seq_sum    = (seq_tokens_list[i] * valid_mask.unsqueeze(-1).float()).sum(dim=1)  # (B, D)
    seq_count  = valid_mask.sum(dim=1, keepdim=True).float().clamp(min=1)            # (B, 1)
    seq_pooled = seq_sum / seq_count                                                 # mean pool
    global_info = torch.cat([ns_flat, seq_pooled], dim=-1)                          # (B, (num_ns+1)*D)
    global_info = self.global_info_norm(global_info)
    queries     = [ffn(global_info) for ffn in self.query_ffns_per_seq[i]]           # Nq 个 (B, D)
    q_tokens    = torch.stack(queries, dim=1)                                        # (B, Nq, D)
    q_tokens_list.append(q_tokens)
return q_tokens_list
```

### 6.9 三种序列编码器

#### (a) `SwiGLUEncoder` (model.py:502-541) — 无 attention，最快
```python
residual = x
x = self.norm(x); x = self.swiglu(x); x = self.dropout(x)
return residual + x, key_padding_mask
```
忽略 `rope_cos/sin`（**kwargs 吃掉）。

#### (b) `TransformerEncoder` (model.py:544-614) — 标准 Pre-LN
```python
# Self-Attention
residual = x; x = self.norm1(x)
x, _ = self.self_attn(x, x, x, key_padding_mask=mask, rope_cos=..., rope_sin=...)
x = residual + x
# FFN: Linear→GELU→Dropout→Linear→Dropout
residual = x; x = self.norm2(x); x = self.ffn(x); x = residual + x
return x, key_padding_mask
```

#### (c) `LongerEncoder` (model.py:616-808) — Top-K 截尾压缩

构造：共享一个 `RoPEMultiheadAttention(rope_on_q=True)`，两个 Pre-LN（`norm_q`, `norm_kv`），一个 Pre-LN FFN。

`_gather_top_k(x, mask)` (model.py:668-719)：选每个样本"最近 top_k 个有效 token"：
```python
valid_len = (~mask).sum(dim=1)                              # (B,) 真实长度
actual_k  = clamp(valid_len, max=top_k)                     # (B,)
start_pos = valid_len - actual_k                            # 起始下标 (B,)
offsets   = arange(top_k).unsqueeze(0).expand(B, -1)        # (B, top_k)
indices   = start_pos.unsqueeze(1) + offsets                # (B, top_k)
indices   = clamp(indices, 0, L-1)                          # 防越界
top_k_tokens = gather(x, dim=1, index=indices.unsqueeze(-1).expand(-1,-1,D))
# 重建 padding mask：前 (top_k - actual_k) 位是 padding
new_padding_mask = arange(top_k) < (top_k - actual_k).unsqueeze(1)
top_k_tokens = top_k_tokens * (~new_padding_mask).unsqueeze(-1).float()
return top_k_tokens, new_padding_mask, indices               # indices 用于 Q-side RoPE
```

`forward` 分支：
- **L > top_k**（首层）：cross-attn，Q = top_k token，K/V = 全 seq。
  - 用 `q_pos_indices` 在全局 `rope_cos/sin` 中 `gather` 出 Q 端 RoPE：
    ```python
    cos_expanded = rope_cos.expand(B, -1, -1)
    idx = q_pos_indices.unsqueeze(-1).expand(-1, -1, head_dim)
    q_rope_cos = gather(cos_expanded, 1, idx)
    ```
  - 这样 Q 端用的是它在原序列中的真实位置，K 端是完整序列位置 ⇒ 相对位置编码正确。
- **L ≤ top_k**（后续层）：自注意力，可选 causal mask。

返回 `(out, new_mask)`，下游 `MultiSeqHyFormerBlock` 用 `new_mask` 替换原 mask。

#### `create_sequence_encoder(encoder_type, ...)` (model.py:811-842) — 工厂

### 6.10 `MultiSeqHyFormerBlock` (model.py:850-980) ★

构造：
```python
self.seq_encoders = ModuleList of S × create_sequence_encoder(...)   # 每序列独立
self.cross_attns  = ModuleList of S × CrossAttention(...)            # 每序列独立
n_total = num_queries * num_sequences + num_ns
self.mixer = RankMixerBlock(d_model, n_total, hidden_mult, dropout, mode=rank_mixer_mode)
```

forward 五步（每个 block 一次）：
```python
# 1. Sequence Evolution (per-domain)
for i in range(S):
    next_seqs[i], next_masks[i] = self.seq_encoders[i](seq_tokens_list[i], seq_padding_masks[i],
                                                       rope_cos=rope_cos_list[i],
                                                       rope_sin=rope_sin_list[i])

# 2. Query Decoding (per-domain)
for i in range(S):
    decoded_qs[i] = self.cross_attns[i](q_tokens_list[i], next_seqs[i], next_masks[i],
                                        rope_cos=rope_cos_list[i], rope_sin=rope_sin_list[i])

# 3. Token Fusion
combined = torch.cat(decoded_qs + [ns_tokens], dim=1)    # (B, Nq*S + num_ns, D)

# 4. Query Boosting
boosted = self.mixer(combined)                           # token mixing + per-token FFN

# 5. Split back
offset = 0
for i in range(S):
    next_q_list.append(boosted[:, offset:offset+Nq, :]); offset += Nq
next_ns = boosted[:, offset:, :]
return next_q_list, next_ns, next_seqs, next_masks
```

### 6.11 `GroupNSTokenizer` (model.py:988-1067)

构造：
- 每个 fid 一张 embedding 表 `nn.Embedding(vs+1, emb_dim, padding_idx=0)`；如果 `vs<=0` 或 `vs > emb_skip_threshold` ⇒ 不建表，对应位置存 None。
- 用 `_emb_index` 把 fid 索引映射到 `self.embs` 的真实下标（-1 表示被跳过）。
- 每个 group 一个 projection：`Sequential(Linear(len(group)*emb_dim, d_model), LayerNorm(d_model))`。

forward：
```python
for group, proj in zip(self.groups, self.group_projs):
    fid_embs = []
    for fid_idx in group:
        vs, offset, length = self.feature_specs[fid_idx]
        emb_real_idx = self._emb_index[fid_idx]
        if emb_real_idx == -1:
            fid_emb = int_feats.new_zeros(B, emb_dim)              # 跳过的特征出零向量
        else:
            emb_layer = self.embs[emb_real_idx]
            if length == 1:
                fid_emb = emb_layer(int_feats[:, offset].long())    # 直接 lookup
            else:
                vals  = int_feats[:, offset:offset+length].long()   # (B, length)
                emb_all = emb_layer(vals)                            # (B, length, emb_dim)
                mask  = (vals != 0).float().unsqueeze(-1)
                count = mask.sum(dim=1).clamp(min=1)
                fid_emb = (emb_all * mask).sum(dim=1) / count        # 多值 → mean pool（忽略 padding=0）
        fid_embs.append(fid_emb)
    cat_emb = torch.cat(fid_embs, dim=-1)                            # (B, len(group)*emb_dim)
    tokens.append(F.silu(proj(cat_emb)).unsqueeze(1))                # (B, 1, D)
return torch.cat(tokens, dim=1)                                       # (B, num_groups, D)
```

### 6.12 `RankMixerNSTokenizer` (model.py:1070-1189)

与 Group 版本最大区别：**所有 fid emb 拼成一条长向量，再切成 `num_ns_tokens` 段**。

构造：
```python
total_num_fids = sum(len(g) for g in groups)
total_emb_dim  = total_num_fids * emb_dim
self.chunk_dim       = math.ceil(total_emb_dim / num_ns_tokens)     # 每 token 长度
self.padded_total_dim= chunk_dim * num_ns_tokens
self._pad_size       = padded_total_dim - total_emb_dim             # 末尾零填充长度
self.token_projs     = ModuleList of num_ns_tokens × Sequential(
                          Linear(chunk_dim, d_model), LayerNorm(d_model))
```

forward：
```python
all_embs = []
for group in self.groups:
    for fid_idx in group:
        # 与 GroupNSTokenizer 相同的 emb lookup + mean pool 逻辑
        all_embs.append(fid_emb)                                    # (B, emb_dim)
cat_emb = torch.cat(all_embs, dim=-1)                               # (B, total_emb_dim)
if self._pad_size > 0:
    cat_emb = F.pad(cat_emb, (0, self._pad_size))                   # 末尾补零
chunks = cat_emb.split(self.chunk_dim, dim=-1)                      # num_ns_tokens 份
tokens = [F.silu(proj(chunk)).unsqueeze(1) for chunk, proj in zip(chunks, token_projs)]
return torch.cat(tokens, dim=1)                                      # (B, num_ns_tokens, D)
```

**优势**：`num_ns_tokens` 完全可调，可以与 `T % d_model == 0` 解耦匹配。

### 6.13 `PCVRHyFormer.__init__` (model.py:1192-1452) — 大头

逐段：

**(a) seq_domains 排序**（model.py:1239）：`self.seq_domains = sorted(seq_vocab_sizes.keys())` ⇒ 保证 dict 顺序差异不影响模型。

**(b) NS Tokenizer 构造**（model.py:1248-1296）：根据 `ns_tokenizer_type` 二选一。`rankmixer` 模式下若 `user_ns_tokens=0` 自动回落为组数。

**(c) Dense projection**（model.py:1298-1316）：
```python
self.has_user_dense = user_dense_dim > 0
if self.has_user_dense:
    self.user_dense_proj = Sequential(Linear(user_dense_dim, d_model), LayerNorm(d_model))
# item 同理（实际为 0 ⇒ 不建）
self.num_ns = num_user_ns + has_user_dense + num_item_ns + has_item_dense
```

**(d) `T` 约束检查**（model.py:1318-1326）：
```python
T = num_queries * num_sequences + num_ns
if rank_mixer_mode == 'full' and d_model % T != 0:
    valid = [t for t in range(1, d_model+1) if d_model % t == 0]
    raise ValueError(f"... Valid T values: {valid}")
```

**(e) 序列 embedding 工厂**（model.py:1328-1374）：`_make_seq_embs(vocab_sizes)` 内部函数，对每个 fid 决定建/不建 emb；返回 `(module_list, index_map, is_id_list)`。`is_id` 由 `vs > seq_id_threshold` 判定，决定前向时是否额外 dropout。

为每个 domain 建 `Sequential(Linear(F*emb_dim, d_model), LayerNorm(d_model))` 作为 `_seq_proj[domain]`。

**(f) 时间桶 embedding**（model.py:1376-1378）：`nn.Embedding(num_time_buckets=65, d_model, padding_idx=0)`。

**(g) 装配 HyFormer**（model.py:1380-1406）：
- `MultiSeqQueryGenerator(d_model, num_ns, num_queries, num_sequences, hidden_mult)`
- `nn.ModuleList([MultiSeqHyFormerBlock(...) for _ in range(num_hyformer_blocks)])`

**(h) RoPE**（model.py:1408-1413）：仅 `use_rope=True` 时建 `RotaryEmbedding(dim=head_dim, base=rope_base)`。

**(i) 输出层**（model.py:1416-1431）：
```python
self.output_proj = Sequential(Linear(num_queries*num_sequences*d_model, d_model), LayerNorm(d_model))
self.emb_dropout = nn.Dropout(dropout_rate)
self.clsfier    = Sequential(Linear(d_model, d_model), LayerNorm(d_model), SiLU(),
                             Dropout(dropout_rate), Linear(d_model, action_num))
```

**(j) `_init_params()`**（model.py:1454-1468）：所有 embedding 用 `xavier_normal_`，再把 `weight[0, :] = 0`（padding 行恒为零，配合 `padding_idx=0`）。

### 6.14 `reinit_high_cardinality_params(threshold)` (model.py:1470-1529)

冷重启策略，在 epoch 末被 trainer 调用：
```python
reinit_ptrs = set()
for domain in seq_domains:
    for i, vs in enumerate(vocab_sizes[domain]):
        emb = self._seq_embs[domain][emb_index[i]]
        if vs > threshold:
            xavier_normal_(emb.weight); emb.weight[0, :] = 0
            reinit_ptrs.add(emb.weight.data_ptr())
# user_ns_tokenizer / item_ns_tokenizer 的 emb 也同样处理
# time_embedding 永不重启
return reinit_ptrs   # 用于 trainer 区分"被重启 vs 保留状态"
```

### 6.15 `get_sparse_params` / `get_dense_params` (model.py:1531-1542)

```python
def get_sparse_params(self):
    sparse_ptrs = set()
    for module in self.modules():
        if isinstance(module, nn.Embedding):
            sparse_ptrs.add(module.weight.data_ptr())
    return [p for p in self.parameters() if p.data_ptr() in sparse_ptrs]

def get_dense_params(self):
    sparse_ptrs = {p.data_ptr() for p in self.get_sparse_params()}
    return [p for p in self.parameters() if p.data_ptr() not in sparse_ptrs]
```
**为何用 `data_ptr()`**：因为 module 嵌套关系下同一个 `Parameter` 可能被多次访问；`data_ptr()` 是地址级唯一标识。

### 6.16 `_embed_seq_domain` (model.py:1544-1574)

输入 `seq (B, S=F, L)` 表示某 domain 的 F 个 sideinfo 列各取了 L 长度。
```python
emb_list = []
for i in range(F):                                     # 这里的 S 实际是 sideinfo_fid 数
    real_idx = emb_index[i]
    if real_idx == -1:
        emb_list.append(seq.new_zeros(B, L, emb_dim))   # 跳过的特征
    else:
        emb = sideinfo_embs[real_idx]
        e = emb(seq[:, i, :])                          # (B, L, emb_dim)
        if is_id[i] and self.training:
            e = self.seq_id_emb_dropout(e)             # 高基数特征额外 dropout
        emb_list.append(e)
cat_emb   = torch.cat(emb_list, dim=-1)                # (B, L, F*emb_dim)
token_emb = F.gelu(proj(cat_emb))                      # (B, L, D)
if self.num_time_buckets > 0:
    token_emb = token_emb + self.time_embedding(time_bucket_ids)  # 加性时间桶
return token_emb
```

### 6.17 `_make_padding_mask` (model.py:1576-1582)

```python
idx = torch.arange(max_len, device=...).unsqueeze(0)
return idx >= seq_len.unsqueeze(1)            # True = padding，与 attention 接口一致
```

### 6.18 `_run_multi_seq_blocks` (model.py:1584-1632)

```python
if apply_dropout:
    q_tokens_list   = [self.emb_dropout(q) for q in q_tokens_list]
    ns_tokens       = self.emb_dropout(ns_tokens)
    seq_tokens_list = [self.emb_dropout(s) for s in seq_tokens_list]

for block in self.blocks:
    rope_cos_list = rope_sin_list = None
    if self.rotary_emb is not None:
        rope_cos_list, rope_sin_list = [], []
        for seq_i in curr_seqs:
            cos, sin = self.rotary_emb(seq_i.shape[1], seq_i.device)
            rope_cos_list.append(cos); rope_sin_list.append(sin)
    curr_qs, curr_ns, curr_seqs, curr_masks = block(
        curr_qs, curr_ns, curr_seqs, curr_masks,
        rope_cos_list=rope_cos_list, rope_sin_list=rope_sin_list)

all_q  = torch.cat(curr_qs, dim=1)                  # (B, Nq*S, D)
output = all_q.view(B, -1)                          # (B, Nq*S*D)
output = self.output_proj(output)                   # (B, D)
return output
```

注意每个 block 重新算 RoPE（因为 LongerEncoder 会改变序列长度）。

### 6.19 `forward(inputs)` (model.py:1634-1675)

```python
# 1. NS tokens
user_ns = self.user_ns_tokenizer(inputs.user_int_feats)
item_ns = self.item_ns_tokenizer(inputs.item_int_feats)
ns_parts = [user_ns]
if self.has_user_dense:
    ns_parts.append(F.silu(self.user_dense_proj(inputs.user_dense_feats)).unsqueeze(1))  # (B, 1, D)
ns_parts.append(item_ns)
if self.has_item_dense:
    ns_parts.append(F.silu(self.item_dense_proj(inputs.item_dense_feats)).unsqueeze(1))
ns_tokens = torch.cat(ns_parts, dim=1)                                                    # (B, num_ns, D)

# 2. Embed each sequence
for domain in self.seq_domains:
    tokens = self._embed_seq_domain(...)
    seq_tokens_list.append(tokens)
    seq_masks_list.append(self._make_padding_mask(seq_lens[domain], seq.shape[2]))

# 3. Generate queries
q_tokens_list = self.query_generator(ns_tokens, seq_tokens_list, seq_masks_list)

# 4. HyFormer blocks
output = self._run_multi_seq_blocks(q_tokens_list, ns_tokens, seq_tokens_list,
                                    seq_masks_list, apply_dropout=self.training)

# 5. Classifier
return self.clsfier(output)                                                                # (B, action_num)
```

### 6.20 `predict(inputs)` (model.py:1677-1714)

与 forward 几乎相同，区别：
- `apply_dropout=False`（验证/推理）
- 返回 `(logits, output)` —— 多返回了倒数第二层 embedding，方便检索类下游任务复用。

---

## 7. `trainer.py` — 训练流程

### 7.1 `__init__` (trainer.py:38-113)

关键属性：
- `schema_path` / `ns_groups_path`：sidecar 来源路径（每次 best ckpt 都会复制）。
- 双优化器（trainer.py:75-94）：
  ```python
  if hasattr(model, 'get_sparse_params'):
      sparse_params = model.get_sparse_params()
      dense_params  = model.get_dense_params()
      self.sparse_optimizer = torch.optim.Adagrad(sparse_params, lr=sparse_lr,
                                                  weight_decay=sparse_weight_decay)
      self.dense_optimizer  = torch.optim.AdamW(dense_params, lr=lr, betas=(0.9, 0.98))
  else:
      self.sparse_optimizer = None
      self.dense_optimizer  = torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.98))
  ```
- `train_config`：dict 形式的全部 args（来自 `vars(args)`），用于序列化到 sidecar。

### 7.2 `_build_step_dir_name(global_step, is_best=False)` (trainer.py:115-126)

```python
parts = [f"global_step{global_step}"]
for key in ("layer", "head", "hidden"):
    if key in self.ckpt_params:
        parts.append(f"{key}={self.ckpt_params[key]}")
name = ".".join(parts)
if is_best: name += ".best_model"
return name
# 示例: "global_step2500.layer=2.head=4.hidden=64.best_model"
```

### 7.3 `_write_sidecar_files(ckpt_dir)` (trainer.py:128-168)

落盘三个 sidecar：
- `schema.json`（`shutil.copy2`）—— 推理时重建 dataset。
- `ns_groups.json`（如有）—— 推理时重建 NS tokenizer。
- `train_config.json`（`json.dump(train_config, indent=2)`）—— 全部超参。

`ns_groups.json` 复制后，会在 `train_config.json` 里把 `ns_groups_json` 字段重写为 `os.path.basename(ns_groups_path)`，让 ckpt 可移植。

### 7.4 `_save_step_checkpoint` (trainer.py:170-195)

```python
dir_name = self._build_step_dir_name(global_step, is_best=is_best)
ckpt_dir = os.path.join(self.save_dir, dir_name)
os.makedirs(ckpt_dir, exist_ok=True)
if not skip_model_file:
    torch.save(self.model.state_dict(), os.path.join(ckpt_dir, "model.pt"))
self._write_sidecar_files(ckpt_dir)
```
`skip_model_file=True` 用于 EarlyStopping 已自行写过 model.pt 的场景，避免重复 IO。

### 7.5 `_remove_old_best_dirs` (trainer.py:197-204)

```python
pattern = os.path.join(self.save_dir, "global_step*.best_model")
for old_dir in glob.glob(pattern):
    shutil.rmtree(old_dir)
```
保证磁盘上始终只有一个 `*.best_model` 目录。

### 7.6 `_handle_validation_result` (trainer.py:218-287) ★ 微妙逻辑

目的：避免在"AUC 没提升"时仍然创建空目录，但又要保证 EarlyStopping 内部计数和 sidecar 落盘原子一致。

四步：
1. 用 `EarlyStopping` 同款判定预估"是否新 best"：`val_auc > old_best + delta`。
2. **不新 best**：直接调 `early_stopping(val_auc, model, extra)` 让计数器累加，**不动磁盘**。
3. **新 best**：
   ```python
   best_dir = <save_dir>/global_step{N}.layer=...best_model
   self.early_stopping.checkpoint_path = best_dir/model.pt
   self._remove_old_best_dirs()                   # 先清旧
   self.early_stopping(val_auc, model, extra)     # 写 model.pt
   ```
4. 仅当 `EarlyStopping.best_score` 真的变化（确认是新 best）才写 sidecar：
   ```python
   if self.early_stopping.best_score != old_best and os.path.exists(checkpoint_path):
       self._save_step_checkpoint(total_step, is_best=True, skip_model_file=True)
   ```

### 7.7 `train()` 主循环 (trainer.py:289-376)

```python
self.model.train()
total_step = 0
for epoch in range(1, num_epochs + 1):
    train_pbar = tqdm(enumerate(train_loader), total=len(train_loader), dynamic_ncols=True)
    loss_sum = 0.0
    for step, batch in train_pbar:
        loss = self._train_step(batch)
        total_step += 1; loss_sum += loss
        if writer: writer.add_scalar('Loss/train', loss, total_step)
        train_pbar.set_postfix({"loss": f"{loss:.4f}"})

        # step 级验证（可选）
        if eval_every_n_steps > 0 and total_step % eval_every_n_steps == 0:
            val_auc, val_logloss = self.evaluate(epoch=epoch)
            self.model.train(); torch.cuda.empty_cache()
            if writer:
                writer.add_scalar('AUC/valid', val_auc, total_step)
                writer.add_scalar('LogLoss/valid', val_logloss, total_step)
            self._handle_validation_result(total_step, val_auc, val_logloss)
            if early_stopping.early_stop: return

    logging.info(f"Epoch {epoch}, Average Loss: {loss_sum / len(train_loader)}")

    # epoch 级验证（强制）
    val_auc, val_logloss = self.evaluate(epoch=epoch)
    self.model.train(); torch.cuda.empty_cache()
    self._handle_validation_result(total_step, val_auc, val_logloss)
    if early_stopping.early_stop: break

    # ===== 稀疏冷重启 (MultiEpoch) =====
    if epoch >= reinit_sparse_after_epoch and self.sparse_optimizer is not None:
        # 1. 按 data_ptr() 快照旧 Adagrad state
        old_state = {p.data_ptr(): self.sparse_optimizer.state[p]
                     for group in self.sparse_optimizer.param_groups
                     for p in group['params']
                     if p.data_ptr() in self.sparse_optimizer.state}
        # 2. 重启高基数 emb（model 内部用 xavier_normal_）
        reinit_ptrs = self.model.reinit_high_cardinality_params(reinit_cardinality_threshold)
        # 3. 重建 Adagrad
        sparse_params = self.model.get_sparse_params()
        self.sparse_optimizer = torch.optim.Adagrad(sparse_params, lr=sparse_lr,
                                                    weight_decay=sparse_weight_decay)
        # 4. 恢复未被重启的低基数参数的 Adagrad 累积统计
        for p in sparse_params:
            if p.data_ptr() not in reinit_ptrs and p.data_ptr() in old_state:
                self.sparse_optimizer.state[p] = old_state[p.data_ptr()]
```

> **MultiEpoch 论文**：[KuaiShou Tech, "MultiEpoch: Reusing Training Data for CTR Prediction"](https://arxiv.org/pdf/2305.19531) — 高基数 emb 在多 epoch 后过拟合严重，定期冷启 + 保留低基数累积是缓解手段。

### 7.8 `_make_model_input(device_batch)` (trainer.py:378-400)

```python
seq_domains = device_batch['_seq_domains']
seq_data, seq_lens, seq_time_buckets = {}, {}, {}
for domain in seq_domains:
    seq_data[domain]   = device_batch[domain]
    seq_lens[domain]   = device_batch[f'{domain}_len']
    B, _, L = device_batch[domain].shape
    seq_time_buckets[domain] = device_batch.get(f'{domain}_time_bucket',
                                                torch.zeros(B, L, dtype=long, device=device))
return ModelInput(user_int_feats=..., item_int_feats=..., user_dense_feats=...,
                  item_dense_feats=..., seq_data=seq_data, seq_lens=seq_lens,
                  seq_time_buckets=seq_time_buckets)
```

### 7.9 `_train_step` (trainer.py:402-428)

```python
device_batch = self._batch_to_device(batch)
label = device_batch['label'].float()

self.dense_optimizer.zero_grad()
if self.sparse_optimizer is not None:
    self.sparse_optimizer.zero_grad()

logits = self.model(self._make_model_input(device_batch)).squeeze(-1)   # (B,)

if self.loss_type == 'focal':
    loss = sigmoid_focal_loss(logits, label, alpha=focal_alpha, gamma=focal_gamma)
else:
    loss = F.binary_cross_entropy_with_logits(logits, label)

loss.backward()
torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0, foreach=False)
#                                                                    ^ 关键：foreach=True 在某些张量形状下触发 PyTorch _foreach_norm CUDA bug

self.dense_optimizer.step()
if self.sparse_optimizer is not None:
    self.sparse_optimizer.step()

return loss.item()
```

### 7.10 `evaluate(epoch)` (trainer.py:430-481)

```python
self.model.eval()
all_logits_list, all_labels_list = [], []
with torch.no_grad():
    for step, batch in tqdm(enumerate(valid_loader), total=len(valid_loader)):
        logits, labels = self._evaluate_step(batch)
        all_logits_list.append(logits.detach().cpu())
        all_labels_list.append(labels.detach().cpu())

all_logits = torch.cat(all_logits_list)
all_labels = torch.cat(all_labels_list).long()

probs = torch.sigmoid(all_logits).numpy()
labels_np = all_labels.numpy()

# NaN 过滤（梯度爆炸时 logits 可能 NaN）
nan_mask = np.isnan(probs)
if nan_mask.any():
    probs     = probs[~nan_mask]
    labels_np = labels_np[~nan_mask]

if len(probs) == 0 or len(np.unique(labels_np)) < 2:
    auc = 0.0
else:
    auc = float(roc_auc_score(labels_np, probs))

valid_logits = all_logits[~torch.isnan(all_logits)]
valid_labels = all_labels[~torch.isnan(all_logits)]
logloss = F.binary_cross_entropy_with_logits(valid_logits, valid_labels.float()).item() \
          if len(valid_logits) > 0 else float('inf')

return auc, logloss
```

### 7.11 `_evaluate_step(batch)` (trainer.py:483-494)

```python
device_batch = self._batch_to_device(batch)
logits, _ = self.model.predict(self._make_model_input(device_batch))   # 用 predict 而非 forward
return logits.squeeze(-1), device_batch['label']
```

---

## 8. 关键设计思想总结

### 8.1 性能优化点

| 优化点 | 位置 | 效果 |
|---|---|---|
| 预分配 numpy buffer | `dataset.py:217-229` | 零分配，CPU 友好 |
| Fused 序列写入 | `dataset.py:595-612` | 单 pass 写 3D buffer |
| 列索引预编译 | `dataset.py:213-265` | 避免每行字符串查表 |
| RoPE cos/sin 预缓存 | `model.py:48-53` | 不动态扩展，`torch.compile` 友好 |
| `F.scaled_dot_product_attention` | `model.py:226` | 用 PyTorch 原生融合内核 |
| `set_sharing_strategy('file_system')` | `dataset.py:107` | 防多 worker 撑爆 `/dev/shm` |
| `clip_grad_norm_(foreach=False)` | `trainer.py:422` | 绕开 PyTorch CUDA bug |
| `data_ptr()` 区分 sparse/dense | `model.py:1531-1542` | 双优化器隔离 |

### 8.2 架构创新点

1. **Multi-Seq Query Decoding**：每个序列 domain 独立生成 query → 独立 cross-attn → token fusion → mixer。让模型同时利用多种行为序列，又共享 NS 上下文。
2. **RankMixer 无参 token mixing**：只用 reshape+transpose 实现跨令牌信息流。
3. **三种序列编码器自由切换**：SwiGLU（最快无 attn）、Transformer（标准）、Longer（长序列截尾压缩）。
4. **双优化器**：Adagrad 适合稀疏 emb 的"按维度自适应学习率"，AdamW 给 dense 模块带动量。
5. **稀疏冷重启 (MultiEpoch)**：按 `data_ptr()` 精准区分高/低基数 emb，仅重启高基数部分并保留低基数 Adagrad 累积。
6. **时间分桶 + 加性嵌入**：把绝对时间差离散为 65 桶，与 token embedding 直接相加。
7. **Q 端 RoPE 重映射**：LongerEncoder 用 `gather` 把 top_k 真实位置的 cos/sin 取出，让 cross-attn 中 Q-K 的相对位置编码仍然正确。
8. **NaN 防护层层落实**：attention NaN→0，evaluate 过滤 NaN，OOB id clip 到 0，padding 行 emb 恒零。

### 8.3 工程鲁棒性

- `emb_skip_threshold`：百万级特征不建表（前向出零向量），节省 GPU 显存。
- `seq_id_threshold`：高基数序列特征额外 dropout(rate*2) 抗过拟合。
- `_record_oob` + `dump_oob_stats`：完整记录 OOB 分布，可事后审计。
- ckpt 自带 sidecar (`schema.json` + `ns_groups.json` + `train_config.json`)：便携可复现。
- `EarlyStopping` 与 `_handle_validation_result` 联动：只在确认新 best 后才创建目录，避免空目录残留。
- 全套 `set_seed` 锁种子，cudnn 确定性模式（不丢吞吐）。

### 8.4 推荐阅读顺序

1. **`run.sh`** + **`ns_groups.json`** —— 5 分钟弄懂入口配置。
2. **`utils.py`** —— 工具铺垫。
3. **`dataset.py`** 中 `_load_schema → __init__ → _convert_batch`。
4. **`train.py`** 的 `parse_args → main`。
5. **`model.py`** 自底向上：`SwiGLU → RoPE → RoPEMHA → CrossAttention → seq_encoders → RankMixerBlock → MultiSeqQueryGenerator → MultiSeqHyFormerBlock → NSTokenizer → PCVRHyFormer.forward`。
6. **`trainer.py`**：`_train_step → evaluate → train → _handle_validation_result → 稀疏冷重启`。

---

## 附：超参速查表

| 类别 | 参数 | 默认 | 说明 |
|---|---|---|---|
| 模型 | `d_model` | 64 | 骨干隐维度 |
|  | `emb_dim` | 64 | 单表 embedding 维度 |
|  | `num_queries` | 1 | 每序列 query 数 |
|  | `num_hyformer_blocks` | 2 | block 堆叠层数 |
|  | `num_heads` | 4 | attn 头数（必须整除 d_model）|
|  | `seq_encoder_type` | transformer | swiglu/transformer/longer |
|  | `hidden_mult` | 4 | FFN 隐维倍数 |
|  | `dropout_rate` | 0.01 | 主 dropout 率 |
|  | `seq_top_k` | 50 | LongerEncoder 截尾长度 |
|  | `action_num` | 1 | 输出维（1=二分类）|
|  | `rank_mixer_mode` | full | full/ffn_only/none |
|  | `use_rope` | False | RoPE 总开关 |
| 数据 | `batch_size` | 256 | 训练/验证共用 |
|  | `buffer_batches` | 20 | shuffle 缓冲 |
|  | `valid_ratio` | 0.1 | 末尾切验证 |
|  | `seq_max_lens` | seq_a/b:256, seq_c/d:512 | 各 domain 截断 |
|  | `num_workers` | 16 (run.sh 用 8) | DataLoader worker |
| Loss | `loss_type` | bce | bce / focal |
|  | `focal_alpha` | 0.1 | 正样本权重 |
|  | `focal_gamma` | 2.0 | 聚焦因子 |
| Opt | `lr` | 1e-4 | AdamW (dense) |
|  | `sparse_lr` | 0.05 | Adagrad (emb) |
|  | `reinit_sparse_after_epoch` | 1 | 冷重启起始 epoch |
|  | `reinit_cardinality_threshold` | 0 | 重启基数阈值（0=不重启）|
| Emb | `emb_skip_threshold` | 0 (run.sh 用 1e6) | 跳过 emb 的 vocab 阈值 |
|  | `seq_id_threshold` | 10000 | 序列 id 特征额外 dropout 阈值 |
| NS | `ns_tokenizer_type` | rankmixer | group / rankmixer |
|  | `user_ns_tokens` | 0 (run.sh 用 5) | rankmixer 模式用户 token 数 |
|  | `item_ns_tokens` | 0 (run.sh 用 2) | rankmixer 模式物品 token 数 |
| 训练 | `num_epochs` | 999 | 通常被 EarlyStopping 截断 |
|  | `patience` | 5 | 早停忍耐次数 |
|  | `eval_every_n_steps` | 0 | 0 = 仅 epoch 末验证 |
