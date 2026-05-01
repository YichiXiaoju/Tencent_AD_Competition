# UniRec_V5

## 改动说明

### 1. 手工特征工程 × 4 个独立 NS token（V5 新增）

**涉及文件**：`dataset.py`、`model.py`、`trainer.py`

---

#### 1.1 动机与 Intuition

NS（Non-Sequence）token 承担"全局用户画像"的角色：它们在每一个 UniRECBlock 里与序列 token 做双向 cross-attention，决定了模型能从序列中聚合多少语义。原先的用户侧 NS token 全部来自离散 id embedding，天然缺乏以下几类信息：

| 缺失信息 | 为什么重要 |
|---------|-----------|
| **用户活跃节奏**（1d/7d/30d 行为量、行为加速度）| 高频用户与沉睡用户对同一广告的响应完全不同；这些统计量在 embedding 空间里很难被 id 隐式学出来 |
| **跨序列长度差异**（action/content/item 的有效长度） | 不同用户序列质量差异极大，模型知道"这条序列有多少有效 token"有助于合理分配注意力权重 |
| **target-aware pair 信号**（目标广告与历史行为的品类匹配度）| 相关性匹配是 CVR 预估最强的信号之一，靠注意力从 embedding 层"发现"这一关系需要更深的网络 |

把这三类信息分别投影成独立 NS token（而不是拼接进某个已有 token），有两个好处：
1. **表达独立**：每个 token 专注单一语义，不需要和 id 特征竞争参数
2. **梯度隔离**：投影层各自更新，不会因为某个特征量级偏大而污染其他特征的梯度

连同原有的 `user_dense` token，用户侧稠密 NS token 从 **1 个扩展到 4 个**，`num_ns` 从 8 → **11**（user_ns=5 + dense=4 + item_ns=2）。

---

#### 1.2 三组特征详解

##### Group A — 时间统计特征（6 维，`feat_time`）
> 数据来源：`content_seq`（seq_b）时间戳 fid=41，`label_time = request_timestamp`

```
time_diff[j] = label_time − content_seq_ts[j]   (只取 > 0 的有效值)

cnt_1d       = #{diff < 86400}  / 50          → 近 1 天行为密度
cnt_7d       = #{diff < 604800} / 200         → 近 7 天行为密度
cnt_30d      = #{diff < 2592000} / 500        → 近 30 天行为密度
last_act     = log1p(min diff) / log1p(30d)  → 最近一次行为的时间距离
accel        = cnt_7d_raw / (cnt_30d_raw + ε) → 近期活跃加速度（∈ [0,1]）
span         = log1p(max−min) / log1p(30d)   → 行为时间跨度
```

选 content_seq 而非 item_seq 是因为它最长、最稳定，统计量方差最小。
`cnt_*` 选 content_seq 最长 256 步，即使高频用户 cnt_1d 最大约 256/50=5.1，不会数值爆炸。

##### Group B — 序列统计特征（5 维，`feat_seq_stat`）
> 数据来源：三条序列的有效长度 + item_seq fid=29（item_id）+ item_seq 时间戳 fid=27

```
action_len   = len(action_seq non-zero positions) / 1000  → 行为序列活跃度
content_len  = len(content_seq valid positions)   / 1000  → 内容消费量
item_len     = len(item_seq valid positions)       / 500   → 商品浏览量
item_unique  = |unique non-zero item_ids in item_seq| / 500 → 兴趣宽度
item_recency = log1p(min time_diff in item_seq) / log1p(30d) → 最近一次商品行为距今
```

`action_seq` 经过稀疏压缩（仅保留 non-zero 行），其 `_len` 直接反映真实活跃步数。

##### Group C — Pair 交叉特征（3 维，`feat_pair`）
> 数据来源：目标广告 fid=13（category_id）× item_seq fid=13（category 列）+ 时间戳

```
cat_match_ratio  = (item_seq_cat == target_cat).mean()     → 历史行为与目标品类的相关度
last_same_cat    = log1p(label_time − most_recent_same_cat_ts) / log1p(30d)
                   (若从未出现过同类，值固定为 1.0)          → 同类兴趣的冷热程度
cnt_7d_same_cat  = #{7d内 item_seq_cat == target_cat} / 20 → 近期同类行为频次
```

`last_same_cat = 1.0` 是一个有意义的"从未见过"哨兵——经 log1p 归一化后恰好对应 30 天前，模型可以通过 attention 区分"确实没点过"和"点过但时间很久"。

---

#### 1.3 代码改动位置

##### `dataset.py`

| 位置 | 内容 |
|------|------|
| `__init__`（`_seq_plan` 循环之后） | 预计算 `_feat_eng_seqc_cat_slot`、`_feat_eng_seqc_item_slot`、`_feat_eng_target_cat_offset` 三个索引，避免每 batch 重复查找 |
| `_convert_batch`（序列循环前） | 初始化 `_raw_ts_seqb = None`、`_raw_ts_seqc = None` |
| `_convert_batch`（时间桶计算内，`ts_padded` 填完之后） | 对 `seq_b`/`seq_c` 捕获 `ts_padded` 引用，保存原始秒级时间戳供后续计算 |
| `_convert_batch`（序列循环之后，`return result` 之前） | 计算 Group A/B/C，写入 `result['feat_time']`、`result['feat_seq_stat']`、`result['feat_pair']` |

Group A/B 全部向量化（numpy broadcast），Group C 因需逐样本 `np.unique` / mask 索引保留 Python loop（B=256 时约数千次简单操作，不是瓶颈）。

`_flush_buffer` 无需修改：三个新字段都是 `torch.Tensor`，会被 `torch.cat` 自动合并后随机打乱。

##### `model.py`

| 位置 | 内容 |
|------|------|
| `ModelInput`（NamedTuple） | 新增 `feat_time: Tensor`、`feat_seq_stat: Tensor`、`feat_pair: Tensor` 三个字段 |
| `PCVRHyFormer.__init__` | 新增 `self.feat_time_proj = nn.Linear(6, d_model)` 等三个投影层；`num_ns` 计算改为 `+3`；新增 logging 打印 num_ns 分解 |
| `forward()` & `predict()` | 在 `user_dense_tok` 之后、`item_ns` 之前，`ns_parts.extend([tok_time, tok_seq, tok_pair])` |

三个投影层故意不加 LayerNorm（与 `user_dense_proj` 有 LN 不同）：手工特征值域已控制在 [0, 2]，量级均匀，直接 SiLU 激活即可；加 LN 反而会抹掉量级信息。

##### `trainer.py`

| 位置 | 内容 |
|------|------|
| `_make_model_input` | 从 `device_batch` 取三个新字段；用 `.get(..., zeros_fallback)` 兼容旧 checkpoint |

---

#### 1.4 num_ns 变化

```
旧版 (V4)：  num_ns = user_ns(5) + user_dense(1) + item_ns(2)          = 8
新版 (V5)：  num_ns = user_ns(5) + user_dense(1) + feat_eng(3) + item_ns(2) = 11
```

使用 `block_type=unirec` 时无 RankMixer 的 `d_model % T == 0` 约束，`num_ns` 可以自由扩展。

---

