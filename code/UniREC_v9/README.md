# UniREC_v9

`UniREC_v9` 是一个围绕 user 侧 int/dense 对齐特征设计的
PCVRHyFormer 版本。它保留了多序列 HyFormer 主干、AMP 训练流程、序列
time-bucket embedding，以及结构化 token dropout；主要改动集中在：

```text
aligned user dense 特征如何进入 user int tokenizer
user dense 特征如何拆成多个语义 NS token
```

## 整体结构

V9 的输入最终会被组织成几类 token：

```text
user int NS tokens
user dense NS tokens
item int NS tokens
optional item dense NS token
seq_a / seq_b / seq_c / seq_d 的序列 timestep tokens
```

当前 `run.sh` 默认使用 RankMixer NS tokenizer，核心配置是：

```text
d_model = 72
num_queries = 2
user_ns_tokens = 5
item_ns_tokens = 2
user dense tokens = 3
sequence domains = 4
```

所以 RankMixer 的 token mixing 总 token 数是：

```text
T = num_queries * num_sequences + num_ns
  = 2 * 4 + (5 + 3 + 2)
  = 18
```

这里使用 `d_model=72`，是因为 full RankMixer 模式要求：

```text
d_model % T == 0
```

而：

```text
72 % 18 == 0
```

## 对齐关系如何发现

`train.py` 会从真实训练使用的 `schema.json` 中自动发现 user 侧的 aligned
fid。

一个 fid 会被认为是 aligned fid，需要满足：

```text
同一个 fid 同时出现在 user_int 和 user_dense 中
并且 user_int length == user_dense length
```

最终得到的 mapping 形式是：

```python
{
    user_int_feature_index: (dense_offset, dense_length)
}
```

这表示模型可以把相同位置的 int 和 dense 看成一对：

```text
user_int_feats_<fid>[j] <-> user_dense_feats_<fid>[j]
```

也就是：

```text
(id_1, value_1), (id_2, value_2), ...
```

## 两种对齐方式

V9 和 V6/V8 最大的区别是：V9 不再把所有 aligned dense 特征都用同一种方式处理。

它把 aligned fids 分成两类：

```text
62-66: stat alignment
89-91: quantile alignment
```

### Stat Alignment：fids 62-66

对于 fids：

```text
62, 63, 64, 65, 66
```

V9 保留 V6 的 residual value-conditioned alignment。

对每一个位置上的 `(id, value)` pair：

```text
id_emb = Embedding(id)
value_norm = sign(value) * log1p(abs(value))
value_norm = clamp(value_norm, -20, 20)
pair_delta = MLP([id_emb, value_norm])
pair_emb = id_emb + pair_delta
```

然后对这个 fid 里的所有有效位置做 masked mean pooling。

直观理解：

```text
同一个 ID，如果对应的 dense value 不同，最终 embedding 也可以有细微变化。
```

这种方式适合统计类、数值幅度有意义的 dense 特征。

### Quantile Alignment：fids 89-91

对于 fids：

```text
89, 90, 91
```

V9 不再使用 residual MLP，而是把 dense value 当成 quantile/rank 类信号处理。

对每一个位置上的 `(id, value)` pair：

```text
id_emb = Embedding(id)
value = clamp(value, -1, 1)
q_bin = round((value + 1) / 2 * 31)
q_emb = QuantileEmbedding(q_bin)
pos_emb = PositionEmbedding(position)
pair_emb = id_emb + q_emb + pos_emb
```

然后同样做 masked mean pooling。

这个设计保留了三类信息：

```text
这个位置是什么 ID
这个位置的 dense value 属于哪个 quantile bucket
这个 pair 在 aligned 向量里的位置
```

所以它更适合有顺序结构的 quantile-like dense 向量。

fids `61` 和 `87` 不走 int/dense pair alignment，它们只走 dense token 路径。

## User Dense Token 拆分

baseline 风格的模型通常会把所有 user dense 特征整体投影成一个 dense NS token。

V9 改成了三个 user dense NS token：

```text
token 1: fids 61, 87
token 2: fids 62-66
token 3: fids 89-91
```

三条路径分别是：

```text
61/87:
  L2 normalize -> Linear -> LayerNorm -> SiLU -> one NS token

62-66:
  clamp >= 0 -> log1p -> clamp [0, 20] -> Linear -> LayerNorm -> SiLU
  -> one NS token

89-91:
  clamp [-1, 1] -> 如果维度匹配则 reshape 成 3 x 10
  -> small Conv1d encoder -> LayerNorm -> SiLU -> one NS token
```

因此，在 V9 里，aligned dense value 会被使用两次：

```text
1. 作为每个 aligned ID 的 paired value，进入 user int tokenizer
2. 作为 grouped dense signal，进入三个 user dense NS token
```

这样做的目的不是删除 baseline dense token，而是把 dense 特征按语义拆开，让不同类型的
dense signal 用更合适的结构进入模型。

## 序列侧结构

V9 保留多序列结构。每个序列域独立 embedding：

```text
seq_a
seq_b
seq_c
seq_d
```

每个 timestep token 的构造过程是：

```text
side-info IDs
-> per-feature embeddings
-> concatenate
-> Linear/LayerNorm projection 到 d_model
-> 加上 time-delta bucket embedding
-> 训练时可选 whole-timestep dropout
```

其中 time bucket 表示历史事件相对当前请求的时间差：

```text
current request timestamp - historical event timestamp
```

这个时间差会被分桶，然后 embedding 到和 sequence token 一样的 `d_model` 空间。

## Dropout 设计

V9 保留结构化 dropout：

```text
user token dropout:
  训练时随机 drop 掉整个 user-side NS token

sequence token dropout:
  训练时随机 drop 掉整个 sequence timestep token

backbone dropout:
  普通 element-wise dropout，用在 embedding、block、classifier 等位置
```

默认 `run.sh` 使用：

```text
dropout_rate = 0.015
user_token_dropout_rate = 0.05
seq_token_dropout_rate = 0.05
```

这里的 sequence token dropout 不是 drop 某几个维度，而是把某个历史行为 timestep 的整个
`d_model` 向量置零。这样可以减少模型对单个历史事件的过度依赖。

## Forward 流程

高层 forward 路径如下：

```text
1. tokenize user int features
   - 普通 fid: Embedding + pooling
   - stat aligned fid: residual value-conditioned pooling
   - quantile aligned fid: ID + quantile-bin + position pooling

2. tokenize user dense features into 3 NS tokens

3. tokenize item int features and optional item dense features

4. concatenate NS tokens

5. apply training-only user token dropout

6. embed each sequence domain and add time-bucket embeddings

7. apply training-only sequence timestep dropout

8. generate query tokens for each sequence domain

9. run stacked MultiSeqHyFormer blocks

10. concatenate final query tokens and classify PCVR
```

## 文件说明

- `train.py`：构建 schema，发现 aligned fids，构建 dense groups，并创建模型。
- `model.py`：实现 aligned tokenizer、dense group projector、sequence encoder、
  HyFormer block 和 classifier。
- `dataset.py`：读取 parquet 数据，padding 特征，构建 sequence time buckets。
- `trainer.py`：AMP-aware 训练循环，BCE/focal loss，validation AUC/logloss，
  checkpoint sidecar 文件。
- `infer.py`：推理时重建 V9 alignment mapping，并加载训练好的 checkpoint。
- `V9_CHANGES.md`：从 V8 到 V9 的简短改动总结。

## 默认运行

```bash
bash run.sh
```

默认运行配置使用：

```text
BF16 AMP
RankMixer NS tokenizer
V9 dense grouping
d_model = 72
lr = 8e-5
dropout_rate = 0.015
```

这个配置相对更保守，主要是为了适配更宽的 `d_model=72` V9 模型。
