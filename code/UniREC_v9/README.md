# UniREC_v9

V9 keeps the V6/V8 alignment backbone but splits dense feature semantics:

- `62-66`: V6 residual stat alignment.
- `89-91`: quantile-bin + rank-position alignment.
- `61/87`, `62-66`, and `89-91`: three separate user-dense NS tokens.

See `V9_CHANGES.md` for the implementation summary.

# UniRec_V6 Reference

V6 基于 `baseline_train_amp`。它保留 AMP 训练主干，只新增一个建模改动：
**user 侧 int/dense 对齐特征的 value-conditioned tokenization**。

## 动机

部分 user 特征同时存在 integer 形式和 dense 形式，并且拥有相同的 fid：

```text
user_int_feats_<fid>
user_dense_feats_<fid>
```

如果二者长度一致，我们认为它们是按位置对齐的：

```text
user_int_feats_<fid>[j] <-> user_dense_feats_<fid>[j]
```

baseline 当前会把 integer IDs 单独 embedding 后 mean pooling，同时把 dense values
整体作为一个 dense token 投影。这样做可能会弱化甚至丢失每个 ID 和它对应 dense
value 之间的位置关系。

V6 的目标是在进入 backbone 之前，把这种 position-wise 关系显式保留下来。

## 对齐关系如何发现

`train.py` 会从真实训练数据使用的 `schema.json` 中动态构建对齐关系，而不是依赖
`sample_dataset.csv`。

只有满足以下条件的 fid 才会被认为是 aligned fid：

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

如果没有发现 aligned fid，V6 会自动退化为 baseline 的行为。

## Residual Value-Conditioned Pooling

对于 aligned feature：

```text
ids    = user_int_feats_fid
values = user_dense_feats_fid
```

V6 把每一个位置看成一个 `(id, value)` pair。

对于每一个有效位置：

```text
id_emb = Embedding(id)
value_norm = sign(value) * log1p(abs(value))
value_norm = clamp(value_norm, -20, 20)
pair_delta = MLP([id_emb, value_norm])
pair_emb = id_emb + pair_delta
```

然后对该 fid 下所有有效位置的 `pair_emb` 做 masked mean pooling。

对于没有对齐 dense feature 的普通 int feature，V6 仍然保持 baseline 的 mean pooling：

```text
fid_emb = mean(Embedding(id_i))
```

## Dense Token 是否保留

原来的 dense token 保持不变：

```text
user_dense_feats -> user_dense_proj -> user_dense token
```

因此 V6 中 dense values 会以两种方式被使用：

1. 作为每个 aligned ID 对应的 numeric attribute，进入 user int tokenizer；
2. 作为 baseline 原本的 dense NS token，继续参与模型。

这是第一版 ablation 中有意保留的设计，因为它不会删除 baseline 已经使用的 dense
信号，只是在 int tokenizer 中新增显式对齐信息。

## 修改文件

- `train.py`：从 schema 中发现 aligned user int/dense fids，并把 mapping 传给模型。
- `model.py`：在 `GroupNSTokenizer` 和 `RankMixerNSTokenizer` 中加入 residual
  value-conditioned pooling。
- `V6_CHANGES.md`：简短记录 V6 的实现变化。

其他文件均从 `baseline_train_amp` 复制而来。

## 建议对比实验

建议对比：

```text
baseline_train_amp
UniRec_V6
```

尽量保持训练命令和超参数一致。理论上，二者的主要差异应该只有：

```text
user int/dense aligned tokenization
```
