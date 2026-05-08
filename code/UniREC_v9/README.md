# UniREC_v9

`UniREC_v9` is a PCVRHyFormer variant built around user-side
int/dense alignment. It keeps the multi-sequence HyFormer backbone, AMP
training loop, time-bucket sequence embeddings, and structured token dropout,
then changes how aligned user dense features are represented before they enter
the NS-token path.

## Main Structure

The model input is split into these token families:

```text
user int NS tokens
user dense NS tokens
item int NS tokens
optional item dense NS token
sequence timestep tokens for seq_a / seq_b / seq_c / seq_d
```

For the active RankMixer setup, `run.sh` uses:

```text
d_model = 72
num_queries = 2
user_ns_tokens = 5
item_ns_tokens = 2
user dense tokens = 3
sequence domains = 4
```

So the RankMixer token-mixing count is:

```text
T = num_queries * num_sequences + num_ns
  = 2 * 4 + (5 + 3 + 2)
  = 18
```

`d_model=72` is chosen because `72 % 18 == 0`, which is required by
`rank_mixer_mode=full`.

## Alignment Discovery

`train.py` discovers aligned user features from `schema.json`.

A user feature is aligned when:

```text
same fid appears in user_int and user_dense
and user_int length == user_dense length
```

The discovered mapping is passed into the model as:

```python
{
    user_int_feature_index: (dense_offset, dense_length)
}
```

This means the model can treat each position as a pair:

```text
user_int_feats_<fid>[j] <-> user_dense_feats_<fid>[j]
```

## Two Alignment Types

V9 does not treat all aligned dense features the same way.

### Stat Alignment: Fids 62-66

Fids `62, 63, 64, 65, 66` use residual value-conditioned alignment:

```text
id_emb = Embedding(id)
value_norm = sign(value) * log1p(abs(value))
value_norm = clamp(value_norm, -20, 20)
pair_delta = MLP([id_emb, value_norm])
pair_emb = id_emb + pair_delta
```

Then valid positions are masked-mean-pooled into one fid embedding.

This is useful for numeric/statistical dense values where magnitude matters.
The same ID can receive a slightly different representation depending on its
paired dense value.

### Quantile Alignment: Fids 89-91

Fids `89, 90, 91` use quantile-bin plus rank-position alignment:

```text
id_emb = Embedding(id)
value = clamp(value, -1, 1)
q_bin = round((value + 1) / 2 * 31)
q_emb = QuantileEmbedding(q_bin)
pos_emb = PositionEmbedding(position)
pair_emb = id_emb + q_emb + pos_emb
```

Then valid positions are masked-mean-pooled.

This is intended for ordered quantile-like vectors. It preserves three pieces
of information:

```text
which ID appears
which quantile bucket the paired value belongs to
where the pair appears in the aligned vector
```

Fids `61` and `87` are not aligned through the int tokenizer.

## User Dense Token Split

Baseline-style models usually project all user dense values into one dense NS
token. V9 splits user dense features into three semantic tokens:

```text
token 1: fids 61, 87
token 2: fids 62-66
token 3: fids 89-91
```

The three paths are:

```text
61/87:
  L2 normalize -> Linear -> LayerNorm -> SiLU -> one NS token

62-66:
  clamp >= 0 -> log1p -> clamp [0, 20] -> Linear -> LayerNorm -> SiLU
  -> one NS token

89-91:
  clamp [-1, 1] -> reshape 3 x 10 when available -> small Conv1d encoder
  -> LayerNorm -> SiLU -> one NS token
```

So aligned dense values are used in two places:

```text
inside user int aligned pair tokenization
as separate grouped dense NS tokens
```

## Sequence Side

Sequence domains are embedded independently. For each sequence timestep:

```text
side-info IDs -> per-feature embeddings -> concatenate -> Linear/LayerNorm
time-delta bucket embedding is added
optional whole-timestep dropout is applied during training
```

The time bucket is relative recency:

```text
current request timestamp - historical event timestamp
```

It is bucketed and embedded into the same `d_model` space as the sequence
timestep token.

## Dropout Design

V9 keeps the structured dropout style:

```text
user token dropout:
  drops whole user-side NS tokens during training

sequence token dropout:
  drops whole sequence timestep vectors during training

backbone dropout:
  normal element-wise dropout inside embeddings, blocks, and classifier
```

The active launcher uses:

```text
dropout_rate = 0.015
user_token_dropout_rate = 0.05
seq_token_dropout_rate = 0.05
```

## Forward Flow

The high-level forward path is:

```text
1. tokenize user int features
   - ordinary fids use embedding + pooling
   - aligned stat fids use residual value-conditioned pooling
   - aligned quantile fids use ID + quantile-bin + position pooling

2. tokenize user dense features into three NS tokens

3. tokenize item int and optional item dense features

4. concatenate NS tokens

5. apply training-only user token dropout

6. embed each sequence domain and add time-bucket embeddings

7. apply training-only sequence timestep dropout

8. generate query tokens per sequence domain

9. run stacked MultiSeqHyFormer blocks

10. concatenate final query tokens and classify PCVR
```

## Files

- `train.py`: builds schemas, discovers aligned fids, builds dense groups, and
  constructs the model.
- `model.py`: implements aligned tokenizers, dense group projector, sequence
  encoders, HyFormer blocks, and classifier.
- `dataset.py`: reads parquet data, pads features, builds sequence time buckets.
- `trainer.py`: AMP-aware training loop, BCE/focal loss, validation AUC/logloss,
  checkpoint sidecars.
- `infer.py`: reconstructs V9 alignment mappings and loads trained checkpoints
  for inference.
- `V9_CHANGES.md`: compact change summary from V8 to V9.

## Default Run

```bash
bash run.sh
```

The active run profile uses BF16 AMP, RankMixer NS tokenization, V9 dense
grouping, and a slightly safer learning rate/dropout profile for the wider
`d_model=72` model.
