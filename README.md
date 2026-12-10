# Tencent Uni-Rec Challenge · TAAC 2026

**Post-click conversion-rate (pCVR) prediction that unifies user behavior sequences with feature interaction**

<p>
  <img alt="Best online AUC" src="https://img.shields.io/badge/online%20AUC-0.8231-2ea44f">
  <img alt="Starting point" src="https://img.shields.io/badge/from-0.8130-lightgrey">
  <img alt="PyTorch" src="https://img.shields.io/badge/PyTorch-AMP%20%7C%20torch.compile-ee4c2c">
  <img alt="Task" src="https://img.shields.io/badge/task-pCVR%20ranking-blue">
</p>

[Results](#results) · [Model](#model) · [What worked](#what-worked) · [What did not](#what-did-not) · [Repository map](#repository-map) · [中文说明](README_zh.md)

This repository holds our experiments for the Tencent Advertising Algorithm Competition 2026, run as the KDD Cup 2026 challenge *Towards Unifying Sequence Modeling and Feature Interaction for Large-scale Recommendation*. Given anonymized user, item and context features plus four domains of user behavior sequences, the model predicts the probability that an ad impression converts.

Starting from the official HyFormer baseline, we ran about 20 single-change iterations. The online AUC rose from **0.8130** to **0.8231**, mostly from time-aware conditioning of features and behavior events.

## Results

### Cumulative experiment chain

Each row beat the row above it and became the new control. Online AUC is measured on the competition's evaluation set.

| Date | Experiment | Online AUC | Δ | Change |
| --- | --- | --- | --- | --- |
| 04-28 | [`Uni_Rec_V2`](code/Uni_Rec_V2) | 0.8130 | — | First stable baseline |
| 05-02 | [`baseline_train_amp`](code/baseline_train_amp) | 0.8137 | +0.0007 | BF16 mixed precision |
| 05-09 | [`baseline_amp_time_feature`](code/baseline_amp_time_feature) | 0.8142 | +0.0005 | Request-time features (hour, weekday) |
| 05-09 | per-channel time gate | 0.8146 | +0.0004 | Gate the time token per channel |
| 05-10 | FiLM on NS tokens | 0.8149 | +0.0003 | Time produces γ/β that modulate static features |
| 05-11 | time-decay pooling | 0.8150 | +0.0001 | Recent events weigh more when queries are built |
| 05-11 | [user staleness](code/basel_amp_FiLM_decay_pool_user_staleness) | 0.8194 | **+0.0044** | How long since the user's last activity |
| 05-12 | cosine LR + warmup | 0.8212 | +0.0018 | Training schedule |
| **05-13** | [**FiLM on sequence**](code/baseline_film_decay_staleness_cosine_film_on_seq) | **0.8231** | **+0.0019** | Time modulation broadcast to every behavior event |

The best model is [`baseline_film_decay_staleness_cosine_film_on_seq`](code/baseline_film_decay_staleness_cosine_film_on_seq) (online AUC **0.823064**, peak validation AUC 0.8657). Every later experiment copies this folder and changes one thing.

### Lessons

- **New signals beat new capacity.** The largest single gain (+0.0044) came from user staleness, a per-sample summary the model had never seen. Four HyFormer blocks instead of two scored 0.8150.
- **Once features saturate, training matters.** A cosine schedule alone added 0.0018 after feature-side changes had stalled.
- **Change one thing at a time.** An early run that combined Fourier harmonics with decay pooling lost 0.016 AUC, and the cause could not be traced.
- **The current bottleneck is feature representation**, especially how the dense statistics aligned with ID lists are used, not model size or the loss.

## Model

All variants share the PCVRHyFormer backbone below. The full tensor-level walkthrough is in [`docs/baseline_architecture.md`](docs/baseline_architecture.md).

```mermaid
flowchart LR
    subgraph Inputs
        NSF["User / item / context features<br/>(46 user int · 10 user dense · 14 item int)"]
        SEQ["4 behavior domains<br/>(45 sequence columns)"]
        TIME["Request time<br/>+ user staleness"]
    end

    NSF --> NS["NS tokens<br/>(RankMixer tokenizer)"]
    SEQ --> EV["Event embeddings<br/>+ time-bucket embeddings"]
    TIME -->|"FiLM γ, β"| NS
    TIME -->|"FiLM γ, β"| EV

    NS --> QG["Query generator<br/>(NS ⊕ decay-pooled sequence → Q tokens)"]
    EV --> QG

    subgraph HyFormer["HyFormer block × N"]
        direction TB
        SE["Per-domain sequence encoder"] --> CA["Q cross-attends to its domain"]
        CA --> RM["RankMixer over Q ⊕ NS"]
    end

    QG --> HyFormer
    EV --> HyFormer
    NS --> HyFormer
    HyFormer --> HEAD["Prediction head → logit → p(conversion)"]
```

1. **Feature encoding.** User and item features become non-sequence (NS) tokens. Each behavior domain has its own embeddings, plus an embedding of how long before the request each event happened.
2. **Query generation.** For each domain, an MLP maps the NS features and a pooled summary of that domain's events to a few query (Q) tokens.
3. **Interaction.** Each HyFormer block encodes the sequences, lets each Q token cross-attend to its domain, and mixes Q and NS tokens with RankMixer.
4. **Prediction.** The Q tokens from all domains feed a prediction head trained with BCE (weighted BCE and focal loss are available in some branches), validated by AUC and log loss.

### Time-aware conditioning (the main contribution)

```text
time_emb ──► film_proj ──► (γ, β)          # zero-initialized: step 0 equals the model without FiLM
token'   =  token · (1 + γ) + β              # applied to NS tokens, then to every event token
```

Concatenating a time token leaves the model to learn time × feature crosses through attention. FiLM writes the multiplicative cross into the architecture, so the same user profile is read differently at 2 a.m. and at 8 p.m. Zero initialization means the model can only move away from the baseline when the gradient supports it.

## What worked

| Change | Folder | Why it helps |
| --- | --- | --- |
| Mixed precision (BF16) | [`baseline_train_amp`](code/baseline_train_amp) | Lower memory, higher throughput, same network |
| Request-time features | [`baseline_amp_time_feature`](code/baseline_amp_time_feature) | Hour, weekday and hour-of-week capture activity rhythms |
| FiLM + decay pooling + staleness | [`basel_amp_FiLM_decay_pool_user_staleness`](code/basel_amp_FiLM_decay_pool_user_staleness) | Time reshapes features; recent events dominate; recency of the user is explicit |
| Cosine LR + warmup | [`baseline_amp_FiLM_decay_pool_staleness_cosine_lr22k_ema999`](code/baseline_amp_FiLM_decay_pool_staleness_cosine_lr22k_ema999) | Better optimization once features saturate |
| FiLM on sequence events | [`baseline_film_decay_staleness_cosine_film_on_seq`](code/baseline_film_decay_staleness_cosine_film_on_seq) | Each event representation also depends on when the request happens |

## What did not

| Experiment | Result | Likely reason |
| --- | --- | --- |
| K=4 Fourier time harmonics | −0.016 | Larger time-projector input, changed together with another module |
| Per-domain activity count | −0.021 | Strongly correlated with sequence length |
| Per-domain staleness | −0.010 | Splits one signal across several tables |
| Random event masking (p = 0.15) | −0.001 | Drops signal during training |
| FiLM on Q tokens too | 0.8213 | Q tokens already receive time through NS; redundant |
| Softmax pooling weighted by dense stats | 0.8218 | Monotonic weights cannot express a U-shaped effect |
| EMA (decay 0.999) | 0.8198 | Neutral to slightly negative here |
| Four HyFormer blocks | 0.8150 | More capacity does not help at this data scale |

## Repository map

Folders are experiment snapshots. They are grouped by idea, not strictly by date, and not every later version beats an earlier one. Check each folder's `run.sh` for which modules are switched on.

<details>
<summary><b>Baseline and training-side changes</b></summary>

| Folder | Change |
| --- | --- |
| [`TAAC_baseline`](code/TAAC_baseline) | Official multi-domain HyFormer / RankMixer baseline |
| [`baseline_train_amp`](code/baseline_train_amp) | BF16/FP16 mixed precision |
| [`baselin_amp_compile`](code/baselin_amp_compile) | `torch.compile` speed experiment (pass `--use_compile`) |
| [`model823_compile`](code/model823_compile) | Compiled version of the best model, TF32 and deferred loss sync |
| [`baseline_amp_bce_loss_weight`](code/baseline_amp_bce_loss_weight) | `pos_weight` for class imbalance |
| [`baseline_amp_hash_embedding`](code/baseline_amp_hash_embedding) | Hash buckets for very large ID vocabularies instead of dropping them |
| [`baseline_amp_seq_a`](code/baseline_amp_seq_a) | Compacts sparse sequences before truncation |
| [`Timestamp_Split_Baseline_AMP`](code/Timestamp_Split_Baseline_AMP) | Checks the time order of Parquet row groups for validation splits |
| [`baseline_amp_per_seq_queries_exp`](code/baseline_amp_per_seq_queries_exp) | A different number of Q tokens per domain |

</details>

<details>
<summary><b>UniRec branch: structural interaction</b></summary>

| Folder | Change |
| --- | --- |
| [`UniRec_V1`](code/UniRec_V1) | `UniRECBlock`: two-way cross-attention between NS and sequence tokens with gated residuals |
| [`Uni_Rec_V2`](code/Uni_Rec_V2) | V1 + hash embedding for large-vocabulary sequence features |
| [`UniRec_V3`](code/UniRec_V3) | Q reads both updated sequences and NS; target-item query head |
| [`UniRec_V5`](code/UniRec_V5) | Three hand-crafted statistic groups (time, sequence, target-category match) as extra NS tokens |
| [`UniRec_V6`](code/UniRec_V6) | Forked from the AMP baseline: per-position fusion of aligned ID and dense value, `id_emb + MLP(id_emb, value)` |
| [`UniREC_v9`](code/UniREC_v9) | V6 alignment + V8 token dropout ([notes](code/UniREC_v9/V8_CHANGES.md)); separate tokens for embedding, statistic and quantile features |

</details>

<details>
<summary><b>Time branch</b></summary>

| Folder | Change |
| --- | --- |
| [`baseline_amp_time_interval_feature`](code/baseline_amp_time_interval_feature) | Bucketed gaps between consecutive events |
| [`baseline_amp_time_feature`](code/baseline_amp_time_feature) | Hour / weekday / hour-of-week embeddings as one time token |
| [`baseline_time_periodic`](code/baseline_time_periodic) | Sin/cos periodic encoding with a gate |
| [`basel_amp_FiLM_decay_pool_user_staleness`](code/basel_amp_FiLM_decay_pool_user_staleness) | FiLM on NS, time-decay pooling, user staleness |
| [`baseline_amp_FiLM_decay_pool_staleness_cosine_lr22k_ema999`](code/baseline_amp_FiLM_decay_pool_staleness_cosine_lr22k_ema999) | + cosine LR and EMA; optional per-domain staleness and activity count |
| [`baseline_film_decay_staleness_cosine_film_on_seq`](code/baseline_film_decay_staleness_cosine_film_on_seq) | ★ Best model: FiLM on every event token |
| [`baseline_amp_with_sincos_time_feature`](code/baseline_amp_with_sincos_time_feature) | Ablations: FiLM on Q, cross-domain queries ([iteration notes](code/baseline_amp_with_sincos_time_feature/ITERATION_NOTES.md)) |

</details>

<details>
<summary><b>Aligned ID / dense-value branch</b></summary>

Some user features come as an ID list with an element-wise aligned list of statistics. These folders compare ways to let each value shape its ID.

| Folder | Change |
| --- | --- |
| [`baseline_amp_pair_feature_fusion`](code/baseline_amp_pair_feature_fusion) | Extra tokens with value gating and target-aware attention |
| [`baseline_v2_pairwise_FiLM`](code/baseline_v2_pairwise_FiLM) | Each dense value produces γ/β for its own ID embedding |
| [`baseline_pair_stat_weighted_pool`](code/baseline_pair_stat_weighted_pool) | Softmax pooling weights from signed-log values |
| [`baseline_pair_stat_bucket_emb`](code/baseline_pair_stat_bucket_emb) | Bucketed value embeddings added to ID embeddings, for non-monotonic effects |
| [`eda_pair_stats`](code/eda_pair_stats) | Statistics of the aligned features (analysis only) |

</details>

### Documentation

| Document | Contents |
| --- | --- |
| [`docs/Dataset_description.md`](docs/Dataset_description.md) | The 120 columns: IDs and labels, user/item features, four behavior domains |
| [`docs/baseline_architecture.md`](docs/baseline_architecture.md) | Shapes and data flow of the baseline model |
| [`docs/UniREC 框架设计文档.md`](docs/UniREC%20框架设计文档.md) | Design of the UniRec block |
| [`docs/local_code_restore_audit.md`](docs/local_code_restore_audit.md) | File-by-file record of how the snapshots were restored |
| [Experiment log (Google Sheets)](https://docs.google.com/spreadsheets/d/1b5rW61si_EmfvenNPMOT2MAxjlm35DVz5sKaIOBqSeE/edit?usp=sharing) | Every submitted run and its score |

## Running

Training and evaluation ran on the competition platform. Each folder is self-contained:

```bash
cd code/baseline_film_decay_staleness_cosine_film_on_seq
./run.sh
```

To try a new idea, copy the current best folder, change one thing and compare against it:

```bash
cp -r code/baseline_film_decay_staleness_cosine_film_on_seq code/baseline_<your_change>
```

The competition data is not included in this repository.

## References

- E. Perez et al. *FiLM: Visual Reasoning with a General Conditioning Layer.* AAAI 2018 ([arXiv:1709.07871](https://arxiv.org/abs/1709.07871))
- T.-Y. Lin et al. *Focal Loss for Dense Object Detection.* ICCV 2017 ([arXiv:1708.02002](https://arxiv.org/abs/1708.02002))
- A. Vaswani et al. *Attention Is All You Need.* NeurIPS 2017 ([arXiv:1706.03762](https://arxiv.org/abs/1706.03762))

Further papers we read are in [`resources/`](resources).
