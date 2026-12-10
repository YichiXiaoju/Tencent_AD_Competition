# Tencent AD Competition（中文说明）

[English README](README.md)

广告转化率预估（PCVR）实验仓库。输入用户/广告静态特征与多域行为序列，输出转化概率。

[实验记录表](https://docs.google.com/spreadsheets/d/1b5rW61si_EmfvenNPMOT2MAxjlm35DVz5sKaIOBqSeE/edit?usp=sharing) · [数据说明](docs/Dataset_description.md) · [Baseline 架构详解](docs/baseline_architecture.md)

## 1. 共同的模型逻辑

1. **特征编码**：用户、广告的离散/稠密特征形成 NS（Non-Sequence）tokens；各行为域独立 embedding，并加入行为距请求时刻的时间桶 embedding。
2. **生成查询**：每个域将 NS 特征与该域行为的池化表示拼接，通过 MLP 生成少量 Q（Query）tokens，用于提取行为信息。
3. **交互与压缩**：Baseline 的 HyFormer block 先编码各域序列，再让 Q cross-attend 对应序列，最后用 RankMixer 混合 Q 与 NS；堆叠多层。
4. **预测与训练**：汇总各域 Q，经预测头输出 logit；sigmoid 得到概率。用 BCE（部分分支支持加权 BCE/Focal）训练，以 AUC、logloss 验证。

下面按**改动逻辑**组织，不代表严格的提交时间顺序，也不代表每一版都优于上一版。各目录是实验快照，是否启用模块以对应代码与启动配置为准。

## 2. 基础改动：先保留信号，再改善训练

这些是从 Baseline 出发的独立实验，不必按表格顺序累计。

| 版本 / 目录 | 相对基础模型做了什么 | 想解决的问题 |
| --- | --- | --- |
| [TAAC baseline](code/TAAC_baseline) | 多域序列 + Q/NS + HyFormer/RankMixer | 建立起点 |
| [AMP baseline](code/baseline_train_amp) | 引入 BF16/FP16 混合精度；保持网络结构 | 降低训练显存、提高吞吐 |
| [BCE loss weight](code/baseline_amp_bce_loss_weight) | 为正例加入 `pos_weight`（默认 1，需另设才产生加权） | 应对正负样本不平衡 |
| [Hash embedding](code/baseline_amp_hash_embedding) | 超大词表的序列特征使用固定 hash 桶，替代直接置零跳过 | 在有限显存下保留高基数 ID 信号；代价是碰撞 |
| [seq_a 压缩](code/baseline_amp_seq_a) | 抽取稀疏序列中的有效事件，再截断/补齐 | 避免有限长度被空位置占用 |
| [Timestamp 检查](code/Timestamp_Split_Baseline_AMP) | 记录 Parquet row-group 的 `label_time` 范围并检查顺序 | 检查验证划分的时间基础；**未实现新的按时间切分算法** |

## 3. UniRec 分支：结构交互与特征表达

**V1 → V2 → V3 是结构探索；V5 加手工统计特征。V6 则重新从 AMP baseline 出发做对齐特征，并不是 V5 的连续升级。**

| 版本 / 目录 | 主要变化 | 作用 |
| --- | --- | --- |
| [V1](code/UniRec_V1) | seq_a 压缩、加权损失，并实现 `UniRECBlock`：NS 与序列双向 cross-attention，门控残差融合 | 让静态画像与行为相互更新，而非仅通过 RankMixer 混合 |
| [V2](code/Uni_Rec_V2) | 在 V1 上给超大词表序列特征加入 hash embedding | 保留原先被跳过的特征 |
| [V3](code/UniRec_V3) | Q 可同时读取更新后的序列与 NS；新增以 item NS 为 query、读取各域 Q 的预测头 | 提供更直接的目标广告条件化读出 |
| [V5](code/UniRec_V5) | 将时间统计、序列统计、目标品类匹配等三组手工特征各投影成一个额外 NS token；launcher 使用 3 层 UniRECBlock | 显式提供活跃度、新近性与目标匹配信号 |
| [V6](code/UniRec_V6) | 从 AMP baseline 分叉，自动发现同 fid、同长度的 int/dense 对齐；逐位置做 `id_emb + MLP(id_emb, value)` 后池化，保留原全局 dense token | 避免 ID 与对应数值分开汇总后丢失配对关系 |
| [V9](code/UniREC_v9) | 延续 V6 对齐与 V8 token dropout；统计值保留残差 MLP，89–91 类分位信号改用值分桶 embedding + 位置 embedding；全局 dense 拆为 embedding/stat/quantile 三个 token | 按数值类型分别建模；默认 `d_model=72` 适配新增 token 数 |

V8 的 user/sequence 整 token dropout 说明保留在 [V8_CHANGES](code/UniREC_v9/V8_CHANGES.md)，当前没有独立 V8 目录；V4/V7 也没有独立快照。

**配置细节**：V1 的 `run.sh` 未传 `--block_type unirec`，默认仍走 HyFormer；V5 launcher 才明确启用 UniRECBlock。V3 的 `train.py` 虽解析 `interaction_mode` / `use_target_query_head`，当前未把二者传入模型，实际使用模型构造器默认值（parallel / True），不能据 CLI 参数推断消融已生效。

## 4. 时间分支：从“几点钟”到“行为多久以前发生”

逻辑上依次探索：离散时间 → 周期时间 → 时间调制与新近性 → 调制更深的表示。

| 版本 / 目录 | 主要变化与目的 |
| --- | --- |
| [Time interval](code/baseline_amp_time_interval_feature) | 在原有距请求时刻的时间桶外，增加相邻行为时间间隔桶 embedding，区分密集与稀疏的行为节奏；这是独立时间实验 |
| [Time feature](code/baseline_amp_time_feature) | 小时、星期、周内小时分别查 embedding，合成一个时间 NS token，表示请求时刻的活跃规律 |
| [Time periodic](code/baseline_time_periodic) | 改为 sin/cos 周期编码 + 门控，表达午夜、周末等周期边界的连续性 |
| [FiLM + decay + staleness](code/basel_amp_FiLM_decay_pool_user_staleness) | 时间产生缩放/偏移来调制 NS（FiLM）；生成 Q 前用时间衰减池化强调近期事件；加入用户最近活动的 staleness embedding |
| [Cosine LR + EMA](code/baseline_amp_FiLM_decay_pool_staleness_cosine_lr22k_ema999) | 在上述组合上加入 warmup/cosine 学习率与 EMA；同时提供分域 staleness、activity count 等可选实验 |
| [FiLM on sequence](code/baseline_film_decay_staleness_cosine_film_on_seq) | 将时间 FiLM 从 NS 扩展到每个行为 token；launcher 使用 30k cosine、关闭 EMA，让事件表示也随请求时间调整 |
| [Sin/cos 综合实验](code/baseline_amp_with_sincos_time_feature) | 保留 seq FiLM，并提供 `run_film_on_q.sh`（调制生成的 Q）、`run_cross_domain.sh`（Q 读取所有域序列）等消融；默认 `run.sh` 不启用这两个额外模块 |

## 5. Int/dense 配对分支：数值怎样影响对应的 ID？

这是几种可比较的设计，并非全部叠加到同一个模型。V6/V9 的对齐机制见上表。

| 版本 / 目录 | 融合方式与目的 |
| --- | --- |
| [Pair feature fusion](code/baseline_amp_pair_feature_fusion) | 为对齐字段构造额外 token：统计字段做 value gate + target-aware attention，分位字段融合 ID/值桶/位置；显式表达实体与数值关系 |
| [Pairwise FiLM](code/baseline_v2_pairwise_FiLM) | 在时间 FiLM/decay/staleness 分支上，用每个 dense value 产生 γ/β，调制对应 ID embedding 后池化；保持 token 数不变 |
| [Stat weighted pool](code/baseline_pair_stat_weighted_pool) | 在 seq-FiLM 分支上，用 signed-log 数值与可学习温度产生 softmax 池化权重；改变各 ID 对汇总表示的贡献 |
| [Stat bucket embedding](code/baseline_pair_stat_bucket_emb) | 在 seq-FiLM 分支上，将 62–66 的统计值分桶，桶 embedding 加到 ID embedding 后池化；表达非单调数值效应，并支持从训练数据刷新桶边界 |

## 6. 其他实验与阅读入口

| 目录 | 用途 |
| --- | --- |
| [Per-sequence queries](code/baseline_amp_per_seq_queries_exp) | 允许各行为域使用不同 Q 数量，把容量分配给不同域；默认 launcher 仍使用统一数量 |
| [AMP compile](code/baselin_amp_compile) | AMP baseline 的编译加速实验，网络结构相同；需传 `--use_compile`，当前 `run.sh` 未默认开启 |
| [model823 compile](code/model823_compile) | seq-FiLM 时间分支的编译版本，launcher 明确开启 `torch.compile` |
| [Pair EDA](code/eda_pair_stats) | 分析 int/dense 配对统计，辅助选择池化与分桶方案；不是预测模型 |

这些改动的“目的”不等于已验证的分数提升；效果请结合实验记录表、训练配置与 checkpoint 判断。目录中的历史说明可能对应旧快照，本页以当前实现和 launcher 为准。代码补齐与去重的逐文件记录见 [恢复清单](docs/local_code_restore_audit.md)。
