# KDD Cup 2026 TAAC — PCVRHyFormer Baseline + BF16 AMP

本目录基于官方 Baseline（`code/TAAC_baseline`）做了**单一维度的工程优化**：在不改动模型结构、损失函数、数据处理的前提下，将训练循环切换到 **BF16 自动混合精度（AMP）**，目标是吞吐 +50~100%、显存峰值 −25~35%。

> 与 `UniRec_V1 / V2 / V3` 不同，本目录**不牵涉model改动**；后续直接把 V1/V2/V3 的 `model.py` patch 套上来就行了，AMP 与算法改动解耦

---

## 目录

- [KDD Cup 2026 TAAC — PCVRHyFormer Baseline + BF16 AMP](#kdd-cup-2026-taac--pcvrhyformer-baseline--bf16-amp)
  - [目录](#目录)
  - [改动说明](#改动说明)
    - [1. `trainer.py` — 双优化器友好的 AMP 训练循环](#1-trainerpy--双优化器友好的-amp-训练循环)
    - [2. `train.py` — 三个新 CLI 开关](#2-trainpy--三个新-cli-开关)
    - [3. `run.sh` — 显式启用 BF16 + 注释](#3-runsh--显式启用-bf16--注释)
    - [4. 不动的部分](#4-不动的部分)
  - [背景：为什么是 BF16 而非 FP16](#背景为什么是-bf16-而非-fp16)
  - [训练启动命令示例](#训练启动命令示例)
  - [关键超参数速查](#关键超参数速查)
  - [验证与上手步骤](#验证与上手步骤)
  - [已知风险与对策](#已知风险与对策)
  - [“混合精度”](#混合精度)

---

## 改动说明

### 1. `trainer.py` — 双优化器友好的 AMP 训练循环

**文件**：`trainer.py`（`__init__`、`_train_step`、`_evaluate_step`）

**问题**：基线训练循环全程 FP32，未利用 Ampere+ GPU 的 Tensor Core 加速；同时该项目使用**双优化器架构**（Adagrad over Embeddings + AdamW over dense），直接套官方 AMP 教程的 `GradScaler` 用法不够安全（稀疏梯度 + 多 optimizer 容易踩坑）。

**改动**：

| 项目 | Baseline | AMP 版本 |
|------|----------|----------|
| 前向 + 损失计算 | FP32 | `torch.amp.autocast('cuda', dtype=...)` 包住 |
| 反向（BF16 路径） | — | 原样 `loss.backward()`，**不引入 GradScaler** |
| 反向（FP16 路径） | — | `scaler.scale(loss).backward()` → `unscale_` 双 optimizer → clip → `scaler.step` 双 optimizer → `scaler.update` |
| 梯度裁剪 | `clip_grad_norm_(max_norm=1.0, foreach=False)` | 保留，位置随路径调整 |
| 评估 forward | FP32 | autocast 包住，logits 出来立刻 `.float()` 转回 FP32 再算 AUC / logloss |
| 硬件兼容性 | — | BF16 不支持时自动降级到 FP32 + warning，不会静默错跑 |
| 稀疏 reinit 路径 | 已有 | **完全不动**（只动 optimizer state，不依赖梯度精度） |

构造函数签名新增两个参数：

```python
def __init__(
    self, ...,
    use_amp: bool = True,
    amp_dtype: str = 'bf16',   # 'bf16' | 'fp16'
):
```

`_train_step` 关键骨架：

```python
with torch.amp.autocast('cuda', enabled=self.use_amp, dtype=self.amp_dtype):
    logits = self.model(model_input).squeeze(-1)
    loss = ...   # bce 或 focal

if self.scaler is not None:           # FP16 path
    self.scaler.scale(loss).backward()
    self.scaler.unscale_(self.dense_optimizer)
    if self.sparse_optimizer is not None:
        self.scaler.unscale_(self.sparse_optimizer)
    clip_grad_norm_(...)
    self.scaler.step(self.dense_optimizer)
    if self.sparse_optimizer is not None:
        self.scaler.step(self.sparse_optimizer)
    self.scaler.update()
else:                                  # BF16 / FP32 path
    loss.backward()
    clip_grad_norm_(...)
    self.dense_optimizer.step()
    if self.sparse_optimizer is not None:
        self.sparse_optimizer.step()
```

**向后兼容**：

- `--no_amp` 一键退回 FP32，行为与 baseline 完全一致。
- checkpoint 文件格式与 sidecar 文件（`schema.json` / `ns_groups.json` / `train_config.json`）**完全不变**，可与 baseline 训出的 ckpt 互换加载。
- `train_config.json` 会自动序列化新增的 `use_amp` / `amp_dtype` 字段，方便 infer 端复用。

---

### 2. `train.py` — 三个新 CLI 开关

**文件**：`train.py`（`parse_args` 与 trainer 构造调用处）

新增：

```bash
--use_amp                # 默认 True，启用 AMP
--no_amp                 # 一键关闭 AMP，回退到 FP32
--amp_dtype {bf16,fp16}  # 默认 bf16；老 GPU 可切 fp16（自动启用 GradScaler）
```

并在构造 `PCVRHyFormerRankingTrainer` 时透传 `use_amp=args.use_amp, amp_dtype=args.amp_dtype`。

**其他 CLI 参数与默认值与 baseline 完全一致**——不要把 baseline 的命令行换到这里要重学一遍。

---

### 3. `run.sh` — 显式启用 BF16 + 注释

**文件**：`run.sh`

启动命令显式加上 `--use_amp --amp_dtype bf16`，让脚本自文档化；顶部加 3 行注释，说明：

- 如何切到 FP32 / FP16；
- 首跑 OOM 时的应对（基线 FP32 已经吃 >90% 显存，BF16 cast 缓冲在启动瞬间可能短暂顶到 OOM——临时把 `--batch_size 256` 调到 `192`，稳定后再加回来）。

---

### 4. 不动的部分

以下文件与 `code/TAAC_baseline` **逐字节相同**：

- `model.py`：网络结构、`PCVRHyFormer` / `MultiSeqHyFormerBlock` / `RankMixerBlock` 等。
- `dataset.py`：Parquet 流式读取、`_convert_batch`、时间桶逻辑。
- `utils.py`：`set_seed` / `EarlyStopping` / `create_logger` / `sigmoid_focal_loss`。
- `ns_groups.json`：NS 分组配置（rankmixer 模式不读它）。

→ 这意味着：**任何后续算法实验**（更换 block_type、加 pos_weight、改 seq_a 压缩等）都可以直接把 V1/V2/V3 的对应 patch 套上去，与 AMP 改动正交。

---

## 背景：为什么是 BF16 而非 FP16

| 维度 | FP16 | BF16（推荐） |
|---|---|---|
| 动态范围 | 窄（≈6e-5 ~ 65504） | 与 FP32 对齐 |
| 是否需要 GradScaler | 必须 | 不需要 |
| 数值稳定性 | 一般，梯度易下溢 | 好 |
| 与稀疏 Embedding + 双优化器交互 | `unscale_` 需要 per-optimizer，复杂 | 透明 |
| 硬件要求 | Volta 及以后 | **Ampere 及以后**（A100 / A10 / RTX 30/40）|

本项目的关键约束：

1. 训练日志中**已观察过梯度爆炸**（`evaluate()` 专门过滤 NaN logits）。FP16 窄范围会放大这个风险，BF16 不会。
2. 双优化器（Adagrad sparse + AdamW dense）+ `GradScaler` 组合容易踩坑，BF16 完全跳过这一层。
3. 显存峰值 >90%。BF16 让激活值减半，预期回降 25~35%。
4. GPU 利用率已 100%、CPU 仅 13%——纯算力瓶颈，BF16 矩阵乘加速会**完整兑现**，不会被 IO 拉低。

→ 因此默认走 BF16；FP16 路径仅作为老 GPU 兼容性兜底。

---

## 训练启动命令示例

```bash
# 推荐：BF16 默认开启
bash run.sh

# 等价于（显式版）
python train.py \
    --data_dir /path/to/data \
    --ckpt_dir /path/to/ckpt \
    --log_dir  /path/to/log \
    --use_amp --amp_dtype bf16

# 老 GPU（无 BF16 硬件支持）— 切 FP16 + GradScaler
python train.py ... --use_amp --amp_dtype fp16

# 完全回退到 FP32（与 baseline 行为一致，用于对照实验）
python train.py ... --no_amp

# 显存有富余时，吃掉 AMP 省下的空间增大 batch
python train.py ... --batch_size 384   # 学习率可考虑按 √(384/256) ≈ 1.22 微调
```

---

## 关键超参数速查

只列**本目录新增**的；其余参数与 baseline 一致，参考 `code/TAAC_baseline/README.md`。

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `--use_amp` / `--no_amp` | `True` | 是否启用 AMP；关掉即纯 FP32 |
| `--amp_dtype` | `bf16` | `bf16`（推荐，无 GradScaler）/ `fp16`（老 GPU，启用 GradScaler）|

---

## 验证与上手步骤

参考 [`docs/mingjie/training_refactor.md`](../../docs/mingjie/training_refactor.md) 的 §4 验证计划，简化版：

1. **正确性对照**（小数据，1~2 小时）
   - `--train_ratio 0.05 --no_amp` 跑 1 epoch，记录 train loss 曲线和 val AUC（FP32 baseline）。
   - 同配置加 `--use_amp --amp_dtype bf16` 再跑 1 epoch。
   - 通过标准：train loss 相对偏差 < 2%、val AUC 偏差 < 0.001、NaN logits 计数无明显增加。

2. **性能验证**（全量 1 epoch）
   - 看 `tqdm` 的 `it/s`：预期 +50~100%。
   - 看 `nvidia-smi` 显存峰值：预期 −25~35%。

3. **加载兼容性**
   - 用本目录训出来的 `model.pt` + `train_config.json` 给 `infer.py` 加载，输出形状/数值正常即通过。

---

## 已知风险与对策

| 风险 | 概率 | 应对 |
|---|---|---|
| 启动瞬间 BF16 cast 缓冲触发 OOM（基线显存已 >90%） | 中 | 首跑临时调小 `--batch_size` 25%（256 → 192），稳定后再加回 |
| BF16 下 attention softmax 数值不稳，AUC 退化 | 低 | autocast 默认会把 softmax / layernorm 留在 FP32；若仍异常，可在敏感算子外手动 `with autocast(enabled=False):` |
| 稀疏 Adagrad 与 AMP 交互 | 低 | BF16 路径完全不碰 scaler，稀疏路径与原代码一致；只在 FP16 路径需要警惕 |
| `model.predict()` 第二个返回值（中间表征）被 BF16 污染 | 低 | 训练评估只用 logits 且已 `.float()`；如 infer 端使用第二个返回值，需在 infer 端同样 `.float()` |
| GPU 不支持 BF16 但用户没切 FP16 | 低 | trainer `__init__` 自动检测 `torch.cuda.is_bf16_supported()`，失败即降级到 FP32 + warning，不会静默错跑 |

## “混合精度”

“混合精度训练”指在训练过程中**同时使用两种数值精度**（如 FP32 + BF16 或 FP32 + FP16），以在保证模型性能的前提下提升训练效率。

pytorch 框架提前预制了 哪些函数/算子 使用何种精度（如矩阵乘法优先 BF16/FP16，softmax 优先 FP32），并提供了 `torch.amp.autocast` 上下文管理器来自动处理这些细节。用户只需在前向计算时包裹 `with autocast(...):`，框架会根据硬件能力和指定的 `dtype` 自动选择合适的精度执行每个算子。 


