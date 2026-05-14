# Per-Seq Queries Experiment — baseline_amp_per_seq_queries_exp

本目录基于 `baseline_train_amp`，支持为不同 sequence domain 分配**不同数量的 global token（query token）**。

核心改动：新增 `--per_seq_queries` 参数，可逐 domain 指定 global token 数量，用于直接验证论文中提到的"为更重要的 seq 分配更多 global token"是否能提升 AUC。

---

## 实验动机

HyFormer 论文（Section 4.2）提到：

> "enables the adaptive allocation of more global tokens to more important sequences"

原 baseline 的 `--num_queries` 对所有 seq 使用相同数量。本实验直接训练不同分配方案的模型，比较验证集 AUC。

数据共 4 条 seq：`domain_a`、`domain_b`、`domain_c`、`domain_d`。

---

## 新增参数说明

### `--per_seq_queries`

格式：`domain_a:N1,domain_b:N2,domain_c:N3,domain_d:N4`

- 未指定的 domain 自动 fallback 到 `--num_queries` 的值
- 示例：`--per_seq_queries domain_a:3,domain_b:2,domain_c:1,domain_d:2`

### `--eval_only`

跳过训练，加载已有 checkpoint 只跑一次 validation，可用于对比不同方案训练出的模型。

---

## 实验设计

### 关键约束：整除条件

`rank_mixer_mode=full`（默认）要求 `d_model % T == 0`，其中：

```
T = sum(num_queries_list) + num_ns
```

本实验配置（`--user_ns_tokens 5 --item_ns_tokens 2`，含 user_dense token）：

```
num_ns = 5 (user_ns) + 1 (user_dense) + 2 (item_ns) = 8
```

当前 baseline：`sum = 2×4 = 8`，`T = 16`，`64 % 16 = 0` ✓

**所有实验固定 `sum(num_queries_list) = 8`（T=16 不变），只改各 seq 的分配比例**，这样：
- 整除约束自动满足，无需额外验证
- 总 token 数和计算量不变，AUC 差异纯粹来自分配策略

### 推荐实验（共 5 个）

采用「单 domain 重点倾斜」策略：轮流给每条 seq 分配 4 个 token，其余平分剩余 4 个。

| 实验 | domain_a | domain_b | domain_c | domain_d | 总 query | T | 假设 |
|------|----------|----------|----------|----------|---------|---|------|
| E0 | 2 | 2 | 2 | 2 | 8 | 16 | uniform baseline（控制组） |
| E1 | 4 | 2 | 1 | 1 | 8 | 16 | domain_a 最重要 |
| E2 | 1 | 4 | 2 | 1 | 8 | 16 | domain_b 最重要 |
| E3 | 1 | 1 | 4 | 2 | 8 | 16 | domain_c 最重要 |
| E4 | 2 | 1 | 1 | 4 | 8 | 16 | domain_d 最重要 |

E1~E4 可同时提交。若某个 E 的 AUC 显著高于 E0，则对应 domain 是重点方向，可进一步加大倾斜（如 5-1-1-1）。

---

## 提交 Shell

将以下内容保存为 5 个独立脚本，或直接在 Angel 平台上分别提交：

```bash
# ── 公共变量（根据实际路径修改）──────────────────────────
DATA_DIR=/path/to/data
SCHEMA=/path/to/schema.json
CKPT_ROOT=/path/to/ckpts
SCRIPT_DIR=$(dirname "$0")

# ── 公共超参（与 baseline_train_amp/run.sh 保持一致）──────
COMMON_ARGS="
    --ns_tokenizer_type rankmixer
    --user_ns_tokens 5
    --item_ns_tokens 2
    --emb_skip_threshold 1000000
    --batch_size 512
    --num_workers 8
    --use_amp
    --amp_dtype bf16
    --data_dir $DATA_DIR
    --schema_path $SCHEMA
"

# E0：uniform baseline（控制组）
python3 -u train.py $COMMON_ARGS \
    --num_queries 2 \
    --ckpt_dir $CKPT_ROOT/e0_uniform

# E1：domain_a 重点（4-2-1-1）
python3 -u train.py $COMMON_ARGS \
    --num_queries 2 \
    --per_seq_queries domain_a:4,domain_b:2,domain_c:1,domain_d:1 \
    --ckpt_dir $CKPT_ROOT/e1_heavy_a

# E2：domain_b 重点（1-4-2-1）
python3 -u train.py $COMMON_ARGS \
    --num_queries 2 \
    --per_seq_queries domain_a:1,domain_b:4,domain_c:2,domain_d:1 \
    --ckpt_dir $CKPT_ROOT/e2_heavy_b

# E3：domain_c 重点（1-1-4-2）
python3 -u train.py $COMMON_ARGS \
    --num_queries 2 \
    --per_seq_queries domain_a:1,domain_b:1,domain_c:4,domain_d:2 \
    --ckpt_dir $CKPT_ROOT/e3_heavy_c

# E4：domain_d 重点（2-1-1-4）
python3 -u train.py $COMMON_ARGS \
    --num_queries 2 \
    --per_seq_queries domain_a:2,domain_b:1,domain_c:1,domain_d:4 \
    --ckpt_dir $CKPT_ROOT/e4_heavy_d
```

---

## 结果记录表

| 实验 | a / b / c / d | best val AUC | ΔAUC vs E0 | 结论 |
|------|--------------|-------------|-----------|------|
| E0   | 2-2-2-2      | 0.8624656796455383| — | 控制组 |
| E1   | 5-1-1-1      | 0.8618979454040527| -0.00056773 | |
| E2   | 1-5-1-1      | 0.8621273636817932|-0.00033832  | |
| E3   | 1-1-5-1      | | | |
| E4   | 1-1-1-5      | | | |

**解读**：ΔAUC > 0 且最大的实验，对应 domain 是最值得倾斜资源的序列。若所有 E1~E4 均不优于 E0，则 uniform 分配已是最优，无需继续实验。

---

## 代码改动说明（vs baseline_train_amp）

| 文件 | 改动内容 |
|------|--------|
| `model.py` | `MultiSeqQueryGenerator`、`MultiSeqHyFormerBlock`、`PCVRHyFormer` 均改为接受 `num_queries_list: List[int]`；`PCVRHyFormer` 保留 `num_queries` 作为 uniform fallback |
| `train.py` | 新增 `--per_seq_queries`、`--eval_only`；解析后构建 `num_queries_list` 传入模型 |
| `trainer.py` | 新增 `eval_only` 逻辑（跳过训练直接跑 val） |
| 其余文件 | **不改动** |