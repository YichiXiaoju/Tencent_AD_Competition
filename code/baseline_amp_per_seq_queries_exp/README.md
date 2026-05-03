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

### 关键约束

`rank_mixer_mode=full` 时要求 `d_model % T == 0`，其中：

```
T = sum(num_queries_list) + num_ns
```

`num_ns` 由 NS tokenizer 配置决定（例如 `--user_ns_tokens 5 --item_ns_tokens 2` 加 dense token）。  
**提交实验前务必用 `python -c "print(d_model % T)"` 验证整除性**，否则模型初始化报错。

### 推荐实验组

以 `d_model=64`、`num_ns=7` 为例（需根据实际 num_ns 调整）：

| 实验 | domain_a | domain_b | domain_c | domain_d | 总 query | T | 描述 |
|------|----------|----------|----------|----------|---------|---|------|
| E0（baseline） | 2 | 2 | 2 | 2 | 8 | 15 | uniform |
| E1 | 3 | 3 | 1 | 1 | 8 | 15 | 偏向 a/b |
| E2 | 4 | 2 | 1 | 1 | 8 | 15 | 重点偏 a |
| E3 | 1 | 1 | 3 | 3 | 8 | 15 | 偏向 c/d |

各实验独立完整训练，比较最终 best val AUC。

### 提交命令示例

```bash
# E0：uniform baseline
python train.py \
    --num_queries 2 \
    --ns_tokenizer_type rankmixer \
    --user_ns_tokens 5 --item_ns_tokens 2 \
    --use_amp --amp_dtype bf16 \
    --data_dir $DATA_DIR --schema_path $SCHEMA --ckpt_dir $CKPT/e0

# E1：偏向 domain_a / domain_b
python train.py \
    --num_queries 2 \
    --per_seq_queries domain_a:3,domain_b:3,domain_c:1,domain_d:1 \
    --ns_tokenizer_type rankmixer \
    --user_ns_tokens 5 --item_ns_tokens 2 \
    --use_amp --amp_dtype bf16 \
    --data_dir $DATA_DIR --schema_path $SCHEMA --ckpt_dir $CKPT/e1

# E2：重点偏 domain_a
python train.py \
    --num_queries 2 \
    --per_seq_queries domain_a:4,domain_b:2,domain_c:1,domain_d:1 \
    --ns_tokenizer_type rankmixer \
    --user_ns_tokens 5 --item_ns_tokens 2 \
    --use_amp --amp_dtype bf16 \
    --data_dir $DATA_DIR --schema_path $SCHEMA --ckpt_dir $CKPT/e2

# E3：偏向 domain_c / domain_d
python train.py \
    --num_queries 2 \
    --per_seq_queries domain_a:1,domain_b:1,domain_c:3,domain_d:3 \
    --ns_tokenizer_type rankmixer \
    --user_ns_tokens 5 --item_ns_tokens 2 \
    --use_amp --amp_dtype bf16 \
    --data_dir $DATA_DIR --schema_path $SCHEMA --ckpt_dir $CKPT/e3
```

---

## 结果记录表

| 实验 | per_seq_queries (a/b/c/d) | best val AUC | ΔAUC vs E0 |
|------|--------------------------|-------------|-----------|
| E0   | 2-2-2-2（uniform）       | | — |
| E1   | 3-3-1-1                  | | |
| E2   | 4-2-1-1                  | | |
| E3   | 1-1-3-3                  | | |

---

## 代码改动说明（vs baseline_train_amp）

| 文件 | 改动内容 |
|------|--------|
| `model.py` | `MultiSeqQueryGenerator`、`MultiSeqHyFormerBlock`、`PCVRHyFormer` 均改为接受 `num_queries_list: List[int]`；`PCVRHyFormer` 保留 `num_queries` 作为 uniform fallback |
| `train.py` | 新增 `--per_seq_queries`、`--eval_only`；解析后构建 `num_queries_list` 传入模型 |
| `trainer.py` | 新增 `eval_only` 逻辑（跳过训练直接跑 val） |
| 其余文件 | **不改动** |