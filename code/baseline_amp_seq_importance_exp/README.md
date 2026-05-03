# Seq Importance Experiment — baseline_amp_seq_importance_exp

本目录基于 `baseline_train_amp`，新增了两个 CLI flag：
- `--mask_domains`：将指定 seq domain 的长度全部置 0，使其等价于全空序列
- `--eval_only`：跳过训练，加载已有 checkpoint，只跑一次 validation

用途：**单序列屏蔽消融实验**，测量每条 seq 对验证集 AUC 的贡献，从而为"逐 seq 分配不同数量 global token"的改动提供依据。

---

## 实验背景

HyFormer 论文（Section 4.2）指出：

> "enables the adaptive allocation of more global tokens to more important sequences"

但论文未给出如何判断各 seq 重要性的方法。本实验通过屏蔽单条 seq 并观察 AUC 下降幅度（ΔAUC）来量化其重要性。

数据共 4 条 seq：`domain_a`、`domain_b`、`domain_c`、`domain_d`。

---

## 前置条件

需要一个由 `baseline_train_amp` 训练好的 checkpoint（取 best checkpoint）。

```bash
CKPT_PATH=/path/to/baseline_train_amp/best_checkpoint
```

---

## 5 个 Eval Job

所有 job 均使用 `--eval_only`，只跑 validation，**不消耗训练 GPU 时间**。  
5 个 job 互相独立，可同时提交。

超参数保持与训练时一致（`--ns_tokenizer_type`、`--user_ns_tokens`、`--d_model` 等）。

```bash
# J0：baseline（无屏蔽）
python train.py \
    --eval_only \
    --ckpt_dir $CKPT_PATH \
    --ns_tokenizer_type rankmixer \
    --user_ns_tokens 5 --item_ns_tokens 2 \
    --num_queries 2 \
    --emb_skip_threshold 1000000 \
    --use_amp --amp_dtype bf16 \
    [--data_dir ...] [--schema_path ...]

# J1：屏蔽 domain_a
python train.py \
    --eval_only \
    --mask_domains domain_a \
    --ckpt_dir $CKPT_PATH \
    [同上其余超参]

# J2：屏蔽 domain_b
python train.py \
    --eval_only \
    --mask_domains domain_b \
    --ckpt_dir $CKPT_PATH \
    [同上其余超参]

# J3：屏蔽 domain_c
python train.py \
    --eval_only \
    --mask_domains domain_c \
    --ckpt_dir $CKPT_PATH \
    [同上其余超参]

# J4：屏蔽 domain_d
python train.py \
    --eval_only \
    --mask_domains domain_d \
    --ckpt_dir $CKPT_PATH \
    [同上其余超参]
```

---

## 从日志中提取结果

每个 job 结束后，日志中会有如下输出：

```
[eval_only] AUC: 0.XXXXXX | LogLoss: X.XXXXXX
```

使用以下命令从日志文件 grep：

```bash
grep "\[eval_only\] AUC" <job_log_file>
```

---

## 结果汇总表

| Job | 屏蔽 domain | AUC | ΔAUC (J0 - Jx) | 重要性排名 |
|-----|------------|-----|----------------|----------|
| J0  | 无（baseline） | | — | — |
| J1  | domain_a | | | |
| J2  | domain_b | | | |
| J3  | domain_c | | | |
| J4  | domain_d | | | |

**ΔAUC = J0_AUC − Jx_AUC，值越大说明该 seq 越重要。**

---

## 后续决策：global token 分配

根据重要性排名，在后续改动中按如下原则分配 global token（**保持总数不变**）：

| 重要性排名 | 建议分配 global token 数 |
|-----------|------------------------|
| 第 1（最重要） | 最多 |
| 第 2 | 次多 |
| 第 3 | 次少 |
| 第 4（最不重要） | 最少（≥ 1） |

具体分配方案（如 3-2-1-1 或 4-2-1-1 等）在本实验结果出来后确定，  
再提交新版本的 grid search 实验加以验证。

---

## 代码改动说明（vs baseline_train_amp）

| 文件 | 改动内容 |
|------|--------|
| `train.py` | 新增 `--mask_domains`、`--eval_only` 参数；透传给 Trainer |
| `trainer.py` | `__init__` 接收新参数；`_make_model_input` 中对被屏蔽的 domain 将 `seq_lens` 置 0；`train()` 开头加 eval_only 分支 |
| `model.py` 等其余文件 | **不改动** |

**屏蔽原理**：`seq_lens[domain]` 置 0 后，`model.py` 的 `_make_padding_mask` 会将该 domain 所有 token 标为 padding，等价于序列为空，不影响其他 domain。
