## 改动说明

### 0. `model.py` — seq embedding：hash embedding 替换 zero-skip

**文件**：`model.py`（`_make_seq_embs`、`_embed_seq_domain`、`__init__` 日志段）

**问题**：原始 baseline 对 `vocab_size > emb_skip_threshold`（默认 100 万）的特征
直接跳过，对应位置输出全零向量，信号完全丢失。受影响特征：

| 序列域 | 被跳过特征数 |
|--------|------------|
| seq_b  | 1          |
| seq_c  | 3          |

**改动**：超大 vocab 特征改用 **hash embedding**，`vocab_size` 固定为 500,000，
原始 ID 通过取模映射进桶表，保留信号同时控制显存开销。

```
旧版（zero-skip）                  新版（hash embedding）
─────────────────                  ──────────────────────
vocab > threshold                  vocab > threshold
  ↓                                  ↓
append(None)                       nn.Embedding(500_001, emb_dim, padding_idx=0)
  ↓                                  ↓ lookup 前
输出全零向量                        ids = ids % 500_000
信息全部丢失                        ids[ids == 0] = 1   # 0 专用于真实 padding
                                    输出有意义向量
```

| 对比项 | 旧版 | 新版 |
|--------|------|------|
| 超大 vocab 特征处理 | 输出全零，梯度为零 | hash 取模，参与梯度更新 |
| seq_b / seq_c 丢失特征数 | 4 个 | 0 个 |
| 新增 embedding 参数量 | 0 | 4 × 500,001 × emb_dim |
| 显存相对全量表 | 节省（但信息丢失） | 节省且保留信息 |
| `padding_idx=0` 安全性 | N/A | 取模为 0 的 ID 重映射到 1，不冲突 |
| `emb_skip_threshold` 参数 | 保留 | 保留（语义改为"切换 hash 的阈值"）|
| 外部调用接口 | — | 不变 |

**代码变更位置**：

| 位置 | 内容 |
|------|------|
| 第 11 行 | 新增常量 `HASH_VOCAB_SIZE = 500_000` |
| `_make_seq_embs` | 超大 vocab 分支建 hash embedding，新增 `is_hash` 返回值 |
| `__init__` | 新增 `self._seq_is_hash` 字典 |
| `_embed_seq_domain` | 新增 `is_hash` 参数；hash 特征 lookup 前先取模 |
| 初始化日志 | seq 域改为 "hash-embedded X/Y features"；NS 日志不变 |

---

