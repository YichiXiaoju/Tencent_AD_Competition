#!/bin/bash
# Experiment: pairwise int-dense score bucket embedding.
# On top of the validated baseline (FiLM-on-NS + decay_pool + global staleness
# + cosine LR + time_film_on_seq, test AUC 0.8212), adds score-bucket
# embeddings for the 8 pairwise user features (fids 62-66, 89-91).
#
# For each pairwise fid, dense scores are mapped to log1p → 10-bucket ids.
# A shared score_bucket_emb table (emb_dim, zero-initialized, padding_idx=0)
# produces a D-dim offset that is ADDED to the entity embedding BEFORE the
# mean pool inside RankMixerNSTokenizer. This lets the model learn "entity A
# with high-score interaction" ≠ "entity A with low-score interaction", while
# non-pairwise fids are unaffected (bucket id = 0 → zero contribution).
#
# Zero-init guarantees training-start identity: the model starts exactly
# equivalent to no score buckets and can only grow the pairwise signal.
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
export PYTHONPATH="${SCRIPT_DIR}:${PYTHONPATH}"

python3 -u "${SCRIPT_DIR}/train.py" \
    --ns_tokenizer_type rankmixer \
    --user_ns_tokens 4 \
    --item_ns_tokens 2 \
    --num_queries 2 \
    --ns_groups_json "" \
    --emb_skip_threshold 1000000 \
    --num_workers 8 \
    --use_amp \
    --amp_dtype bf16 \
    --use_time_features \
    --time_use_film \
    --time_num_harmonics 1 \
    --use_user_staleness \
    --time_decay_pool \
    --seq_event_mask_prob 0 \
    --time_film_on_seq \
    --lr_warmup_steps 500 \
    --lr_decay_total_steps 30000 \
    --lr_min_ratio 0.1 \
    --ema_decay 0 \
    --num_score_buckets 10 \
    --batch_size 512 \
    "$@"

# ---- Alternative config: GroupNSTokenizer driven by ns_groups.json ----
# Uses feature grouping from ns_groups.json (7 user groups + 4 item groups).
# With d_model=64 and num_ns=12 (7 user_int + 1 user_dense + 4 item_int),
# only num_queries=1 satisfies d_model % T == 0 (T = num_queries*4 + num_ns).
# To switch, comment out the block above and uncomment the block below.
#
# python3 -u "${SCRIPT_DIR}/train.py" \
#     --ns_tokenizer_type group \
#     --ns_groups_json "${SCRIPT_DIR}/ns_groups.json" \
#     --num_queries 1 \
#     --emb_skip_threshold 1000000 \
#     --num_workers 8 \
#     "$@"
