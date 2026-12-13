# Retrieval baseline

Local run on 2026-12-13 using the 3b764af lexical engine. No remote embeddings
or generated answers. Each query has its own LongMemEval-S history. LoCoMo
queries share a database only within the same conversation. Scores count
questions where the first five results include any cited evidence (all
cited evidence in parentheses). These are retrieval diagnostics, not the
official answer-generation metric.

| Source | Questions | SynapStore lexical | BM25 | Reciprocal rank fusion |
|---|---:|---:|---:|---:|
| LongMemEval-S | 470 | 382 (261) | 456 (390) | 434 (350) |
| LoCoMo | 1527 | 377 (319) | 764 (632) | 595 (492) |

Excluded abstention, adversarial and missing or unresolved evidence cases.
The evaluation unit is a session for LongMemEval and an utterance for LoCoMo.
SynapStore retrieves up to 100 chunks, collapsed by source. BM25 scores
whole units with k1=1.2, b=0.75. Fusion uses the first 100 ranks and k=60.
Chunking, speaker names, duplicates and tie order can affect scores.
Do not infer production quality from the feature-hashing baseline.

    mkdir -p target/eval
    curl -fLsS https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned/resolve/main/longmemeval_s_cleaned.json -o target/eval/long.json
    curl -fLsS https://raw.githubusercontent.com/snap-research/locomo/main/data/locomo10.json -o target/eval/locomo.json
    cargo build --release --example retrieval
    python3 scripts/retrieval.py target/eval/locomo.json target/eval/long.json

SHA-256 of input files

    79fa87e90f04081343b8c8debecb80a9a6842b76a7aa537dc9fdf651ea698ff4  locomo.json
    d6f21ea9d60a0d56f34a05b609c79c88a451d2ae03597821ea3d5a9678c3a442  long.json
