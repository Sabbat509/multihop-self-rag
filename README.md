# MultiHop-RAG Self-RAG Evaluation

This repository contains a standalone Self-RAG-style evaluation on the MultiHop-RAG dataset. It uses the MultiHop-RAG full corpus index without topic partitioning.

## Experiment

Dataset: [`yixuantt/MultiHopRAG`](https://github.com/yixuantt/MultiHop-RAG/)

RAG method: Self-RAG-style short-answer pipeline without topic partitioning

Local model: Ollama `gemma2:2b`

Pipeline:

1. Build a full-corpus vector index from the MultiHop-RAG corpus.
2. Embed each query with `all-MiniLM-L6-v2`.
3. Retrieve top-10 chunks from the full corpus.
4. Generate a short answer from retrieved passages.
5. Generate Self-RAG reflection labels for retrieval, support, utility, and document relevance.
6. Evaluate with EM, Acc, F1, G-Sem, and Tok.

Note: local `gemma2:2b` was unstable when asked to produce answer and reflection JSON in one pass, so this implementation uses a robust two-step local adaptation: answer generation first, Self-RAG reflection labeling second.

## Final Result

| Method | EM | Acc | F1 | G-Sem | Tok |
|---|---:|---:|---:|---:|---:|
| Self-RAG | 57.75 | 61.31 | 58.71 | 76.21 | 2.65 |

Raw metric values are stored in `results/reference_self_rag_full_corpus/summary.json`.

Self-RAG counters:

| Signal | Count / Value |
|---|---:|
| Retrieval | 2542 |
| No Retrieval | 14 |
| Fully supported | 2459 |
| Partially supported | 96 |
| No support | 1 |
| Avg utility | 1.71 |

## Files

```text
evaluate_multihop_self_rag.py        # MultiHop-RAG Self-RAG evaluator
evaluate_self_rag.py                 # HotpotQA Self-RAG reference/adaptation source
build_multihop_doc_data.py           # normalize MultiHop-RAG corpus into doc_data.pkl
build_reference_index.py             # build normalized numpy vector index
self_rag/                            # Self-RAG reflection parsing helpers
naive_rag/                           # shared retrieval, IO, chunking, and LLM utilities
results/reference_self_rag_full_corpus/
  summary.json                       # final metrics
  predictions.csv                    # final predictions table
  records.jsonl.gz                   # compressed full per-example records
```

To inspect full records:

```bash
gunzip -c results/reference_self_rag_full_corpus/records.jsonl.gz | head
```

## Reproduce

Install dependencies:

```bash
python -m venv .venv
. .venv/bin/activate
pip install -r requirements.txt
```

Download/prepare MultiHop-RAG under `datasets/multihop_rag/raw/`, then build document data and the full-corpus index:

```bash
python build_multihop_doc_data.py \
  --corpus-file datasets/multihop_rag/raw/corpus.jsonl \
  --out-file datasets/multihop_rag/intermediate/doc_data.pkl

python build_reference_index.py \
  --doc-data datasets/multihop_rag/intermediate/doc_data.pkl \
  --output-dir datasets/multihop_rag/indexes/full_corpus/vector_index \
  --device cuda:0
```

Start Ollama with Gemma:

```bash
ollama serve
ollama pull gemma2:2b
```

Run evaluation:

```bash
python evaluate_multihop_self_rag.py \
  --data-file datasets/multihop_rag/raw/qa.jsonl \
  --index-dir datasets/multihop_rag/indexes/full_corpus/vector_index \
  --output-dir results/reference_self_rag_full_corpus \
  --device cuda:0 \
  --model gemma2:2b \
  --top-k 10 \
  --resume
```

## Metrics

- `EM`: normalized exact match.
- `Acc`: relaxed answer accuracy with containment matching for non-yes/no answers.
- `F1`: token-level answer F1.
- `G-Sem`: embedding semantic similarity between generated and gold answers.
- `Tok`: average generated answer token count after answer normalization.
