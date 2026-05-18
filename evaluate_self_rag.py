#!/usr/bin/env python3
"""Evaluate a Self-RAG-style pipeline on HotpotQA fullwiki without topic partitioning.

This follows the public AkariAsai/self-rag short-form setup at the control-flow
level: retrieve passages, generate with reflection signals, judge relevance /
support / utility, and score the final short answer. It uses the fixed HotpotQA
fullwiki index instead of topic filtering.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import string
import time
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any

from naive_rag.index_io import l2_normalize_vector, load_json, read_jsonl
from naive_rag.llm_client import call_chat_completion, load_default_env_files, resolve_llm_settings
from self_rag.reflection import normalize_reflection_payload, parse_json_object, self_rag_output_text, strip_reflection_tokens


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Self-RAG-style HotpotQA evaluation without topic partitioning.")
    parser.add_argument("--index-dir", type=Path, default=Path("result/naive_rag"))
    parser.add_argument("--data-file", type=Path, default=Path("data/hotpot_dev_fullwiki_v1.json"))
    parser.add_argument("--limit", type=int)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--output-dir", type=Path, default=Path("result/self_rag/hotpotqa_eval/reference_self_rag_fullwiki"))
    parser.add_argument("--mode", choices=["adaptive_retrieval", "always_retrieve", "no_retrieval"], default="always_retrieve")
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--threshold", type=float, default=0.2)
    parser.add_argument("--use-groundness", action="store_true", default=True)
    parser.add_argument("--use-utility", action="store_true", default=True)
    parser.add_argument("--use-seqscore", action="store_true", default=True)
    parser.add_argument("--device")
    parser.add_argument("--env-file", type=Path)
    parser.add_argument("--base-url")
    parser.add_argument("--model")
    parser.add_argument("--answer-temperature", type=float, default=0.0)
    parser.add_argument("--answer-max-tokens", type=int, default=96)
    parser.add_argument("--sleep-sec", type=float, default=0.0)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--no-save-prompts", action="store_true")
    parser.add_argument("--progress-every", type=int, default=25)
    return parser.parse_args()


def normalize_answer(text: Any) -> str:
    text = str(text).lower()
    text = "".join(ch for ch in text if ch not in set(string.punctuation))
    text = re.sub(r"\b(a|an|the)\b", " ", text)
    return " ".join(text.split())


def answer_tokens(text: Any) -> list[str]:
    normalized = normalize_answer(text)
    return normalized.split() if normalized else []


def exact_match(prediction: str, gold: str) -> float:
    return float(normalize_answer(prediction) == normalize_answer(gold))


def relaxed_accuracy(prediction: str, gold: str) -> float:
    pred = normalize_answer(prediction)
    truth = normalize_answer(gold)
    if not pred or not truth:
        return float(pred == truth)
    if truth in {"yes", "no"} or pred in {"yes", "no"}:
        return float(pred == truth)
    return float(pred == truth or truth in pred or pred in truth)


def token_f1(prediction: str, gold: str) -> float:
    pred_tokens = answer_tokens(prediction)
    gold_tokens = answer_tokens(gold)
    common = Counter(pred_tokens) & Counter(gold_tokens)
    num_same = sum(common.values())
    if not pred_tokens or not gold_tokens:
        return float(pred_tokens == gold_tokens)
    if num_same == 0:
        return 0.0
    precision = num_same / len(pred_tokens)
    recall = num_same / len(gold_tokens)
    return 2 * precision * recall / (precision + recall)


def semantic_similarity(model: Any, prediction: str, gold: str) -> float:
    import numpy as np

    pred = normalize_answer(prediction)
    truth = normalize_answer(gold)
    if not pred or not truth:
        return float(pred == truth)
    embeddings = model.encode([pred, truth], convert_to_numpy=True, show_progress_bar=False)
    left = l2_normalize_vector(np.asarray(embeddings[0], dtype=np.float32))
    right = l2_normalize_vector(np.asarray(embeddings[1], dtype=np.float32))
    return float(left @ right)


def load_index(index_dir: Path):
    import numpy as np

    index_dir = index_dir.resolve()
    manifest = load_json(index_dir / "manifest.json")
    chunks_path = Path(manifest["chunks_path"])
    embeddings_path = Path(manifest["embeddings_path"])
    if not chunks_path.is_absolute():
        chunks_path = index_dir / chunks_path.name
    if not embeddings_path.is_absolute():
        embeddings_path = index_dir / embeddings_path.name
    chunks = read_jsonl(chunks_path)
    embeddings = np.load(embeddings_path, mmap_mode="r")
    if len(chunks) != embeddings.shape[0]:
        raise ValueError(f"Index mismatch: {len(chunks)} chunks but {embeddings.shape[0]} embeddings")
    return manifest, chunks, embeddings


def retrieve(question_embedding: Any, chunks: list[dict[str, Any]], embeddings: Any, top_k: int) -> list[dict[str, Any]]:
    import numpy as np

    candidate_indices = np.arange(len(chunks))
    candidate_scores = embeddings[candidate_indices] @ question_embedding
    top_k = min(top_k, len(candidate_indices))
    if top_k == len(candidate_indices):
        local_top_indices = np.argsort(-candidate_scores)
    else:
        local_top_indices = np.argpartition(-candidate_scores, top_k - 1)[:top_k]
        local_top_indices = local_top_indices[np.argsort(-candidate_scores[local_top_indices])]
    results = []
    for rank, local_index in enumerate(local_top_indices, 1):
        index = int(candidate_indices[int(local_index)])
        chunk = dict(chunks[index])
        chunk["rank"] = rank
        chunk["score"] = float(candidate_scores[int(local_index)])
        results.append(chunk)
    return results


def compact_retrieved_chunks(chunks: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        {
            "rank": item.get("rank"),
            "score": item.get("score"),
            "topic_id": item.get("topic_id"),
            "article_id": item.get("article_id"),
            "title": item.get("title"),
            "chunk_id": item.get("chunk_id"),
        }
        for item in chunks
    ]


def build_self_rag_prompt(question: str, retrieved_chunks: list[dict[str, Any]], mode: str) -> str:
    context_blocks = []
    for item in retrieved_chunks:
        paragraph = f"{item.get('title', 'Unknown')}\n{item.get('text', '')}"
        context_blocks.append(f"[{item['rank']}] <paragraph>{paragraph}</paragraph>")
    contexts = "\n\n".join(context_blocks) if context_blocks else "No retrieved paragraphs."
    return f"""You are evaluating a HotpotQA short-answer task using the SELF-RAG reflection style.
Return valid JSON only.

SELF-RAG reflection labels:
- retrieval must be exactly one of: [Retrieval], [No Retrieval]
- each document relevance must be exactly one of: [Relevant], [Irrelevant]
- support must be exactly one of: [Fully supported], [Partially supported], [No support]
- utility must be an integer from 1 to 5

Mode: {mode}
Question: {question}
Retrieved paragraphs:
{contexts}

Choose the shortest possible answer only: entity, name, date, number, yes, or no.
If the answer is not supported by the retrieved paragraphs, answer exactly: no.

Return JSON with this schema:
{{
  "retrieval": "[Retrieval]" or "[No Retrieval]",
  "doc_judgments": [{{"rank": 1, "relevance": "[Relevant]" or "[Irrelevant]"}}],
  "support": "[Fully supported]" or "[Partially supported]" or "[No support]",
  "utility": 1,
  "answer": "short answer only"
}}
"""


def build_no_retrieval_prompt(question: str) -> str:
    return f"""Answer the HotpotQA question with the shortest possible answer only.
Return only the entity, name, date, number, yes, or no.
Do not explain.

Question: {question}
Short answer:
"""


def existing_ids(records_path: Path) -> set[str]:
    ids = set()
    if not records_path.exists():
        return ids
    with records_path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue
            if "id" in record:
                ids.add(str(record["id"]))
    return ids


def read_existing_rows(records_path: Path) -> list[dict[str, Any]]:
    rows = []
    if not records_path.exists():
        return rows
    with records_path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def append_csv_row(path: Path, row: dict[str, Any]) -> None:
    fieldnames = [
        "id", "question", "gold_answer", "prediction", "em", "acc", "f1", "g_sem", "token",
        "retrieval_token", "support_token", "utility", "retrieved_titles", "latency_sec",
    ]
    write_header = not path.exists()
    with path.open("a", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if write_header:
            writer.writeheader()
        writer.writerow({key: row.get(key) for key in fieldnames})


def write_summary(path: Path, rows: list[dict[str, Any]], config: dict[str, Any]) -> None:
    count = len(rows)
    summary = {
        "count": count,
        "config": config,
        "metrics": {
            "EM": sum(row["em"] for row in rows) / count if count else 0.0,
            "Acc": sum(row["acc"] for row in rows) / count if count else 0.0,
            "F1": sum(row["f1"] for row in rows) / count if count else 0.0,
            "G-Sem": sum(row["g_sem"] for row in rows) / count if count else 0.0,
            "Token": sum(row["token"] for row in rows) / count if count else 0.0,
        },
        "self_rag": {
            "retrieval": sum(1 for row in rows if row.get("retrieval_token") == "[Retrieval]"),
            "no_retrieval": sum(1 for row in rows if row.get("retrieval_token") == "[No Retrieval]"),
            "fully_supported": sum(1 for row in rows if row.get("support_token") == "[Fully supported]"),
            "partially_supported": sum(1 for row in rows if row.get("support_token") == "[Partially supported]"),
            "no_support": sum(1 for row in rows if row.get("support_token") == "[No support]"),
            "avg_utility": sum(row.get("utility", 0) for row in rows) / count if count else 0.0,
        },
    }
    with path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)


def main() -> int:
    args = parse_args()

    import numpy as np
    from sentence_transformers import SentenceTransformer

    load_default_env_files(args.env_file)
    base_url, model_name, api_key = resolve_llm_settings(args.base_url, args.model)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    records_path = args.output_dir / "records.jsonl"
    predictions_csv_path = args.output_dir / "predictions.csv"
    summary_path = args.output_dir / "summary.json"

    manifest, chunks, embeddings = load_index(args.index_dir)
    embedding_model = SentenceTransformer(manifest["embedding_model"], device=args.device)
    dataset = json.load(open(args.data_file, encoding="utf-8"))
    end = len(dataset) if args.limit is None else min(len(dataset), args.start + args.limit)
    selected_indices = list(range(args.start, end))
    done_ids = existing_ids(records_path) if args.resume else set()
    rows_for_summary = read_existing_rows(records_path) if args.resume else []
    config = {
        "dataset": "hotpotqa/hotpot_qa",
        "config": "fullwiki",
        "split": "validation",
        "start": args.start,
        "limit": args.limit,
        "index_dir": str(args.index_dir.resolve()),
        "top_k": args.top_k,
        "topic_partitioning": False,
        "self_rag": True,
        "self_rag_source": "akariasai/self-rag adapted short-form flow",
        "mode": args.mode,
        "threshold": args.threshold,
        "use_groundness": args.use_groundness,
        "use_utility": args.use_utility,
        "use_seqscore": args.use_seqscore,
        "model_name": model_name,
        "embedding_model": manifest["embedding_model"],
    }

    with records_path.open("a", encoding="utf-8") as records_file:
        for seen, index in enumerate(selected_indices, 1):
            example = dataset[index]
            example_id = str(example.get("_id", index))
            if example_id in done_ids:
                continue
            started_at = time.perf_counter()
            question = str(example["question"])
            gold_answer = str(example["answer"])
            retrieved_chunks = []
            if args.mode != "no_retrieval":
                query_embedding = embedding_model.encode([question], convert_to_numpy=True, show_progress_bar=False)[0]
                query_embedding = l2_normalize_vector(np.asarray(query_embedding, dtype=np.float32))
                retrieved_chunks = retrieve(query_embedding, chunks, embeddings, args.top_k)

            if args.mode == "no_retrieval":
                raw_generation = call_chat_completion(
                    messages=[
                        {"role": "system", "content": "You answer HotpotQA questions with the shortest possible answer only."},
                        {"role": "user", "content": build_no_retrieval_prompt(question)},
                    ],
                    base_url=base_url,
                    model_name=model_name,
                    api_key=api_key,
                    temperature=args.answer_temperature,
                    max_tokens=32,
                )
                reflection = normalize_reflection_payload({"retrieval": "[No Retrieval]", "answer": raw_generation}, raw_generation)
                prompt = build_no_retrieval_prompt(question)
            else:
                prompt = build_self_rag_prompt(question, retrieved_chunks, args.mode)
                raw_generation = call_chat_completion(
                    messages=[
                        {"role": "system", "content": "You generate SELF-RAG reflection labels and a short HotpotQA answer as valid JSON only."},
                        {"role": "user", "content": prompt},
                    ],
                    base_url=base_url,
                    model_name=model_name,
                    api_key=api_key,
                    temperature=args.answer_temperature,
                    max_tokens=args.answer_max_tokens,
                )
                reflection = normalize_reflection_payload(parse_json_object(raw_generation), raw_generation)

            prediction = strip_reflection_tokens(reflection["answer"])
            row = {
                "id": example_id,
                "question": question,
                "gold_answer": gold_answer,
                "prediction": prediction,
                "self_rag_output": self_rag_output_text(reflection),
                "raw_generation": raw_generation,
                "em": exact_match(prediction, gold_answer),
                "acc": relaxed_accuracy(prediction, gold_answer),
                "f1": token_f1(prediction, gold_answer),
                "g_sem": semantic_similarity(embedding_model, prediction, gold_answer),
                "token": len(answer_tokens(prediction)),
                "retrieval_token": reflection["retrieval"],
                "support_token": reflection["support"],
                "utility": reflection["utility"],
                "doc_judgments": reflection["doc_judgments"],
                "selected_topic_ids": [],
                "retrieved_chunks": compact_retrieved_chunks(retrieved_chunks),
                "retrieved_titles": [item.get("title") for item in retrieved_chunks],
                "latency_sec": round(time.perf_counter() - started_at, 3),
            }
            if not args.no_save_prompts:
                row["prompt"] = prompt
            records_file.write(json.dumps(row, ensure_ascii=False) + "\n")
            records_file.flush()
            append_csv_row(
                predictions_csv_path,
                {**row, "retrieved_titles": json.dumps(row["retrieved_titles"], ensure_ascii=False)},
            )
            rows_for_summary.append(row)
            if seen == 1 or seen % args.progress_every == 0 or seen == len(selected_indices):
                write_summary(summary_path, rows_for_summary, config)
                metrics = load_json(summary_path)["metrics"]
                print(
                    f"{len(rows_for_summary)}/{end - args.start} examples | "
                    f"EM {metrics['EM']:.4f} Acc {metrics['Acc']:.4f} F1 {metrics['F1']:.4f} "
                    f"G-Sem {metrics['G-Sem']:.4f}",
                    flush=True,
                )
            if args.sleep_sec > 0:
                time.sleep(args.sleep_sec)
    write_summary(summary_path, rows_for_summary, config)
    print(f"Records: {records_path.resolve()}")
    print(f"Predictions CSV: {predictions_csv_path.resolve()}")
    print(f"Summary: {summary_path.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
