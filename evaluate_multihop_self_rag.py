#!/usr/bin/env python3
"""Evaluate a Self-RAG-style pipeline on MultiHop-RAG without topic partitioning.

Pipeline: MultiHop-RAG query -> optional full-corpus retrieval -> Self-RAG
reflection JSON with answer/support/utility -> EM / Acc / F1 / G-Sem / Token.
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from datetime import datetime
from pathlib import Path
from typing import Any

from evaluate_self_rag import (
    answer_tokens,
    compact_retrieved_chunks,
    exact_match,
    existing_ids,
    load_index,
    normalize_answer,
    read_existing_rows,
    relaxed_accuracy,
    retrieve,
    semantic_similarity,
    token_f1,
)
from naive_rag.index_io import l2_normalize_vector, load_json
from naive_rag.llm_client import call_chat_completion, load_default_env_files, resolve_llm_settings
from self_rag.reflection import normalize_reflection_payload, self_rag_output_text, strip_reflection_tokens
import re


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Self-RAG-style MultiHop-RAG evaluation without topic partitioning.")
    parser.add_argument("--index-dir", type=Path, default=Path("datasets/multihop_rag/indexes/full_corpus/vector_index"))
    parser.add_argument("--data-file", type=Path, default=Path("datasets/multihop_rag/raw/qa.jsonl"))
    parser.add_argument("--limit", type=int)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--output-dir", type=Path, default=Path("experiments/multihop_rag/self_rag/reference_self_rag_full_corpus"))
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


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def build_self_rag_prompt(question: str, retrieved_chunks: list[dict[str, Any]], mode: str) -> str:
    context_blocks = []
    for item in retrieved_chunks:
        paragraph = f"{item.get('title', 'Unknown')}\n{item.get('text', '')}"
        context_blocks.append(f"[{item['rank']}] <paragraph>{paragraph}</paragraph>")
    contexts = "\n\n".join(context_blocks) if context_blocks else "No retrieved paragraphs."
    return f"""Use the retrieved paragraphs to answer the MultiHop-RAG question.
Follow this Self-RAG output format exactly, with one field per line:
ANSWER: <short answer only>
RETRIEVAL: [Retrieval] or [No Retrieval]
SUPPORT: [Fully supported] or [Partially supported] or [No support]
UTILITY: <integer from 1 to 5>
DOCS: 1:[Relevant]; 2:[Irrelevant]

Rules:
- ANSWER must be the answer to the question, not a reflection label.
- ANSWER should be an entity, name, date, number, yes, or no when possible.
- Do not explain the answer.
- Do not use markdown or JSON.
- Use no only when the question is a yes/no question and the supported answer is no.
- Mark support based on whether the retrieved paragraphs justify the answer.

Mode: {mode}
Question: {question}
Retrieved paragraphs:
{contexts}
"""


def parse_self_rag_text(text: str) -> dict[str, Any]:
    raw = str(text).strip()
    fields: dict[str, str] = {}
    for line in raw.splitlines():
        if ":" not in line:
            continue
        key, value = line.split(":", 1)
        key = key.strip().lower()
        value = value.strip()
        if key in {"answer", "retrieval", "support", "utility", "docs"}:
            fields[key] = value
    if "answer" not in fields:
        match = re.search(r"ANSWER\s*:\s*(.+?)(?:\n[A-Z]+\s*:|$)", raw, flags=re.IGNORECASE | re.DOTALL)
        if match:
            fields["answer"] = match.group(1).strip()
    answer = fields.get("answer") or raw.splitlines()[0] if raw else ""
    retrieval = fields.get("retrieval", "[Retrieval]")
    support = fields.get("support", "[Partially supported]")
    utility = fields.get("utility", "3")
    docs_text = fields.get("docs", "")
    doc_judgments = []
    for rank, label in re.findall(r"(\d+)\s*:\s*(\[[^\]]+\]|Relevant|Irrelevant)", docs_text, flags=re.IGNORECASE):
        doc_judgments.append({"rank": int(rank), "relevance": label})
    return normalize_reflection_payload(
        {
            "retrieval": retrieval,
            "support": support,
            "utility": utility,
            "answer": answer,
            "doc_judgments": doc_judgments,
        },
        answer,
    )


def build_answer_prompt(question: str, retrieved_chunks: list[dict[str, Any]]) -> str:
    context_blocks = []
    for item in retrieved_chunks:
        context_blocks.append(
            "\n".join(
                [
                    f"[{item['rank']}] Title: {item.get('title', 'Unknown')}",
                    f"Article ID: {item.get('article_id')}",
                    f"Context: {item.get('text', '')}",
                ]
            )
        )
    return f"""Use only the context below to answer the MultiHop-RAG question.
Return the shortest correct answer only.
Return only the entity, name, date, number, yes, or no when possible.
Do not explain.
Do not include citations.
If the answer is not in the context, make the best short answer guess from the context.

Context:
{chr(10).join(context_blocks)}

Question:
{question}

Short answer:
"""


def build_reflection_prompt(question: str, answer: str, retrieved_chunks: list[dict[str, Any]], mode: str) -> str:
    context_blocks = []
    for item in retrieved_chunks:
        context_blocks.append(f"[{item['rank']}] {item.get('title', 'Unknown')}: {item.get('text', '')[:900]}")
    contexts = "\n\n".join(context_blocks) if context_blocks else "No retrieved paragraphs."
    return f"""Judge the answer using Self-RAG reflection labels.
Return only these four lines:
RETRIEVAL: [Retrieval] or [No Retrieval]
SUPPORT: [Fully supported] or [Partially supported] or [No support]
UTILITY: 1, 2, 3, 4, or 5
DOCS: 1:[Relevant]; 2:[Irrelevant]

Mode: {mode}
Question: {question}
Answer: {answer}
Retrieved paragraphs:
{contexts}
"""


def parse_reflection_only(text: str, answer: str) -> dict[str, Any]:
    reflection = parse_self_rag_text("ANSWER: " + answer + "\n" + str(text))
    reflection["answer"] = answer
    return reflection


def build_no_retrieval_prompt(question: str) -> str:
    return f"""Answer the MultiHop-RAG question with the shortest possible answer only.
Return only the entity, name, date, number, yes, or no when possible.
Do not explain.

Question: {question}
Short answer:
"""


def evidence_titles(example: dict[str, Any]) -> list[str]:
    titles = []
    for item in example.get("evidence_list") or []:
        title = item.get("title")
        if title and title not in titles:
            titles.append(title)
    return titles


def append_csv_row(path: Path, row: dict[str, Any]) -> None:
    fieldnames = [
        "id", "question_type", "question", "gold_answer", "prediction",
        "em", "acc", "f1", "g_sem", "token", "retrieval_token",
        "support_token", "utility", "retrieved_titles", "evidence_titles", "latency_sec",
    ]
    write_header = not path.exists()
    with path.open("a", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if write_header:
            writer.writeheader()
        writer.writerow({key: row.get(key) for key in fieldnames})


def write_summary(path: Path, rows: list[dict[str, Any]], config: dict[str, Any]) -> None:
    count = len(rows)
    metrics = {
        "EM": sum(row["em"] for row in rows) / count if count else 0.0,
        "Acc": sum(row["acc"] for row in rows) / count if count else 0.0,
        "F1": sum(row["f1"] for row in rows) / count if count else 0.0,
        "G-Sem": sum(row["g_sem"] for row in rows) / count if count else 0.0,
        "Token": sum(row["token"] for row in rows) / count if count else 0.0,
    }
    by_type: dict[str, dict[str, float]] = {}
    for question_type in sorted({str(row.get("question_type", "unknown")) for row in rows}):
        subset = [row for row in rows if str(row.get("question_type", "unknown")) == question_type]
        n = len(subset)
        by_type[question_type] = {
            "count": n,
            "EM": sum(row["em"] for row in subset) / n if n else 0.0,
            "Acc": sum(row["acc"] for row in subset) / n if n else 0.0,
            "F1": sum(row["f1"] for row in subset) / n if n else 0.0,
            "G-Sem": sum(row["g_sem"] for row in subset) / n if n else 0.0,
            "Token": sum(row["token"] for row in subset) / n if n else 0.0,
        }
    payload = {
        "count": count,
        "config": config,
        "metrics": metrics,
        "metrics_by_question_type": by_type,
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
        json.dump(payload, f, ensure_ascii=False, indent=2)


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
    dataset = read_jsonl(args.data_file)
    end = len(dataset) if args.limit is None else min(len(dataset), args.start + args.limit)
    selected_indices = list(range(args.start, end))
    done_ids = existing_ids(records_path) if args.resume else set()
    rows_for_summary = read_existing_rows(records_path) if args.resume else []
    config = {
        "dataset": "yixuantt/MultiHopRAG",
        "split": "train",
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
            example_id = str(example.get("id") or index)
            if example_id in done_ids:
                continue
            started_at = time.perf_counter()
            question = str(example["query"])
            gold_answer = str(example["answer"])
            retrieved_chunks = []
            if args.mode != "no_retrieval":
                query_embedding = embedding_model.encode([question], convert_to_numpy=True, show_progress_bar=False)[0]
                query_embedding = l2_normalize_vector(np.asarray(query_embedding, dtype=np.float32))
                retrieved_chunks = retrieve(query_embedding, chunks, embeddings, args.top_k)

            if args.mode == "no_retrieval":
                prompt = build_no_retrieval_prompt(question)
                raw_generation = call_chat_completion(
                    messages=[
                        {"role": "system", "content": "You answer MultiHop-RAG questions with the shortest possible answer only."},
                        {"role": "user", "content": prompt},
                    ],
                    base_url=base_url,
                    model_name=model_name,
                    api_key=api_key,
                    temperature=args.answer_temperature,
                    max_tokens=32,
                )
                reflection = normalize_reflection_payload({"retrieval": "[No Retrieval]", "answer": raw_generation}, raw_generation)
            else:
                prompt = build_answer_prompt(question, retrieved_chunks)
                raw_answer = call_chat_completion(
                    messages=[
                        {"role": "system", "content": "You answer MultiHop-RAG questions with the shortest possible answer only."},
                        {"role": "user", "content": prompt},
                    ],
                    base_url=base_url,
                    model_name=model_name,
                    api_key=api_key,
                    temperature=args.answer_temperature,
                    max_tokens=48,
                ).strip()
                reflection_prompt = build_reflection_prompt(question, raw_answer, retrieved_chunks, args.mode)
                raw_reflection = call_chat_completion(
                    messages=[
                        {"role": "system", "content": "You judge retrieved evidence with Self-RAG reflection labels. Return labels only."},
                        {"role": "user", "content": reflection_prompt},
                    ],
                    base_url=base_url,
                    model_name=model_name,
                    api_key=api_key,
                    temperature=args.answer_temperature,
                    max_tokens=64,
                )
                raw_generation = raw_answer + "\n" + raw_reflection
                reflection = parse_reflection_only(raw_reflection, raw_answer)

            prediction = strip_reflection_tokens(reflection["answer"])
            row = {
                "id": example_id,
                "question_type": example.get("question_type", "unknown"),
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
                "evidence_titles": evidence_titles(example),
                "latency_sec": round(time.perf_counter() - started_at, 3),
            }
            if not args.no_save_prompts:
                row["prompt"] = prompt
                if args.mode != "no_retrieval":
                    row["reflection_prompt"] = reflection_prompt
            records_file.write(json.dumps(row, ensure_ascii=False) + "\n")
            records_file.flush()
            append_csv_row(
                predictions_csv_path,
                {
                    **row,
                    "retrieved_titles": json.dumps(row["retrieved_titles"], ensure_ascii=False),
                    "evidence_titles": json.dumps(row["evidence_titles"], ensure_ascii=False),
                },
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
