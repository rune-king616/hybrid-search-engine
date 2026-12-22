import csv
import json
import os
from typing import Dict, Tuple


def load_beir_dataset(
    dataset_name: str, data_dir: str = "data", split: str = "test"
) -> Tuple[Dict[str, Dict[str, str]], Dict[str, str], Dict[str, Dict[str, int]]]:
    base_path = os.path.join(data_dir, dataset_name)

    # 1. Load corpus
    corpus: Dict[str, Dict[str, str]] = {}
    with open(os.path.join(base_path, "corpus.jsonl"), "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            doc = json.loads(line)
            corpus[str(doc["_id"])] = {
                "title": doc.get("title", ""),
                "text": doc.get("text", ""),
            }

    # 2. Load queries
    queries: Dict[str, str] = {}
    with open(os.path.join(base_path, "queries.jsonl"), "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            q = json.loads(line)
            queries[str(q["_id"])] = q["text"]

    # 3. Load qrels (ground-truth relevance scores)
    qrels: Dict[str, Dict[str, int]] = {}
    qrels_path = os.path.join(base_path, "qrels", f"{split}.tsv")
    with open(qrels_path, "r", encoding="utf-8") as f:
        reader = csv.reader(f, delimiter="\t")
        next(reader)  # skip header
        for row in reader:
            if not row:
                continue
            qid, doc_id, score = str(row[0]), str(row[1]), row[2]
            score_int = int(score)
            if score_int > 0:
                qrels.setdefault(qid, {})[doc_id] = score_int

    # Keep only queries that exist in the chosen split's qrels
    filtered_queries = {qid: queries[qid] for qid in qrels if qid in queries}
    filtered_qrels = {qid: qrels[qid] for qid in filtered_queries}
    return corpus, filtered_queries, filtered_qrels


if __name__ == "__main__":
    for name in ["scifact", "nfcorpus"]:
        corpus, queries, qrels = load_beir_dataset(name, split="test")
        sample_qid = next(iter(queries))
        sample_doc_id = next(iter(qrels[sample_qid]))

        print(f"\n=== {name.upper()} (test split) ===")
        print(f"Documents: {len(corpus)} | Test Queries: {len(queries)}")
        print(f"Sample Query [{sample_qid}]: {queries[sample_qid]}")
        print(f"Relevant Doc [{sample_doc_id}] (score={qrels[sample_qid][sample_doc_id]}):")
        print(f"  Title: {corpus[sample_doc_id]['title']}")
        print(f"  Text:  {corpus[sample_doc_id]['text'][:180]}...")

    _, train_q, train_qrels = load_beir_dataset("scifact", split="train")
    _, test_q, test_qrels = load_beir_dataset("scifact", split="test")
    assert set(train_q).isdisjoint(test_q), "Leakage: train and test queries overlap"

    train_pairs = sum(len(docs) for docs in train_qrels.values())
    test_pairs = sum(len(docs) for docs in test_qrels.values())
    print("\n=== SCIFACT SPLIT CHECK ===")
    print(f"Train: {len(train_q)} queries | {train_pairs} positive pairs")
    print(f"Test:  {len(test_q)} queries | {test_pairs} positive pairs")
    print("Disjoint check: PASSED")
