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
            doc = json.loads(line)
            corpus[doc["_id"]] = {
                "title": doc.get("title", ""),
                "text": doc.get("text", ""),
            }

    # 2. Load queries
    queries: Dict[str, str] = {}
    with open(os.path.join(base_path, "queries.jsonl"), "r", encoding="utf-8") as f:
        for line in f:
            q = json.loads(line)
            queries[q["_id"]] = q["text"]

    # 3. Load qrels (ground-truth relevance scores)
    qrels: Dict[str, Dict[str, int]] = {}
    qrels_path = os.path.join(base_path, "qrels", f"{split}.tsv")
    with open(qrels_path, "r", encoding="utf-8") as f:
        reader = csv.reader(f, delimiter="\t")
        next(reader)  # skip header
        for qid, doc_id, score in reader:
            score_int = int(score)
            if score_int > 0:
                qrels.setdefault(qid, {})[doc_id] = score_int

    # Keep only queries that exist in the chosen split's qrels
    filtered_queries = {qid: queries[qid] for qid in qrels if qid in queries}
    return corpus, filtered_queries, qrels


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