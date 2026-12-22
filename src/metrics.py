import math
from typing import Dict, Iterable, Sequence


def recall_at_k(
    ranked_ids: Sequence[str], relevant_ids: Iterable[str], k: int
) -> float:
    relevant_set = set(relevant_ids)
    if not relevant_set:
        return 0.0

    found = sum(1 for doc in ranked_ids[:k] if doc in relevant_set)
    return found / len(relevant_set)


def mrr_at_k(
    ranked_ids: Sequence[str], relevant_ids: Iterable[str], k: int
) -> float:
    relevant_set = set(relevant_ids)
    for position, doc in enumerate(ranked_ids[:k], start=1):
        if doc in relevant_set:
            return 1.0 / position
    return 0.0


def ndcg_at_k(
    ranked_ids: Sequence[str], relevant_ids: Iterable[str], k: int
) -> float:
    relevant_set = set(relevant_ids)
    if not relevant_set:
        return 0.0

    dcg = 0.0
    for position, doc in enumerate(ranked_ids[:k], start=1):
        if doc in relevant_set:
            dcg += 1.0 / math.log2(position + 1)

    ideal_count = min(len(relevant_set), k)
    idcg = sum(1.0 / math.log2(pos + 1) for pos in range(1, ideal_count + 1))
    if idcg == 0.0:
        return 0.0

    return dcg / idcg


def evaluate_run(
    run: Dict[str, Dict[str, float]],
    qrels: Dict[str, Dict[str, int]],
) -> Dict[str, float]:
    n = len(qrels)
    if n == 0:
        return {
            "nDCG@10": 0.0,
            "MRR@10": 0.0,
            "Recall@10": 0.0,
            "Recall@100": 0.0,
        }

    totals = {
        "nDCG@10": 0.0,
        "MRR@10": 0.0,
        "Recall@10": 0.0,
        "Recall@100": 0.0,
    }

    for qid, rel_docs in qrels.items():
        relevant_ids = [doc_id for doc_id, score in rel_docs.items() if score > 0]
        sorted_docs = sorted(
            run.get(qid, {}).items(), key=lambda item: item[1], reverse=True
        )
        ranked_ids = [doc_id for doc_id, _ in sorted_docs]

        totals["nDCG@10"] += ndcg_at_k(ranked_ids, relevant_ids, 10)
        totals["MRR@10"] += mrr_at_k(ranked_ids, relevant_ids, 10)
        totals["Recall@10"] += recall_at_k(ranked_ids, relevant_ids, 10)
        totals["Recall@100"] += recall_at_k(ranked_ids, relevant_ids, 100)

    return {metric: score / n for metric, score in totals.items()}
