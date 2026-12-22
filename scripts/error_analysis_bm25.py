from typing import Dict, List, Optional, Tuple

from src.bm25 import BM25Retriever
from src.data_loader import load_beir_dataset
from src.tokenizer import tokenize


def analyze_overlap(query: str, doc: Dict[str, str]) -> Tuple[List[str], List[str]]:
    q_tokens = set(tokenize(query, use_stemming=True))
    d_tokens = set(tokenize(f"{doc['title']} {doc['text']}", use_stemming=True))
    matched = sorted(q_tokens & d_tokens)
    missing = sorted(q_tokens - d_tokens)
    return matched, missing


def print_examples(
    label: str,
    cases: List[Tuple[str, Optional[int], str]],
    queries: Dict[str, str],
    corpus: Dict[str, Dict[str, str]],
    qrels: Dict[str, Dict[str, int]],
    limit: int = 5,
) -> None:
    print(f"\n=== {label} (showing {min(limit, len(cases))} of {len(cases)}) ===")
    for qid, rank, top1_id in cases[:limit]:
        rel_doc_id = next(iter(qrels[qid]))
        matched, missing = analyze_overlap(queries[qid], corpus[rel_doc_id])
        total_q = len(matched) + len(missing)
        rank_str = f"rank={rank}" if rank is not None else "rank=>100 (MISS)"

        print(f"\nQuery [{qid}] ({rank_str}): {queries[qid]}")
        print(f"  Relevant [{rel_doc_id}]: {corpus[rel_doc_id]['title']}")
        print(
            f"  Token overlap: {len(matched)}/{total_q} | "
            f"Matched={matched} | Missing={missing}"
        )
        print(f"  BM25 #1  [{top1_id}]: {corpus[top1_id]['title']}")


def main() -> None:
    corpus, train_queries, train_qrels = load_beir_dataset("scifact", split="train")
    retriever = BM25Retriever(corpus, k1=1.5, b=0.75, use_stemming=True)
    train_run = retriever.batch_search(train_queries, top_k=100)

    buckets = {"rank_1": 0, "rank_2_10": 0, "rank_11_100": 0, "missed_100": 0}
    misses: List[Tuple[str, Optional[int], str]] = []
    near_misses: List[Tuple[str, Optional[int], str]] = []
    miss_overlaps: List[float] = []
    hit_overlaps: List[float] = []

    for qid, rel_docs in train_qrels.items():
        sorted_docs = sorted(
            train_run.get(qid, {}).items(), key=lambda item: item[1], reverse=True
        )
        ranked_ids = [doc_id for doc_id, _ in sorted_docs]
        rank_map = {doc_id: idx for idx, doc_id in enumerate(ranked_ids, start=1)}
        top1_id = ranked_ids[0]

        found_ranks = [rank_map[d] for d in rel_docs if d in rank_map]
        best_rank = min(found_ranks) if found_ranks else None

        rel_doc_id = next(iter(rel_docs))
        matched, missing = analyze_overlap(train_queries[qid], corpus[rel_doc_id])
        ratio = len(matched) / max(len(matched) + len(missing), 1)

        if best_rank == 1:
            buckets["rank_1"] += 1
            hit_overlaps.append(ratio)
        elif best_rank is not None and best_rank <= 10:
            buckets["rank_2_10"] += 1
            hit_overlaps.append(ratio)
        elif best_rank is not None:
            buckets["rank_11_100"] += 1
            near_misses.append((qid, best_rank, top1_id))
        else:
            buckets["missed_100"] += 1
            misses.append((qid, None, top1_id))
            miss_overlaps.append(ratio)

    n = len(train_qrels)
    print(f"=== BM25 TRAIN ERROR BUCKETS ({n} queries, k1=1.5, b=0.75) ===")
    for name, count in buckets.items():
        print(f"  {name:<12}: {count:>3} ({100.0 * count / n:5.1f}%)")

    avg_hit = sum(hit_overlaps) / max(len(hit_overlaps), 1)
    avg_miss = sum(miss_overlaps) / max(len(miss_overlaps), 1)
    print(f"\nAvg query-doc token overlap | Top-10 hits: {avg_hit:.3f} | >100 misses: {avg_miss:.3f}")

    print_examples("TOTAL MISSES (>100)", misses, train_queries, corpus, train_qrels)
    print_examples("NEAR MISSES (Rank 11-100)", near_misses, train_queries, corpus, train_qrels)


if __name__ == "__main__":
    main()
