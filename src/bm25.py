from typing import Dict, List
import numpy as np
from rank_bm25 import BM25Okapi

from src.tokenizer import tokenize


class BM25Retriever:
    def __init__(
        self,
        corpus: Dict[str, Dict[str, str]],
        k1: float = 1.5,
        b: float = 0.75,
        use_stemming: bool = True,
    ) -> None:
        self.k1 = k1
        self.b = b
        self.use_stemming = use_stemming

        self.doc_ids: List[str] = list(corpus.keys())
        tokenized_docs: List[List[str]] = [
            tokenize(
                f"{corpus[doc_id]['title']} {corpus[doc_id]['text']}",
                use_stemming=self.use_stemming,
            )
            for doc_id in self.doc_ids
        ]
        self.bm25 = BM25Okapi(tokenized_docs, k1=self.k1, b=self.b)

    def search(self, query: str, top_k: int = 100) -> Dict[str, float]:
        query_tokens = tokenize(query, use_stemming=self.use_stemming)
        scores = self.bm25.get_scores(query_tokens)

        top_indices = np.argsort(scores)[::-1][:top_k]
        return {self.doc_ids[i]: float(scores[i]) for i in top_indices}

    def batch_search(
        self, queries: Dict[str, str], top_k: int = 100
    ) -> Dict[str, Dict[str, float]]:
        return {
            qid: self.search(query_text, top_k=top_k)
            for qid, query_text in queries.items()
        }


if __name__ == "__main__":
    from src.data_loader import load_beir_dataset

    corpus, queries, qrels = load_beir_dataset("scifact", split="test")
    retriever = BM25Retriever(corpus)

    sample_qid = next(iter(queries))
    sample_query = queries[sample_qid]
    results = retriever.search(sample_query, top_k=5)

    print(f"Query [{sample_qid}]: {sample_query}")
    print(f"Ground-truth relevant doc IDs: {list(qrels[sample_qid].keys())}\n")
    print("Top-5 BM25 results:")
    for rank, (doc_id, score) in enumerate(results.items(), start=1):
        marker = " <-- RELEVANT" if doc_id in qrels[sample_qid] else ""
        title = corpus[doc_id]["title"]
        print(f"  {rank}. [{doc_id}] score={score:.4f} | {title}{marker}")
