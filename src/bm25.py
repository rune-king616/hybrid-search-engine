from collections import Counter, defaultdict
import math
from typing import Dict, List, Tuple
import numpy as np

from src.base_retriever import BaseRetriever
from src.tokenizer import tokenize


class BM25Retriever(BaseRetriever):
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
        self.n_docs: int = len(self.doc_ids)

        doc_lens = np.zeros(self.n_docs, dtype=np.float32)
        raw_postings: Dict[str, Tuple[List[int], List[int]]] = defaultdict(
            lambda: ([], [])
        )

        for idx, doc_id in enumerate(self.doc_ids):
            text = f"{corpus[doc_id]['title']} {corpus[doc_id]['text']}"
            tokens = tokenize(text, use_stemming=self.use_stemming)
            doc_lens[idx] = len(tokens)
            for tok, tf in Counter(tokens).items():
                d_list, tf_list = raw_postings[tok]
                d_list.append(idx)
                tf_list.append(tf)

        self.avgdl: float = float(doc_lens.mean()) if self.n_docs > 0 else 1.0
        if self.avgdl == 0.0:
            self.avgdl = 1.0
        self.norm_len: np.ndarray = doc_lens / self.avgdl

        self.postings: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
        self.idf: Dict[str, float] = {}
        for tok, (d_list, tf_list) in raw_postings.items():
            df = len(d_list)
            self.postings[tok] = (
                np.array(d_list, dtype=np.int32),
                np.array(tf_list, dtype=np.float32),
            )
            self.idf[tok] = math.log((self.n_docs - df + 0.5) / (df + 0.5) + 1.0)

        self.doc_factor: np.ndarray = np.empty(0, dtype=np.float32)
        self.set_params(k1, b)

    def set_params(self, k1: float, b: float) -> None:
        self.k1 = k1
        self.b = b
        self.doc_factor = self.k1 * (1.0 - self.b + self.b * self.norm_len)

    def search(self, query: str, top_k: int = 100) -> Dict[str, float]:
        query_tokens = tokenize(query, use_stemming=self.use_stemming)
        scores = np.zeros(self.n_docs, dtype=np.float64)

        k1_plus_1 = self.k1 + 1.0
        for tok in query_tokens:
            posting = self.postings.get(tok)
            if posting is None:
                continue
            doc_idx, tf = posting
            denom = tf + self.doc_factor[doc_idx]
            scores[doc_idx] += self.idf[tok] * (tf * k1_plus_1) / denom

        k = min(top_k, self.n_docs)
        top_indices = np.argsort(scores)[::-1][:k]
        return {self.doc_ids[i]: float(scores[i]) for i in top_indices}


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
