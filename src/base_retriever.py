from abc import ABC, abstractmethod
from typing import Dict


class BaseRetriever(ABC):
    @abstractmethod
    def search(self, query: str, top_k: int = 100) -> Dict[str, float]:
        """Return up to top_k {doc_id: score} pairs sorted descending."""

    def batch_search(
        self, queries: Dict[str, str], top_k: int = 100
    ) -> Dict[str, Dict[str, float]]:
        return {
            qid: self.search(query_text, top_k=top_k)
            for qid, query_text in queries.items()
        }
