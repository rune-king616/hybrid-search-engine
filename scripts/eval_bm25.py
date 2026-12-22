import json
import os
import time

from src.bm25 import BM25Retriever
from src.data_loader import load_beir_dataset
from src.metrics import evaluate_run


def main() -> None:
    corpus, train_queries, train_qrels = load_beir_dataset("scifact", split="train")
    _, test_queries, test_qrels = load_beir_dataset("scifact", split="test")
    assert set(train_queries).isdisjoint(test_queries), "Leakage detected"

    print(f"Indexing {len(corpus)} documents once...")
    t0 = time.time()
    retriever = BM25Retriever(corpus, k1=1.5, b=0.75, use_stemming=True)
    print(f"Index built in {time.time() - t0:.2f}s\n")

    # 1. Grid search (k1, b) strictly on train split
    k1_values = [0.9, 1.2, 1.5, 2.0]
    b_values = [0.3, 0.5, 0.75]

    grid_results = []
    best_params = None
    best_train_metrics = None
    best_ndcg = -1.0

    print(f"=== TRAIN GRID SEARCH ({len(train_queries)} queries) ===")
    for k1 in k1_values:
        for b in b_values:
            retriever.k1 = k1
            retriever.b = b
            retriever.bm25.k1 = k1
            retriever.bm25.b = b

            train_run = retriever.batch_search(train_queries, top_k=100)
            metrics = evaluate_run(train_run, train_qrels)

            grid_results.append({"k1": k1, "b": b, "train": metrics})
            print(
                f"k1={k1:<3} b={b:<4} | "
                f"nDCG@10={metrics['nDCG@10']:.4f} | "
                f"MRR@10={metrics['MRR@10']:.4f} | "
                f"R@10={metrics['Recall@10']:.4f} | "
                f"R@100={metrics['Recall@100']:.4f}"
            )

            if metrics["nDCG@10"] > best_ndcg:
                best_ndcg = metrics["nDCG@10"]
                best_params = {"k1": k1, "b": b}
                best_train_metrics = metrics

    assert best_params is not None

    # 2. Evaluate default (1.5, 0.75) vs train-tuned winner on unseen test split
    retriever.k1 = 1.5
    retriever.b = 0.75
    retriever.bm25.k1 = 1.5
    retriever.bm25.b = 0.75
    default_test_metrics = evaluate_run(
        retriever.batch_search(test_queries, top_k=100), test_qrels
    )

    retriever.k1 = best_params["k1"]
    retriever.b = best_params["b"]
    retriever.bm25.k1 = best_params["k1"]
    retriever.bm25.b = best_params["b"]
    tuned_test_metrics = evaluate_run(
        retriever.batch_search(test_queries, top_k=100), test_qrels
    )

    print(f"\n=== TEST RESULTS ({len(test_queries)} unseen queries) ===")
    print(
        f"Default (k1=1.5, b=0.75) | "
        f"nDCG@10={default_test_metrics['nDCG@10']:.4f} | "
        f"MRR@10={default_test_metrics['MRR@10']:.4f} | "
        f"R@10={default_test_metrics['Recall@10']:.4f} | "
        f"R@100={default_test_metrics['Recall@100']:.4f}"
    )
    print(
        f"Tuned   (k1={best_params['k1']}, b={best_params['b']}) | "
        f"nDCG@10={tuned_test_metrics['nDCG@10']:.4f} | "
        f"MRR@10={tuned_test_metrics['MRR@10']:.4f} | "
        f"R@10={tuned_test_metrics['Recall@10']:.4f} | "
        f"R@100={tuned_test_metrics['Recall@100']:.4f}"
    )

    # 3. Save results to disk for comparison against dense and hybrid stages
    os.makedirs("results", exist_ok=True)
    output = {
        "dataset": "scifact",
        "model": "BM25Okapi",
        "use_stemming": True,
        "best_params": best_params,
        "best_train": best_train_metrics,
        "default_test": default_test_metrics,
        "tuned_test": tuned_test_metrics,
        "grid_results": grid_results,
    }
    out_path = os.path.join("results", "bm25_scifact.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2)
    print(f"\nSaved results to {out_path}")


if __name__ == "__main__":
    main()

