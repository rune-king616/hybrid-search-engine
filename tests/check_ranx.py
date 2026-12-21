from ranx import Qrels, Run, evaluate
from src.metrics import recall_at_k, mrr_at_k, ndcg_at_k

qrels_dict = {
    "q1": {"d1": 1, "d2": 1, "d9": 1},
    "q2": {"d4": 1},
    "q3": {"d1": 1, "d5": 1},
}

run_dict = {
    "q1": {"d3": 0.9, "d1": 0.8, "d7": 0.7, "d2": 0.6, "d5": 0.5},
    "q2": {"d4": 0.9, "d2": 0.4},
    "q3": {"d2": 0.8, "d3": 0.5, "d6": 0.2},
}

ranx_scores = evaluate(Qrels(qrels_dict), Run(run_dict), ["recall@5", "mrr@5", "ndcg@5"])
print("ranx:", ranx_scores)
total_recall = 0
total_mrr = 0
total_ndcg = 0

for qid in qrels_dict:
    ranked = list(run_dict[qid].keys())
    relevant = list(qrels_dict[qid].keys())

    total_recall += recall_at_k(ranked, relevant, 5)
    total_mrr += mrr_at_k(ranked, relevant, 5)
    total_ndcg += ndcg_at_k(ranked, relevant, 5)

n = len(qrels_dict)
print("mine:", {
    "recall@5": total_recall / n,
    "mrr@5": total_mrr / n,
    "ndcg@5": total_ndcg / n,
})
