def recall_at_k(ranked_ids, relevant_ids, k):
    top_k = ranked_ids[:k]
    relevant_set = set(relevant_ids)

    found = 0
    for doc in top_k:
        if doc in relevant_set:
            found = found + 1

    return found / len(relevant_ids)
def mrr_at_k(ranked_ids, relevant_ids, k):
    relevant_set = set(relevant_ids)
    for position, doc in enumerate(ranked_ids[:k], start=1):
         if doc in relevant_set:
          return 1 / position

    return 0
import math


def ndcg_at_k(ranked_ids, relevant_ids, k):
    relevant_set = set(relevant_ids)

    dcg = 0
    for position, doc in enumerate(ranked_ids[:k], start=1):
        if doc in relevant_set:
            dcg += 1 / math.log2(position + 1)

    ideal_count = min(len(relevant_ids), k)
    idcg = 0
    for position in range(1, ideal_count + 1):
        idcg += 1 / math.log2(position + 1)

    return dcg / idcg


ranked = ["d3", "d1", "d7", "d2", "d5"]
relevant = ["d1", "d2", "d9"]
print(recall_at_k(ranked, relevant, 5))  # should print 0.666...
print(recall_at_k(ranked, relevant, 3))  # should print 0.333...
print(mrr_at_k(ranked, relevant, 5))  # should print 0.5
print(mrr_at_k(ranked, relevant, 1))  # should print 0
print(mrr_at_k(["d1", "d2"], relevant, 5))  # should print 1.
print(ndcg_at_k(ranked, relevant, 5))                # about 0.498
print(ndcg_at_k(ranked, relevant, 3))                # about 0.296
print(ndcg_at_k(["d1", "d2", "d9"], relevant, 5))    # 1.00