"""Метрики качества рекомендаций: NDCG@k и Recall@k строго по формулам задания."""

import math
from typing import Dict, Iterable, Sequence, Set


def _dcg_at_k(relevances: Sequence[int], k: int) -> float:
    score = 0.0
    for idx, rel in enumerate(relevances[:k], start=1):
        if rel:
            score += rel / math.log2(idx + 1)
    return score


def _idcg_at_k(n_relevant: int, k: int) -> float:
    limit = min(k, n_relevant)
    return sum(1.0 / math.log2(idx + 1) for idx in range(1, limit + 1))


def evaluate_predictions(
    ground_truth: Dict[int, Set[int]],
    predictions: Dict[int, Sequence[int]],
    ndcg_k: int = 10,
    recall_k: int = 100,
) -> Dict[str, float]:
    """
    Считает средние NDCG@ndcg_k и Recall@recall_k по запросам из ground_truth.

    Параметры
    ---------
    ground_truth : dict[req_id -> set[item_id]]
        Множество релевантных объявлений R_q (с |R_q| > 0) для каждого запроса.
    predictions : dict[req_id -> list[item_id]]
        Упорядоченный список предсказанных (или сгенерированных) item_id.
    """
    ndcg_sum = 0.0
    recall_sum = 0.0
    n_queries = 0

    for req_id, relevant in ground_truth.items():
        if not relevant:
            continue
        n_queries += 1
        preds = predictions.get(req_id, ())

        # На всякий случай дедуплицируем с сохранением порядка
        seen = set()
        unique_preds = []
        for item_id in preds:
            if item_id not in seen:
                seen.add(item_id)
                unique_preds.append(item_id)

        rels_ndcg = [1 if it in relevant else 0 for it in unique_preds[:ndcg_k]]
        dcg = _dcg_at_k(rels_ndcg, ndcg_k)
        idcg = _idcg_at_k(len(relevant), ndcg_k)
        ndcg_sum += dcg / idcg if idcg > 0 else 0.0

        hits_recall = sum(1 for it in unique_preds[:recall_k] if it in relevant)
        recall_sum += hits_recall / len(relevant)

    if n_queries == 0:
        return {f"ndcg@{ndcg_k}": 0.0, f"recall@{recall_k}": 0.0, "n_queries": 0}

    return {
        f"ndcg@{ndcg_k}": ndcg_sum / n_queries,
        f"recall@{recall_k}": recall_sum / n_queries,
        "n_queries": n_queries,
    }
