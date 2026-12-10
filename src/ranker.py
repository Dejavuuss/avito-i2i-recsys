"""Обучение и инференс GBDT-ранжировщика (LightGBM LambdaRank)."""

from typing import List, Tuple, Union
import lightgbm as lgb
import numpy as np
import polars as pl


def _compute_group_sizes(df: pl.DataFrame, group_col: str = "req_idx") -> np.ndarray:
    """Считает размеры групп (число кандидатов на запрос) в порядке следования строк."""
    # df должен быть отсортирован по group_col
    counts = (
        df.group_by(group_col, maintain_order=True)
        .len()
        .get_column("len")
        .to_numpy()
    )
    return counts


def train_ranker(
    train_df: pl.DataFrame,
    val_df: pl.DataFrame,
    feature_cols: List[str],
    seed: int = 42,
    n_jobs: int = 8,
) -> Tuple[lgb.LGBMRanker, List[Tuple[str, float]]]:
    """
    Обучает LightGBM LambdaRank (оптимизирует NDCG@10 напрямую).

    Важно: train_df и val_df должны быть отсортированы по req_idx,
    чтобы кандидаты одного запроса шли подряд.
    """
    train_df = train_df.sort(["req_idx", "item_id"])
    val_df = val_df.sort(["req_idx", "item_id"])

    # Для early stopping оцениваем валидацию только на запросах с >=1 позитивом среди кандидатов,
    # чтобы запросы без позитивов (где LightGBM считает ndcg=1.0) не зашумляли остановку.
    val_pos_reqs = (
        val_df.group_by("req_idx")
        .agg(pl.col("label").sum().alias("_pos"))
        .filter(pl.col("_pos") > 0)
        .select("req_idx")
    )
    val_eval_df = val_df.join(val_pos_reqs, on="req_idx", how="semi").sort(["req_idx", "item_id"])

    X_train = train_df.select(feature_cols).to_numpy().astype(np.float32, copy=False)
    y_train = train_df.get_column("label").to_numpy().astype(np.int32, copy=False)
    g_train = _compute_group_sizes(train_df, "req_idx")

    X_val = val_eval_df.select(feature_cols).to_numpy().astype(np.float32, copy=False)
    y_val = val_eval_df.get_column("label").to_numpy().astype(np.int32, copy=False)
    g_val = _compute_group_sizes(val_eval_df, "req_idx")

    model = lgb.LGBMRanker(
        objective="lambdarank",
        metric="ndcg",
        lambdarank_truncation_level=20,
        n_estimators=1200,
        learning_rate=0.03,
        num_leaves=31,
        min_child_samples=100,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.8,
        reg_alpha=2.0,
        reg_lambda=10.0,
        random_state=seed,
        deterministic=True,
        force_row_wise=True,
        n_jobs=n_jobs,
        verbose=-1,
    )

    model.fit(
        X_train,
        y_train,
        group=g_train,
        eval_set=[(X_val, y_val)],
        eval_group=[g_val],
        eval_at=[10],
        callbacks=[
            lgb.early_stopping(stopping_rounds=60, verbose=True),
            lgb.log_evaluation(period=100),
        ],
    )

    # Важность фичей (gain) для анализа и README
    gains = model.booster_.feature_importance(importance_type="gain")
    importance = sorted(
        zip(feature_cols, gains.tolist()),
        key=lambda x: -x[1],
    )
    return model, importance


def predict_scores(
    model: Union[lgb.LGBMRanker, lgb.Booster],
    df: pl.DataFrame,
    feature_cols: List[str],
    batch_size: int = 1_000_000,
) -> np.ndarray:
    """Батчевый инференс скоров (бережет RAM на больших таблицах кандидатов)."""
    n = len(df)
    if n == 0:
        return np.empty(0, dtype=np.float32)

    booster = model.booster_ if hasattr(model, "booster_") else model
    scores = np.empty(n, dtype=np.float32)
    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        X_batch = df.slice(start, end - start).select(feature_cols).to_numpy().astype(np.float32, copy=False)
        scores[start:end] = booster.predict(X_batch).astype(np.float32, copy=False)
    return scores
