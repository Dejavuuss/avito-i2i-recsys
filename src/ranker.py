"""Обучение и инференс GBDT-ранжировщика (бленд LightGBM LambdaRank + Binary)."""

from dataclasses import dataclass
from typing import List, Tuple
import lightgbm as lgb
import numpy as np
import polars as pl


@dataclass
class BlendRanker:
    """Пара LightGBM-моделей (LambdaRank + Binary logloss) с весами смешивания."""

    rank_booster: lgb.Booster
    bin_booster: lgb.Booster
    rank_best_iter: int
    bin_best_iter: int
    rank_weight: float = 0.5


def _compute_group_sizes(df: pl.DataFrame, group_col: str = "req_idx") -> np.ndarray:
    """Считает размеры групп (число кандидатов на запрос) в порядке следования строк."""
    return (
        df.group_by(group_col, maintain_order=True)
        .len()
        .get_column("len")
        .to_numpy()
    )


def _rank_params(n_estimators: int, seed: int, n_jobs: int) -> dict:
    return dict(
        objective="lambdarank",
        metric="ndcg",
        lambdarank_truncation_level=20,
        n_estimators=n_estimators,
        learning_rate=0.03,
        num_leaves=63,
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


def _bin_params(n_estimators: int, seed: int, n_jobs: int) -> dict:
    return dict(
        objective="binary",
        metric="binary_logloss",
        n_estimators=n_estimators,
        learning_rate=0.03,
        num_leaves=63,
        min_child_samples=100,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.8,
        reg_alpha=2.0,
        reg_lambda=10.0,
        random_state=seed + 1,
        deterministic=True,
        force_row_wise=True,
        n_jobs=n_jobs,
        verbose=-1,
    )


def train_ranker(
    train_df: pl.DataFrame,
    val_df: pl.DataFrame,
    feature_cols: List[str],
    seed: int = 42,
    n_jobs: int = 8,
) -> Tuple[BlendRanker, List[Tuple[str, float]]]:
    """
    Обучает LightGBM LambdaRank и LightGBM Binary с early stopping на val_df.
    LambdaRank оптимизирует порядок в топе (NDCG@10), а Binary калибрует вероятность
    сообщения продавцу - их усреднение повышает устойчивость и качество ранжирования.
    """
    train_df = train_df.sort(["req_idx", "item_id"])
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

    print("  [1/2] Обучение LightGBM LambdaRank...")
    rank_model = lgb.LGBMRanker(**_rank_params(1200, seed, n_jobs))
    rank_model.fit(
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
    rank_best = int(rank_model.best_iteration_ or 150)

    print("  [2/2] Обучение LightGBM Binary (logloss)...")
    bin_model = lgb.LGBMClassifier(**_bin_params(1200, seed, n_jobs))
    bin_model.fit(
        X_train,
        y_train,
        eval_set=[(X_val, y_val)],
        callbacks=[
            lgb.early_stopping(stopping_rounds=60, verbose=True),
            lgb.log_evaluation(period=100),
        ],
    )
    bin_best = int(bin_model.best_iteration_ or 200)

    gains = rank_model.booster_.feature_importance(importance_type="gain")
    importance = sorted(zip(feature_cols, gains.tolist()), key=lambda x: -x[1])

    blend = BlendRanker(
        rank_booster=rank_model.booster_,
        bin_booster=bin_model.booster_,
        rank_best_iter=rank_best,
        bin_best_iter=bin_best,
        rank_weight=0.5,
    )
    return blend, importance


def refit_ranker_on_full(
    full_df: pl.DataFrame,
    feature_cols: List[str],
    rank_iters: int,
    bin_iters: int,
    rank_weight: float = 0.5,
    seed: int = 42,
    n_jobs: int = 8,
) -> BlendRanker:
    """Дообучает обе модели на полном наборе Train + Val перед финальным инференсом на Test."""
    full_df = full_df.sort(["req_idx", "item_id"])
    X_full = full_df.select(feature_cols).to_numpy().astype(np.float32, copy=False)
    y_full = full_df.get_column("label").to_numpy().astype(np.int32, copy=False)
    g_full = _compute_group_sizes(full_df, "req_idx")

    rank_model = lgb.LGBMRanker(**_rank_params(rank_iters, seed, n_jobs))
    rank_model.fit(X_full, y_full, group=g_full)

    bin_model = lgb.LGBMClassifier(**_bin_params(bin_iters, seed, n_jobs))
    bin_model.fit(X_full, y_full)

    return BlendRanker(
        rank_booster=rank_model.booster_,
        bin_booster=bin_model.booster_,
        rank_best_iter=rank_iters,
        bin_best_iter=bin_iters,
        rank_weight=rank_weight,
    )


def _predict_booster(
    booster: lgb.Booster,
    df: pl.DataFrame,
    feature_cols: List[str],
    batch_size: int = 1_000_000,
    raw_score: bool = False,
) -> np.ndarray:
    n = len(df)
    if n == 0:
        return np.empty(0, dtype=np.float32)
    scores = np.empty(n, dtype=np.float32)
    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        X_batch = df.slice(start, end - start).select(feature_cols).to_numpy().astype(np.float32, copy=False)
        scores[start:end] = booster.predict(X_batch, raw_score=raw_score).astype(np.float32, copy=False)
    return scores


def predict_scores(
    model: BlendRanker,
    df: pl.DataFrame,
    feature_cols: List[str],
    batch_size: int = 1_000_000,
    mode: str = "blend",
) -> np.ndarray:
    """Батчевый инференс скоров (поддерживает mode='rank', 'bin', 'blend')."""
    if len(df) == 0:
        return np.empty(0, dtype=np.float32)

    if mode == "rank":
        return _predict_booster(model.rank_booster, df, feature_cols, batch_size=batch_size)
    if mode == "bin":
        return _predict_booster(model.bin_booster, df, feature_cols, batch_size=batch_size, raw_score=True)

    # Смешиваем z-нормированные скоры внутри каждого запроса (инвариантно к масштабу моделей)
    s_rank = _predict_booster(model.rank_booster, df, feature_cols, batch_size=batch_size)
    s_bin = _predict_booster(model.bin_booster, df, feature_cols, batch_size=batch_size, raw_score=True)

    norm_df = (
        df.select("req_idx")
        .with_columns([
            pl.Series("_r", s_rank),
            pl.Series("_b", s_bin),
        ])
        .with_columns([
            ((pl.col("_r") - pl.col("_r").mean().over("req_idx")) / (pl.col("_r").std().over("req_idx") + 1e-6))
            .fill_nan(0.0)
            .alias("_rz"),
            ((pl.col("_b") - pl.col("_b").mean().over("req_idx")) / (pl.col("_b").std().over("req_idx") + 1e-6))
            .fill_nan(0.0)
            .alias("_bz"),
        ])
        .select(
            (pl.col("_rz") * model.rank_weight + pl.col("_bz") * (1.0 - model.rank_weight))
            .cast(pl.Float32)
            .alias("score")
        )
    )
    return norm_df.get_column("score").to_numpy()
