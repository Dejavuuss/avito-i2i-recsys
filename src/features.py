"""Генерация признаков для второй стадии (GBDT-ранжировщика) строго без ликов."""

from dataclasses import dataclass
from typing import List
import polars as pl

from .config import DAY_US, HOUR_US

# Фиксированный список фичей для модели (в одном и том же порядке на train/val/test)
FEATURE_COLS: List[str] = [
    # 1. Скоры и ранги со стадии кандидатогенерации
    "anchor_i2i_score",
    "anchor_i2i_rank",
    "anchor_intent_i2i_score",
    "user_i2i_score",
    "user_i2i_rank",
    "user_intent_i2i_score",
    "user_hist_score",
    "user_hist_rank",
    "pop_loc_rank",
    "pop_reg_rank",
    "rrf_score",
    "n_sources",
    # 2. История взаимодействий конкретного пользователя с кандидатом (user-item)
    "ui_views",
    "ui_views_6h",
    "ui_favs",
    "ui_last_age_hours",
    "ui_diff_anchor_hours",
    "ui_abs_diff_anchor_hours",
    # 3. Статистики популярности, конверсии и свежести кандидата (item)
    "item_views_6h",
    "item_views_24h",
    "item_views_7d",
    "item_views_all",
    "item_favs_7d",
    "item_favs_all",
    "item_msgs_6h",
    "item_msgs_24h",
    "item_msgs_7d",
    "item_msgs_all",
    "item_ctr_msg",
    "item_ctr_fav",
    "item_recency_hours",
    "item_age_hours",
    # 4. Контекст запроса, опорного объявления и пользователя
    "same_location",
    "user_loc_share",
    "anchor_age_hours",
    "anchor_views_all",
    "anchor_msgs_all",
    "item_to_anchor_views_ratio",
    "user_views_all",
    "user_views_24h",
    "user_favs_all",
    "user_msgs_all",
    "user_msg_rate",
    # 5. Тренды и относительные признаки внутри списка кандидатов одного запроса
    "item_views_trend",
    "rrf_score_rel",
    "user_i2i_score_rel",
    "anchor_i2i_score_rel",
    "user_intent_i2i_score_rel",
    "anchor_intent_i2i_score_rel",
    "item_msgs_7d_rel",
]


@dataclass
class FeatureStore:
    """Предрасчитанные таблицы признаков на момент cutoff_us (аналог продового Feature Store)."""

    item_stats: pl.DataFrame
    user_stats: pl.DataFrame
    ui_stats: pl.DataFrame
    user_loc_stats: pl.DataFrame
    cutoff_us: int


def build_feature_store(
    history_path: str,
    catalog_df: pl.DataFrame,
    target_users: pl.DataFrame,
    cutoff_us: int,
) -> FeatureStore:
    """
    Собирает агрегаты по history.parquet строго до cutoff_us (event_time_offset_us < cutoff_us).

    Параметры
    ---------
    history_path : str
        Путь к history.parquet.
    catalog_df : pl.DataFrame
        Каталог активных объявлений (item_id, location_id, ...).
    target_users : pl.DataFrame
        Уникальные user_id из запросов (чтобы не хранить в RAM user-item статистики лишних юзеров).
    cutoff_us : int
        Момент отсечения T в микросекундах.
    """
    hist = pl.scan_parquet(history_path).filter(pl.col("event_time_offset_us") < cutoff_us)

    t_6h = cutoff_us - 6 * HOUR_US
    t_24h = cutoff_us - DAY_US
    t_7d = cutoff_us - 7 * DAY_US

    # 1. Item-level статистики (для всех объявлений из истории)
    item_stats = (
        hist.group_by("item_id")
        .agg([
            ((pl.col("event_type") == "view") & (pl.col("event_time_offset_us") >= t_6h))
            .sum()
            .cast(pl.Float32)
            .alias("item_views_6h"),
            ((pl.col("event_type") == "view") & (pl.col("event_time_offset_us") >= t_24h))
            .sum()
            .cast(pl.Float32)
            .alias("item_views_24h"),
            ((pl.col("event_type") == "view") & (pl.col("event_time_offset_us") >= t_7d))
            .sum()
            .cast(pl.Float32)
            .alias("item_views_7d"),
            (pl.col("event_type") == "view").sum().cast(pl.Float32).alias("item_views_all"),
            ((pl.col("event_type") == "favorite") & (pl.col("event_time_offset_us") >= t_7d))
            .sum()
            .cast(pl.Float32)
            .alias("item_favs_7d"),
            (pl.col("event_type") == "favorite").sum().cast(pl.Float32).alias("item_favs_all"),
            ((pl.col("event_type") == "first_text_message") & (pl.col("event_time_offset_us") >= t_6h))
            .sum()
            .cast(pl.Float32)
            .alias("item_msgs_6h"),
            ((pl.col("event_type") == "first_text_message") & (pl.col("event_time_offset_us") >= t_24h))
            .sum()
            .cast(pl.Float32)
            .alias("item_msgs_24h"),
            ((pl.col("event_type") == "first_text_message") & (pl.col("event_time_offset_us") >= t_7d))
            .sum()
            .cast(pl.Float32)
            .alias("item_msgs_7d"),
            (pl.col("event_type") == "first_text_message").sum().cast(pl.Float32).alias("item_msgs_all"),
            pl.col("event_time_offset_us").max().alias("_item_last_us"),
            pl.col("event_time_offset_us").min().alias("_item_first_us"),
        ])
        .with_columns([
            ((pl.col("item_msgs_all") + 1.0) / (pl.col("item_views_all") + 20.0))
            .cast(pl.Float32)
            .alias("item_ctr_msg"),
            ((pl.col("item_favs_all") + 1.0) / (pl.col("item_views_all") + 20.0))
            .cast(pl.Float32)
            .alias("item_ctr_fav"),
            ((pl.lit(cutoff_us) - pl.col("_item_last_us")).cast(pl.Float32) / float(HOUR_US))
            .alias("item_recency_hours"),
            ((pl.lit(cutoff_us) - pl.col("_item_first_us")).cast(pl.Float32) / float(HOUR_US))
            .alias("item_age_hours"),
        ])
        .drop(["_item_last_us", "_item_first_us"])
        .collect()
    )

    # Присоединяем location_id из каталога
    item_stats = (
        catalog_df.select(["item_id", "location_id"])
        .rename({"location_id": "item_location_id"})
        .join(item_stats, on="item_id", how="left")
    )

    # 2. User-level и User-Item статистики только для пользователей из запросов
    user_hist = hist.join(target_users.lazy(), on="user_id", how="semi")

    user_stats = (
        user_hist.group_by("user_id")
        .agg([
            (pl.col("event_type") == "view").sum().cast(pl.Float32).alias("user_views_all"),
            ((pl.col("event_type") == "view") & (pl.col("event_time_offset_us") >= t_24h))
            .sum()
            .cast(pl.Float32)
            .alias("user_views_24h"),
            (pl.col("event_type") == "favorite").sum().cast(pl.Float32).alias("user_favs_all"),
            (pl.col("event_type") == "first_text_message").sum().cast(pl.Float32).alias("user_msgs_all"),
        ])
        .with_columns(
            ((pl.col("user_msgs_all") + 0.5) / (pl.col("user_views_all") + 10.0))
            .cast(pl.Float32)
            .alias("user_msg_rate")
        )
        .collect()
    )

    ui_stats = (
        user_hist.group_by(["user_id", "item_id"])
        .agg([
            (pl.col("event_type") == "view").sum().cast(pl.Float32).alias("ui_views"),
            ((pl.col("event_type") == "view") & (pl.col("event_time_offset_us") >= t_6h))
            .sum()
            .cast(pl.Float32)
            .alias("ui_views_6h"),
            (pl.col("event_type") == "favorite").sum().cast(pl.Float32).alias("ui_favs"),
            pl.col("event_time_offset_us").max().alias("_ui_last_us"),
        ])
        .collect()
    )

    # Доля просмотров пользователя в конкретной локации (географический профиль покупателя)
    user_loc_stats = (
        user_hist.group_by(["user_id", "location_id"])
        .agg(pl.len().cast(pl.Float32).alias("_uloc_cnt"))
        .with_columns(
            (pl.col("_uloc_cnt") / (pl.col("_uloc_cnt").sum().over("user_id") + 1e-6))
            .cast(pl.Float32)
            .alias("user_loc_share")
        )
        .select([
            "user_id",
            pl.col("location_id").alias("item_location_id"),
            "user_loc_share",
        ])
        .collect()
    )

    return FeatureStore(
        item_stats=item_stats,
        user_stats=user_stats,
        ui_stats=ui_stats,
        user_loc_stats=user_loc_stats,
        cutoff_us=cutoff_us,
    )


def build_feature_table(
    candidates_df: pl.DataFrame,
    requests_df: pl.DataFrame,
    store: FeatureStore,
) -> pl.DataFrame:
    """
    Собирает финальную таблицу признаков для пар (req_idx, item_id).

    candidates_df должен содержать:
      req_idx, item_id, anchor_i2i_score, anchor_i2i_rank, user_i2i_score, user_i2i_rank,
      user_hist_score, user_hist_rank, pop_loc_rank, pop_reg_rank, rrf_score, n_sources
    """
    req_cols = requests_df.select([
        "req_idx",
        "user_id",
        "anchor_item_id",
        "anchor_view_offset_us",
        "anchor_location_id",
    ])

    anchor_stats = store.item_stats.select([
        pl.col("item_id").alias("anchor_item_id"),
        pl.col("item_views_all").alias("anchor_views_all"),
        pl.col("item_msgs_all").alias("anchor_msgs_all"),
    ])

    df = (
        candidates_df
        .join(req_cols, on="req_idx", how="inner")
        .join(store.item_stats, on="item_id", how="left")
        .join(anchor_stats, on="anchor_item_id", how="left")
        .join(store.user_stats, on="user_id", how="left")
        .join(store.ui_stats, on=["user_id", "item_id"], how="left")
        .join(store.user_loc_stats, on=["user_id", "item_location_id"], how="left")
    )

    cutoff_us = store.cutoff_us
    df = df.with_columns([
        (pl.col("item_location_id") == pl.col("anchor_location_id"))
        .fill_null(False)
        .cast(pl.Float32)
        .alias("same_location"),
        pl.col("user_loc_share").fill_null(0.0),
        ((pl.lit(cutoff_us) - pl.col("anchor_view_offset_us")).cast(pl.Float32) / float(HOUR_US))
        .alias("anchor_age_hours"),
        pl.col("ui_views").fill_null(0.0),
        pl.col("ui_views_6h").fill_null(0.0),
        pl.col("ui_favs").fill_null(0.0),
        # Если пользователь не взаимодействовал с кандидатом, ставим -1.0 (GBDT хорошо разделяет)
        pl.when(pl.col("_ui_last_us").is_not_null())
        .then((pl.lit(cutoff_us) - pl.col("_ui_last_us")).cast(pl.Float32) / float(HOUR_US))
        .otherwise(-1.0)
        .alias("ui_last_age_hours"),
        pl.when(pl.col("_ui_last_us").is_not_null())
        .then((pl.col("anchor_view_offset_us") - pl.col("_ui_last_us")).cast(pl.Float32) / float(HOUR_US))
        .otherwise(-999.0)
        .alias("ui_diff_anchor_hours"),
        pl.when(pl.col("_ui_last_us").is_not_null())
        .then((pl.col("anchor_view_offset_us") - pl.col("_ui_last_us")).abs().cast(pl.Float32) / float(HOUR_US))
        .otherwise(999.0)
        .alias("ui_abs_diff_anchor_hours"),
        # Заполняем пропуски для холодных объявлений/пользователей нулями
        pl.col("item_views_6h").fill_null(0.0),
        pl.col("item_views_24h").fill_null(0.0),
        pl.col("item_views_7d").fill_null(0.0),
        pl.col("item_views_all").fill_null(0.0),
        pl.col("item_favs_7d").fill_null(0.0),
        pl.col("item_favs_all").fill_null(0.0),
        pl.col("item_msgs_6h").fill_null(0.0),
        pl.col("item_msgs_24h").fill_null(0.0),
        pl.col("item_msgs_7d").fill_null(0.0),
        pl.col("item_msgs_all").fill_null(0.0),
        pl.col("item_ctr_msg").fill_null(0.05),
        pl.col("item_ctr_fav").fill_null(0.05),
        pl.col("item_recency_hours").fill_null(999.0),
        pl.col("item_age_hours").fill_null(999.0),
        pl.col("anchor_views_all").fill_null(0.0),
        pl.col("anchor_msgs_all").fill_null(0.0),
        pl.col("user_views_all").fill_null(0.0),
        pl.col("user_views_24h").fill_null(0.0),
        pl.col("user_favs_all").fill_null(0.0),
        pl.col("user_msgs_all").fill_null(0.0),
        pl.col("user_msg_rate").fill_null(0.05),
    ]).with_columns([
        ((pl.col("item_views_all") + 1.0) / (pl.col("anchor_views_all") + 1.0))
        .cast(pl.Float32)
        .alias("item_to_anchor_views_ratio"),
        # Тренд просмотров: насколько активно объявление смотрят последние 24ч относительно средней за 7д
        ((pl.col("item_views_24h") + 1.0) / (pl.col("item_views_7d") / 7.0 + 1.0))
        .cast(pl.Float32)
        .alias("item_views_trend"),
        # Относительные скоры внутри одного запроса (помогают ранжировщику сравнивать кандидатов между собой)
        (pl.col("rrf_score") / (pl.col("rrf_score").max().over("req_idx") + 1e-6))
        .cast(pl.Float32)
        .alias("rrf_score_rel"),
        (pl.col("user_i2i_score") / (pl.col("user_i2i_score").max().over("req_idx") + 1e-6))
        .cast(pl.Float32)
        .alias("user_i2i_score_rel"),
        (pl.col("anchor_i2i_score") / (pl.col("anchor_i2i_score").max().over("req_idx") + 1e-6))
        .cast(pl.Float32)
        .alias("anchor_i2i_score_rel"),
        (pl.col("user_intent_i2i_score") / (pl.col("user_intent_i2i_score").max().over("req_idx") + 1e-6))
        .cast(pl.Float32)
        .alias("user_intent_i2i_score_rel"),
        (pl.col("anchor_intent_i2i_score") / (pl.col("anchor_intent_i2i_score").max().over("req_idx") + 1e-6))
        .cast(pl.Float32)
        .alias("anchor_intent_i2i_score_rel"),
        (pl.col("item_msgs_7d") / (pl.col("item_msgs_7d").max().over("req_idx") + 1.0))
        .cast(pl.Float32)
        .alias("item_msgs_7d_rel"),
    ]).drop(["_ui_last_us", "item_location_id", "anchor_location_id", "anchor_view_offset_us"])

    return df
