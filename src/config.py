"""Конфигурация пайплайна: временные окна, параметры кандидатогенерации и модели."""

from dataclasses import dataclass

# Базовые единицы времени в микросекундах (event_time_offset_us)
HOUR_US = 3600 * 1_000_000
DAY_US = 24 * HOUR_US


@dataclass(frozen=True)
class PipelineConfig:
    # Временные отсечки для обучения и валидации (строго без ликов):
    # - Train: история до -48ч, запросы из [-54ч, -48ч), таргет из [-48ч, -24ч)
    # - Val:   история до -24ч, запросы из [-30ч, -24ч), таргет из [-24ч, 0)
    # - Test:  история до 0,    запросы из requests*.parquet
    train_cutoff_us: int = -48 * HOUR_US
    val_cutoff_us: int = -24 * HOUR_US
    test_cutoff_us: int = 0

    anchor_window_us: int = 6 * HOUR_US
    target_window_us: int = 24 * HOUR_US

    # Веса событий для матрицы со-встречаемости (i2i)
    weight_view: float = 1.0
    weight_favorite: float = 3.0
    weight_message: float = 5.0

    # Затухание по времени (в днях) для co-occurrence и недавнего профиля пользователя
    decay_cooc_days: float = 10.0
    decay_recent_days: float = 2.0

    # Сколько кандидатов брать из каждого источника и сколько оставлять на ранжирование
    top_user_hist: int = 40
    top_anchor_i2i: int = 80
    top_user_i2i: int = 80
    top_pop_loc: int = 40
    top_pop_reg: int = 30
    max_candidates: int = 100  # число кандидатов на запрос, передаваемых в ранжировщик

    # Финальное число рекомендаций в ответе
    top_k_output: int = 10

    # Воспроизводимость
    random_seed: int = 42
    n_jobs: int = 8
