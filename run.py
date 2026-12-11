"""Единая точка входа для обучения, валидации и генерации предсказаний i2i-рексистемы.

Примеры запуска:
    python run.py --data-dir data --output-dir output
    python run.py --data-dir data --output-dir output --skip-extra
"""

import argparse
import os
import time
from typing import Dict, List, Set, Tuple

import lightgbm as lgb
import numpy as np
import polars as pl

from src.candidates import iter_candidate_batches, prepare_prev_messages
from src.config import PipelineConfig
from src.features import FEATURE_COLS, build_feature_store, build_feature_table
from src.metrics import evaluate_predictions
from src.ranker import BlendRanker, predict_scores, refit_ranker_on_full, train_ranker


def build_offline_split(
    history_path: str,
    catalog_df: pl.DataFrame,
    cutoff_us: int,
    cfg: PipelineConfig,
) -> Tuple[pl.DataFrame, Dict[int, Set[int]]]:
    """
    Формирует временной срез (train или val) строго аналогично тестовой постановке:
    - запросы (anchors): просмотры в окне [cutoff_us - 6h, cutoff_us) по активным объявлениям;
    - таргет R_q: первые сообщения продавцу в окне [cutoff_us, cutoff_us + 24h)
      по активным объявлениям той же (microcat_id, region_id), != anchor_item_id,
      по которым пользователь ранее не писал до cutoff_us.
    Оставляются только запросы с |R_q| > 0 (именно на них определены NDCG@10 и Recall@100).
    """
    hist = pl.scan_parquet(history_path)
    target_end = cutoff_us + cfg.target_window_us
    anchor_start = cutoff_us - cfg.anchor_window_us

    targets_raw = (
        hist.filter(
            (pl.col("event_type") == "first_text_message")
            & (pl.col("event_time_offset_us") >= cutoff_us)
            & (pl.col("event_time_offset_us") < target_end)
        )
        .select(["user_id", "item_id"])
        .unique()
        .join(catalog_df.lazy(), on="item_id", how="inner")
        .collect()
    )

    prev_msgs = (
        hist.filter(
            (pl.col("event_type") == "first_text_message")
            & (pl.col("event_time_offset_us") < cutoff_us)
        )
        .select(["user_id", "item_id"])
        .unique()
        .collect()
    )

    targets = targets_raw.join(prev_msgs, on=["user_id", "item_id"], how="anti")
    target_users = targets.select("user_id").unique()

    anchors_all = (
        hist.filter(
            (pl.col("event_type") == "view")
            & (pl.col("event_time_offset_us") >= anchor_start)
            & (pl.col("event_time_offset_us") < cutoff_us)
        )
        .join(target_users.lazy(), on="user_id", how="semi")
        .group_by(["user_id", "item_id"])
        .agg(pl.col("event_time_offset_us").max().alias("anchor_view_offset_us"))
        .rename({"item_id": "anchor_item_id"})
        .join(
            catalog_df.lazy().rename({
                "item_id": "anchor_item_id",
                "location_id": "anchor_location_id",
            }),
            on="anchor_item_id",
            how="inner",
        )
        .collect()
    )

    gt_pairs = (
        anchors_all.join(
            targets.select(["user_id", "item_id", "microcat_id", "region_id"]),
            on=["user_id", "microcat_id", "region_id"],
            how="inner",
        )
        .filter(pl.col("item_id") != pl.col("anchor_item_id"))
        .select(["user_id", "anchor_item_id", "item_id"])
    )

    requests_df = (
        anchors_all.join(
            gt_pairs.select(["user_id", "anchor_item_id"]).unique(),
            on=["user_id", "anchor_item_id"],
            how="semi",
        )
        .sort(["user_id", "anchor_item_id"])
        .with_row_index("req_idx")
    )

    gt_joined = requests_df.select(["req_idx", "user_id", "anchor_item_id"]).join(
        gt_pairs, on=["user_id", "anchor_item_id"], how="inner"
    )
    gt_dict: Dict[int, Set[int]] = {}
    for r_idx, it in zip(gt_joined["req_idx"].to_list(), gt_joined["item_id"].to_list()):
        gt_dict.setdefault(int(r_idx), set()).add(int(it))

    return requests_df, gt_dict


def prepare_dataset_for_split(
    name: str,
    history_path: str,
    catalog_df: pl.DataFrame,
    requests_df: pl.DataFrame,
    gt_dict: Dict[int, Set[int]],
    cutoff_us: int,
    cfg: PipelineConfig,
) -> pl.DataFrame:
    """Генерирует кандидатов, собирает признаки и размечает таргет (label) для train/val."""
    t0 = time.time()
    req_users = requests_df.select("user_id").unique()
    prev_msg_set = prepare_prev_messages(history_path, req_users, cutoff_us)

    cand_batches = list(
        iter_candidate_batches(
            history_path=history_path,
            catalog_df=catalog_df,
            requests_df=requests_df,
            prev_msg_set=prev_msg_set,
            cutoff_us=cutoff_us,
            cfg=cfg,
            batch_requests_limit=100_000,
        )
    )
    cands_df = pl.concat(cand_batches, rechunk=True)
    print(f"[{name}] Кандидаты: {len(cands_df):,} строк на {len(requests_df):,} запросов за {time.time() - t0:.1f}с")

    # Замеряем Recall@100 и базовый NDCG@10 до ранжировщика (по rrf_score)
    rrf_preds: Dict[int, List[int]] = {}
    for r_idx, it in zip(cands_df["req_idx"].to_list(), cands_df["item_id"].to_list()):
        rrf_preds.setdefault(int(r_idx), []).append(int(it))
    base_metrics = evaluate_predictions(gt_dict, rrf_preds, ndcg_k=cfg.top_k_output, recall_k=100)
    print(
        f"[{name}] Стадия 1 (RRF baseline): "
        f"Recall@100={base_metrics['recall@100']:.4f}, "
        f"NDCG@{cfg.top_k_output}={base_metrics[f'ndcg@{cfg.top_k_output}']:.4f}"
    )

    t1 = time.time()
    store = build_feature_store(history_path, catalog_df, req_users, cutoff_us)
    feat_df = build_feature_table(cands_df, requests_df, store)

    # Разметка бинарного таргета (1 если кандидат входит в R_q)
    gt_req_ids = []
    gt_item_ids = []
    for r_idx, items in gt_dict.items():
        for it in items:
            gt_req_ids.append(r_idx)
            gt_item_ids.append(it)
    gt_table = pl.DataFrame(
        {
            "req_idx": np.asarray(gt_req_ids, dtype=np.uint32),
            "item_id": np.asarray(gt_item_ids, dtype=np.int32),
            "label": np.ones(len(gt_req_ids), dtype=np.int32),
        }
    )
    feat_df = (
        feat_df.join(gt_table, on=["req_idx", "item_id"], how="left")
        .with_columns(pl.col("label").fill_null(0))
    )
    print(
        f"[{name}] Фичи собраны за {time.time() - t1:.1f}с "
        f"(позитивов: {int(feat_df['label'].sum()):,})"
    )
    return feat_df


def score_and_extract_top_k(
    model: BlendRanker,
    feat_df: pl.DataFrame,
    top_k: int = 10,
    mode: str = "blend",
) -> Dict[int, List[int]]:
    """Предсказывает скоры и возвращает top_k item_id для каждого req_idx (детерминированно)."""
    scores = predict_scores(model, feat_df, FEATURE_COLS, mode=mode)
    scored = (
        feat_df.select(["req_idx", "item_id"])
        .with_columns(pl.Series("score", scores))
        .sort(["req_idx", "score", "item_id"], descending=[False, True, False])
        .group_by("req_idx", maintain_order=True)
        .agg(pl.col("item_id").head(top_k))
    )
    return dict(zip(scored["req_idx"].to_list(), scored["item_id"].to_list()))


def write_submission(
    requests_raw: pl.DataFrame,
    preds_by_req_id: Dict[str, List[int]],
    output_path: str,
) -> None:
    """Сохраняет answer.csv в формате UTF-8 с заголовком request_id,item_ids."""
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    req_ids = requests_raw["request_id"].to_list()
    with open(output_path, "w", encoding="utf-8", newline="\n") as f:
        f.write("request_id,item_ids\n")
        for rid in req_ids:
            items = preds_by_req_id.get(rid, [])
            line = " ".join(str(x) for x in items)
            f.write(f"{rid},{line}\n")
    size_mb = os.path.getsize(output_path) / (1024 * 1024)
    print(f"Сохранен {output_path}: {len(req_ids):,} строк, {size_mb:.2f} МБ")


def run_inference(
    model: BlendRanker,
    history_path: str,
    catalog_df: pl.DataFrame,
    requests_raw: pl.DataFrame,
    cutoff_us: int,
    cfg: PipelineConfig,
) -> Dict[str, List[int]]:
    """Батчевый инференс (кандидаты -> фичи -> LightGBM -> top-10) с низким потреблением RAM."""
    t0 = time.time()
    requests_df = (
        requests_raw
        .join(
            catalog_df.rename({
                "item_id": "anchor_item_id",
                "location_id": "anchor_location_id",
            }),
            on="anchor_item_id",
            how="left",
        )
        .with_row_index("req_idx")
    )
    req_idx_to_id = dict(zip(requests_df["req_idx"].to_list(), requests_df["request_id"].to_list()))

    # Если вдруг какой-то anchor отсутствует в каталоге, отбрасываем его из кандидатогенерации (в ответе будет пустая строка)
    valid_reqs = requests_df.filter(pl.col("microcat_id").is_not_null() & pl.col("region_id").is_not_null())
    req_users = valid_reqs.select("user_id").unique()

    prev_msg_set = prepare_prev_messages(history_path, req_users, cutoff_us)
    store = build_feature_store(history_path, catalog_df, req_users, cutoff_us)
    print(f"[test] FeatureStore собран за {time.time() - t0:.1f}с")

    preds_by_req_id: Dict[str, List[int]] = {}
    batch_num = 0
    for cands_batch in iter_candidate_batches(
        history_path=history_path,
        catalog_df=catalog_df,
        requests_df=valid_reqs,
        prev_msg_set=prev_msg_set,
        cutoff_us=cutoff_us,
        cfg=cfg,
        batch_requests_limit=50_000,
    ):
        batch_num += 1
        feat_batch = build_feature_table(cands_batch, valid_reqs, store)
        top_k_batch = score_and_extract_top_k(model, feat_batch, top_k=cfg.top_k_output)
        for r_idx, items in top_k_batch.items():
            preds_by_req_id[req_idx_to_id[int(r_idx)]] = items
        print(f"[test] Батч {batch_num}: обработано {len(preds_by_req_id):,} / {len(valid_reqs):,} запросов")

    print(f"[test] Инференс завершен за {time.time() - t0:.1f}с")
    return preds_by_req_id


def main() -> None:
    parser = argparse.ArgumentParser(description="Обучение, валидация и инференс i2i-рексистемы")
    parser.add_argument("--data-dir", type=str, default="data", help="Папка с parquet-файлами")
    parser.add_argument("--output-dir", type=str, default=".", help="Папка для сохранения answer.csv")
    parser.add_argument("--skip-extra", action="store_true", help="Не считать answer_extra.csv")
    parser.add_argument("--only-val", action="store_true", help="Только обучение и валидация без инференса на тесте")
    args = parser.parse_args()

    cfg = PipelineConfig()
    t_total = time.time()

    catalog_path = os.path.join(args.data_dir, "catalog.parquet")
    history_path = os.path.join(args.data_dir, "history.parquet")
    requests_path = os.path.join(args.data_dir, "requests.parquet")
    requests_extra_path = os.path.join(args.data_dir, "requests_extra.parquet")

    print("Загрузка каталога активных объявлений...")
    catalog_df = (
        pl.read_parquet(catalog_path)
        .filter(pl.col("region_id").is_not_null())
        .select(["item_id", "microcat_id", "location_id", "region_id"])
    )
    print(f"Активных объявлений в каталоге (с region_id): {len(catalog_df):,}")

    print("\n=== Шаг 1-2: Подготовка временных срезов Train (-72ч, -48ч) и Val (-24ч) ===")
    train_parts: List[pl.DataFrame] = []
    req_offset = 0
    for idx_s, t_cut in enumerate(cfg.train_cutoffs_us):
        s_name = f"train_{idx_s + 1}"
        t_reqs, t_gt = build_offline_split(history_path, catalog_df, t_cut, cfg)
        print(f"[{s_name}] Запросов: {len(t_reqs):,}")
        t_df = prepare_dataset_for_split(s_name, history_path, catalog_df, t_reqs, t_gt, t_cut, cfg)
        # Оставляем только запросы с >=1 позитивом среди кандидатов (для LambdaRank)
        pos_reqs = t_df.group_by("req_idx").agg(pl.col("label").sum().alias("pos")).filter(pl.col("pos") > 0)
        t_df = t_df.join(pos_reqs.select("req_idx"), on="req_idx", how="semi")
        # Сдвигаем req_idx, чтобы группы из разных срезов не пересекались
        t_df = t_df.with_columns((pl.col("req_idx") + req_offset).cast(pl.UInt32).alias("req_idx"))
        req_offset += len(t_reqs) + 1
        train_parts.append(t_df)

    train_df_fit = pl.concat(train_parts, rechunk=True)
    n_train_groups = train_df_fit["req_idx"].n_unique()
    print(f"Итого Train для LambdaRank: {len(train_df_fit):,} строк ({n_train_groups:,} запросов с >=1 позитивом)")

    val_reqs, val_gt = build_offline_split(history_path, catalog_df, cfg.val_cutoff_us, cfg)
    print(f"[val] Запросов: {len(val_reqs):,}")
    val_df = prepare_dataset_for_split("val", history_path, catalog_df, val_reqs, val_gt, cfg.val_cutoff_us, cfg)

    print("\n=== Шаг 3: Обучение LightGBM (LambdaRank + Binary) ===")
    model, importance = train_ranker(train_df_fit, val_df, FEATURE_COLS, seed=cfg.random_seed, n_jobs=cfg.n_jobs)

    for mode_name, label in [("rank", "LambdaRank"), ("bin", "Binary"), ("blend", "Blend 50/50")]:
        preds_m = score_and_extract_top_k(model, val_df, top_k=cfg.top_k_output, mode=mode_name)
        met_m = evaluate_predictions(val_gt, preds_m, ndcg_k=cfg.top_k_output, recall_k=100)
        print(f"  [Val {label:12s}] NDCG@{cfg.top_k_output} = {met_m[f'ndcg@{cfg.top_k_output}']:.5f}")

    print("\nТоп-15 признаков по gain (LambdaRank):")
    for feat_name, gain in importance[:15]:
        print(f"  {feat_name:28s}: {gain:,.1f}")

    if args.only_val:
        print(f"\nГотово за {time.time() - t_total:.1f}с")
        return

    # Перед финальным инференсом на тесте дообучаем модели на Train 1 + Train 2 + Val (3 полных дня)
    # с зафиксированным на валидации числом итераций
    print("\n=== Шаг 3.5: Дообучение на Train + Val (3 среза) для тестового инференса ===")
    val_pos_reqs = val_df.group_by("req_idx").agg(pl.col("label").sum().alias("pos")).filter(pl.col("pos") > 0)
    val_df_fit = (
        val_df.join(val_pos_reqs.select("req_idx"), on="req_idx", how="semi")
        .with_columns((pl.col("req_idx") + req_offset).cast(pl.UInt32).alias("req_idx"))
    )
    full_train_df = pl.concat([train_df_fit, val_df_fit], rechunk=True)
    print(
        f"Full Train (Train+Val): {len(full_train_df):,} строк "
        f"({full_train_df['req_idx'].n_unique():,} запросов), "
        f"iters=(rank={model.rank_best_iter}, bin={model.bin_best_iter})"
    )
    model = refit_ranker_on_full(
        full_train_df,
        FEATURE_COLS,
        rank_iters=model.rank_best_iter,
        bin_iters=model.bin_best_iter,
        rank_weight=model.rank_weight,
        seed=cfg.random_seed,
        n_jobs=cfg.n_jobs,
    )

    print("\n=== Шаг 4: Инференс на тестовых запросах (cutoff = 0) ===")
    req_main = pl.read_parquet(requests_path)
    has_extra = (not args.skip_extra) and os.path.exists(requests_extra_path)

    if has_extra:
        # requests.parquet - строгое подмножество requests_extra.parquet, считаем всё за один проход
        req_extra = pl.read_parquet(requests_extra_path)
        preds_all = run_inference(model, history_path, catalog_df, req_extra, cfg.test_cutoff_us, cfg)
        write_submission(req_main, preds_all, os.path.join(args.output_dir, "answer.csv"))
        write_submission(req_extra, preds_all, os.path.join(args.output_dir, "answer_extra.csv"))
    else:
        preds_main = run_inference(model, history_path, catalog_df, req_main, cfg.test_cutoff_us, cfg)
        write_submission(req_main, preds_main, os.path.join(args.output_dir, "answer.csv"))

    print(f"\nПайплайн полностью завершен за {time.time() - t_total:.1f}с")


if __name__ == "__main__":
    main()
