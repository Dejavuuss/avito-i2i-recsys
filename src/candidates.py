"""Стадия 1: кандидатогенерация (user_hist, anchor_i2i, user_i2i, popularity).

Все источники строятся внутри бакетов (microcat_id, region_id) строго по событиям
до cutoff_us, что одновременно гарантирует отсутствие ликов, соблюдение бизнес-ограничений
(та же микрокатегория и регион, только активные объявления) и высокую скорость работы.
"""

from typing import Dict, Iterator, List, Set, Tuple
import numpy as np
import polars as pl
from scipy import sparse

from .config import DAY_US, PipelineConfig

COOC_WINDOW_DAYS = 14


def _top_k_indices(vals: np.ndarray, cols: np.ndarray, k: int) -> Tuple[np.ndarray, np.ndarray]:
    """Возвращает top-k (cols, vals) с детерминированным тай-брейкингом по col id."""
    if len(vals) == 0:
        return np.empty(0, dtype=np.int32), np.empty(0, dtype=np.float32)
    if len(vals) > k:
        # Берем чуть с запасом перед точной сортировкой, чтобы тай-брейкинг был детерминированным
        cand_idx = np.argpartition(-vals, k)[:k]
        sub_vals = vals[cand_idx]
        sub_cols = cols[cand_idx]
        order = np.lexsort((sub_cols, -sub_vals))
        return sub_cols[order], sub_vals[order]
    order = np.lexsort((cols, -vals))
    return cols[order], vals[order]


def prepare_prev_messages(
    history_path: str,
    target_users: pl.DataFrame,
    cutoff_us: int,
) -> Set[Tuple[int, int]]:
    """Собирает множество пар (user_id, item_id), по которым пользователь уже писал до cutoff_us."""
    df = (
        pl.scan_parquet(history_path)
        .filter(
            (pl.col("event_type") == "first_text_message")
            & (pl.col("event_time_offset_us") < cutoff_us)
        )
        .join(target_users.lazy(), on="user_id", how="semi")
        .select(["user_id", "item_id"])
        .unique()
        .collect()
    )
    return set(zip(df["user_id"].to_list(), df["item_id"].to_list()))


def prepare_catalog_fallback(catalog_df: pl.DataFrame, limit: int = 15) -> Dict[Tuple[int, int], List[int]]:
    """Запасной список активных объявлений в каждом (microcat_id, region_id) на случай холодного бакета."""
    fb = (
        catalog_df
        .sort("item_id")
        .group_by(["microcat_id", "region_id"])
        .agg(pl.col("item_id").head(limit))
    )
    return dict(zip(zip(fb["microcat_id"].to_list(), fb["region_id"].to_list()), fb["item_id"].to_list()))


def iter_candidate_batches(
    history_path: str,
    catalog_df: pl.DataFrame,
    requests_df: pl.DataFrame,
    prev_msg_set: Set[Tuple[int, int]],
    cutoff_us: int,
    cfg: PipelineConfig,
    batch_requests_limit: int = 60_000,
) -> Iterator[pl.DataFrame]:
    """
    Генерирует кандидатов батчами по бакетам (microcat_id, region_id).

    Возвращает Polars DataFrame со столбцами:
      req_idx, item_id,
      anchor_i2i_score, anchor_i2i_rank,
      user_i2i_score, user_i2i_rank,
      user_hist_score, user_hist_rank,
      pop_loc_rank, pop_reg_rank,
      rrf_score, n_sources
    """
    req_buckets = requests_df.select(["microcat_id", "region_id"]).unique()
    req_users = requests_df.select("user_id").unique()

    hist_scan = pl.scan_parquet(history_path).filter(
        (pl.col("event_time_offset_us") < cutoff_us)
        & (pl.col("region_id").is_not_null())
    )

    # 1. Агрегированная история за последние 14 дней для co-occurrence (i2i и популярность)
    cooc_start = cutoff_us - COOC_WINDOW_DAYS * DAY_US
    hist_cooc = (
        hist_scan
        .filter(pl.col("event_time_offset_us") >= cooc_start)
        .join(req_buckets.lazy(), on=["microcat_id", "region_id"], how="semi")
        .with_columns([
            pl.when(pl.col("event_type") == "first_text_message").then(cfg.weight_message)
            .when(pl.col("event_type") == "favorite").then(cfg.weight_favorite)
            .otherwise(cfg.weight_view)
            .alias("ev_w"),
            ((pl.col("event_time_offset_us") - cutoff_us).cast(pl.Float64) / float(DAY_US)).alias("age_days"),
        ])
        .with_columns([
            (pl.col("ev_w") * (pl.col("age_days") / cfg.decay_cooc_days).exp()).cast(pl.Float32).alias("w_cooc"),
            (pl.col("ev_w") * (pl.col("age_days") / cfg.decay_recent_days).exp()).cast(pl.Float32).alias("w_recent"),
        ])
        .group_by(["microcat_id", "region_id", "user_id", "item_id"])
        .agg([
            pl.col("w_cooc").sum().alias("w_cooc"),
            pl.col("w_recent").sum().alias("w_recent"),
        ])
        .collect()
    )

    # Привязываем статус активности строго по текущим (item_id, microcat_id, region_id) из каталога,
    # т.к. продавец мог сменить категорию/регион объявления после исторического события.
    active_meta = catalog_df.select(["item_id", "microcat_id", "region_id", "location_id"]).with_columns(
        pl.lit(True).alias("is_active")
    )
    hist_cooc = (
        hist_cooc
        .join(active_meta, on=["item_id", "microcat_id", "region_id"], how="left")
        .with_columns(pl.col("is_active").fill_null(False))
    )

    # 2. Полная 28-дневная история просмотров/избранного самих пользователей из запросов (user_hist)
    # Используем актуальные microcat_id/region_id/location_id из catalog_df
    user_full_hist = (
        hist_scan
        .join(req_users.lazy(), on="user_id", how="semi")
        .select(["user_id", "item_id", "event_type", "event_time_offset_us"])
        .join(active_meta.lazy().drop("is_active"), on="item_id", how="inner")
        .with_columns([
            pl.when(pl.col("event_type") == "favorite").then(cfg.weight_favorite)
            .when(pl.col("event_type") == "view").then(cfg.weight_view)
            .otherwise(0.0)
            .alias("ev_w"),
            ((pl.col("event_time_offset_us") - cutoff_us).cast(pl.Float64) / float(DAY_US)).alias("age_days"),
        ])
        .filter(pl.col("ev_w") > 0.0)
        .with_columns(
            (pl.col("ev_w") * (pl.col("age_days") / cfg.decay_recent_days).exp()).cast(pl.Float32).alias("w_uhist")
        )
        .group_by(["microcat_id", "region_id", "user_id", "item_id", "location_id"])
        .agg(pl.col("w_uhist").sum().alias("w_uhist"))
        .sort(["w_uhist", "item_id"], descending=[True, False])
        .collect()
    )

    hist_by_bucket = hist_cooc.partition_by(["microcat_id", "region_id"], as_dict=True)
    uhist_by_bucket = user_full_hist.partition_by(["microcat_id", "region_id"], as_dict=True)
    req_by_bucket = requests_df.partition_by(["microcat_id", "region_id"], as_dict=True)
    cat_fallback = prepare_catalog_fallback(catalog_df, limit=15)

    # Буферы для накопления батча
    buf_req_idx: List[int] = []
    buf_item_id: List[int] = []
    buf_ai_score: List[float] = []
    buf_ai_rank: List[float] = []
    buf_ui_score: List[float] = []
    buf_ui_rank: List[float] = []
    buf_uh_score: List[float] = []
    buf_uh_rank: List[float] = []
    buf_ploc_rank: List[float] = []
    buf_preg_rank: List[float] = []
    buf_rrf: List[float] = []
    buf_nsrc: List[float] = []
    reqs_in_batch = 0

    def flush_batch() -> pl.DataFrame:
        nonlocal buf_req_idx, buf_item_id, buf_ai_score, buf_ai_rank
        nonlocal buf_ui_score, buf_ui_rank, buf_uh_score, buf_uh_rank
        nonlocal buf_ploc_rank, buf_preg_rank, buf_rrf, buf_nsrc, reqs_in_batch
        df_out = pl.DataFrame(
            {
                "req_idx": np.asarray(buf_req_idx, dtype=np.uint32),
                "item_id": np.asarray(buf_item_id, dtype=np.int32),
                "anchor_i2i_score": np.asarray(buf_ai_score, dtype=np.float32),
                "anchor_i2i_rank": np.asarray(buf_ai_rank, dtype=np.float32),
                "user_i2i_score": np.asarray(buf_ui_score, dtype=np.float32),
                "user_i2i_rank": np.asarray(buf_ui_rank, dtype=np.float32),
                "user_hist_score": np.asarray(buf_uh_score, dtype=np.float32),
                "user_hist_rank": np.asarray(buf_uh_rank, dtype=np.float32),
                "pop_loc_rank": np.asarray(buf_ploc_rank, dtype=np.float32),
                "pop_reg_rank": np.asarray(buf_preg_rank, dtype=np.float32),
                "rrf_score": np.asarray(buf_rrf, dtype=np.float32),
                "n_sources": np.asarray(buf_nsrc, dtype=np.float32),
            }
        )
        buf_req_idx, buf_item_id = [], []
        buf_ai_score, buf_ai_rank = [], []
        buf_ui_score, buf_ui_rank = [], []
        buf_uh_score, buf_uh_rank = [], []
        buf_ploc_rank, buf_preg_rank = [], []
        buf_rrf, buf_nsrc = [], []
        reqs_in_batch = 0
        return df_out

    # Обходим бакеты в детерминированном порядке
    for bucket in sorted(req_by_bucket.keys()):
        req_b = req_by_bucket[bucket]
        h_b = hist_by_bucket.get(bucket)
        uh_b = uhist_by_bucket.get(bucket)
        fb_items = cat_fallback.get(bucket, [])

        # Карта user_id -> (items, scores) из полной 28-дневной истории
        user_hist_map: Dict[int, Tuple[List[int], List[float]]] = {}
        item_loc_map: Dict[int, int] = {}
        if uh_b is not None and len(uh_b) > 0:
            uh_grouped = (
                uh_b.group_by("user_id")
                .agg([
                    pl.col("item_id").head(cfg.top_user_hist),
                    pl.col("w_uhist").head(cfg.top_user_hist),
                ])
            )
            for u_id, it_list, sc_list in zip(
                uh_grouped["user_id"].to_list(),
                uh_grouped["item_id"].to_list(),
                uh_grouped["w_uhist"].to_list(),
            ):
                user_hist_map[int(u_id)] = (it_list, sc_list)
            for it_id, l_id in zip(uh_b["item_id"].to_list(), uh_b["location_id"].to_list()):
                item_loc_map[int(it_id)] = int(l_id)

        anchor_i2i_map: Dict[int, Tuple[List[int], List[float]]] = {}
        user_i2i_map: Dict[int, Tuple[List[int], List[float]]] = {}
        loc_pop_map: Dict[int, List[int]] = {}
        top_pop_items: List[int] = []

        if h_b is not None and len(h_b) > 0:
            users_u = h_b["user_id"].to_numpy()
            items_u = h_b["item_id"].to_numpy()
            w_cooc = h_b["w_cooc"].to_numpy().astype(np.float32)
            w_rec = h_b["w_recent"].to_numpy().astype(np.float32)
            is_act = h_b["is_active"].to_numpy()

            uniq_users, u_inv = np.unique(users_u, return_inverse=True)
            uniq_items, i_inv = np.unique(items_u, return_inverse=True)
            n_u, n_i = len(uniq_users), len(uniq_items)

            item_active = np.zeros(n_i, dtype=bool)
            item_active[i_inv] = is_act
            active_idx = np.where(item_active)[0]

            if len(active_idx) > 0:
                active_item_ids = uniq_items[active_idx]

                h_act = h_b.filter(pl.col("is_active"))
                item_loc_df = h_act.select(["item_id", "location_id"]).unique(subset=["item_id"])
                for it_id, l_id in zip(item_loc_df["item_id"].to_list(), item_loc_df["location_id"].to_list()):
                    item_loc_map[int(it_id)] = int(l_id)

                R = sparse.csr_matrix((w_cooc, (u_inv, i_inv)), shape=(n_u, n_i), dtype=np.float32)
                R_rec = sparse.csr_matrix((w_rec, (u_inv, i_inv)), shape=(n_u, n_i), dtype=np.float32)

                # Нормировка пользователей (подавляет ботов/сверхактивных юзеров) и айтемов (cosine-like)
                u_norm = np.sqrt(np.asarray(R.power(2).sum(axis=1)).ravel()) + 1.0
                i_norm = np.power(np.asarray(R.power(2).sum(axis=0)).ravel(), 0.4) + 1.0

                R_unorm = R.multiply(1.0 / u_norm[:, None]).tocsr()
                R_act = R_unorm[:, active_idx].multiply(1.0 / i_norm[active_idx][None, :]).tocsr()

                # Популярность по региону и по локации (по свежим событиям w_recent)
                item_pop = np.asarray(R_rec[:, active_idx].sum(axis=0)).ravel()
                pop_cols, _ = _top_k_indices(item_pop, np.arange(len(active_idx), dtype=np.int32), cfg.top_pop_reg)
                top_pop_items = active_item_ids[pop_cols].tolist()

                loc_pop_df = (
                    h_act.group_by(["location_id", "item_id"])
                    .agg(pl.col("w_recent").sum().alias("pop"))
                    .sort(["pop", "item_id"], descending=[True, False])
                    .group_by("location_id")
                    .agg(pl.col("item_id").head(cfg.top_pop_loc))
                )
                loc_pop_map = dict(zip(loc_pop_df["location_id"].to_list(), loc_pop_df["item_id"].to_list()))

                # Источник 2: Anchor Item-to-Item (i2i)
                req_anchors = np.sort(req_b["anchor_item_id"].unique().to_numpy())
                pos_a = np.searchsorted(uniq_items, req_anchors)
                valid_a = (pos_a < n_i) & (uniq_items[np.minimum(pos_a, n_i - 1)] == req_anchors)
                valid_anchors = req_anchors[valid_a]
                valid_a_idx = pos_a[valid_a]

                for b0 in range(0, len(valid_a_idx), 512):
                    a_slice = valid_a_idx[b0 : b0 + 512]
                    a_ids_slice = valid_anchors[b0 : b0 + 512]
                    S = (R_unorm[:, a_slice].T @ R_act).tocsr()
                    for idx_row, a_id in enumerate(a_ids_slice):
                        start, end = S.indptr[idx_row], S.indptr[idx_row + 1]
                        if start == end:
                            continue
                        cols, vals = _top_k_indices(S.data[start:end], S.indices[start:end], cfg.top_anchor_i2i)
                        anchor_i2i_map[int(a_id)] = (active_item_ids[cols].tolist(), vals.tolist())

                # Источник 3: User-Session 2-hop i2i (профиль последних действий пользователя -> похожие айтемы)
                req_u_arr = np.sort(req_b["user_id"].unique().to_numpy())
                pos_u = np.searchsorted(uniq_users, req_u_arr)
                valid_u = (pos_u < n_u) & (uniq_users[np.minimum(pos_u, n_u - 1)] == req_u_arr)
                valid_users = req_u_arr[valid_u]
                valid_u_idx = pos_u[valid_u]

                if len(valid_u_idx) > 0:
                    u_rec_sub = R_rec[valid_u_idx]
                    u_rec_norm = np.sqrt(np.asarray(u_rec_sub.power(2).sum(axis=1)).ravel()) + 1e-6
                    U_query_all = u_rec_sub.multiply(1.0 / u_rec_norm[:, None]).tocsr()

                    for b0 in range(0, len(valid_u_idx), 256):
                        u_ids_slice = valid_users[b0 : b0 + 256]
                        U_mat = U_query_all[b0 : b0 + 256]
                        S_ui = ((U_mat @ R_unorm.T) @ R_act).tocsr()
                        for idx_row, u_id in enumerate(u_ids_slice):
                            start, end = S_ui.indptr[idx_row], S_ui.indptr[idx_row + 1]
                            if start == end:
                                continue
                            cols, vals = _top_k_indices(S_ui.data[start:end], S_ui.indices[start:end], cfg.top_user_i2i)
                            user_i2i_map[int(u_id)] = (active_item_ids[cols].tolist(), vals.tolist())

        # Собираем кандидатов для каждого запроса в бакете через Reciprocal Rank Fusion
        for r_idx, u_id, a_id, loc_id in zip(
            req_b["req_idx"].to_list(),
            req_b["user_id"].to_list(),
            req_b["anchor_item_id"].to_list(),
            req_b["anchor_location_id"].to_list(),
        ):
            uh_items, uh_scores = user_hist_map.get(u_id, ([], []))
            ai_items, ai_scores = anchor_i2i_map.get(a_id, ([], []))
            ui_items, ui_scores = user_i2i_map.get(u_id, ([], []))
            ploc_items = loc_pop_map.get(loc_id, [])
            preg_items = top_pop_items

            # Словарь item_id -> [ai_s, ai_r, ui_s, ui_r, uh_s, uh_r, ploc_r, preg_r, rrf, n_src]
            cand_info: Dict[int, List[float]] = {}

            def _ensure(it: int) -> List[float]:
                rec = cand_info.get(it)
                if rec is None:
                    rec = [0.0, 999.0, 0.0, 999.0, 0.0, 999.0, 999.0, 999.0, 0.0, 0.0]
                    cand_info[it] = rec
                return rec

            def _add_scored(items: List[int], scores: List[float], s_idx: int, r_idx_pos: int, w: float, k_rrf: float):
                rank = 0
                for it, sc in zip(items, scores):
                    if it == a_id or (u_id, it) in prev_msg_set:
                        continue
                    rank += 1
                    rec = _ensure(it)
                    rec[s_idx] = float(sc)
                    rec[r_idx_pos] = float(rank)
                    loc_mult = 1.4 if item_loc_map.get(it) == loc_id else 1.0
                    rec[8] += (w * loc_mult) / (k_rrf + rank)
                    rec[9] += 1.0

            def _add_ranked(items: List[int], r_idx_pos: int, w: float, k_rrf: float):
                rank = 0
                for it in items:
                    if it == a_id or (u_id, it) in prev_msg_set:
                        continue
                    rank += 1
                    rec = _ensure(it)
                    rec[r_idx_pos] = float(rank)
                    loc_mult = 1.4 if item_loc_map.get(it) == loc_id else 1.0
                    rec[8] += (w * loc_mult) / (k_rrf + rank)
                    rec[9] += 1.0

            _add_scored(uh_items, uh_scores, 4, 5, w=4.0, k_rrf=5.0)
            _add_scored(ui_items, ui_scores, 2, 3, w=3.5, k_rrf=10.0)
            _add_scored(ai_items, ai_scores, 0, 1, w=2.0, k_rrf=10.0)
            _add_ranked(ploc_items, 6, w=0.4, k_rrf=15.0)
            _add_ranked(preg_items, 7, w=0.15, k_rrf=20.0)

            # Если кандидатов меньше 10, добираем из активного каталога бакета
            if len(cand_info) < cfg.top_k_output:
                for it in fb_items:
                    if it == a_id or (u_id, it) in prev_msg_set or it in cand_info:
                        continue
                    rec = _ensure(it)
                    rec[8] += 1e-5
                    if len(cand_info) >= cfg.top_k_output:
                        break

            # Отбираем top-max_candidates с детерминированным тай-брейкингом (-rrf_score, item_id)
            sorted_items = sorted(cand_info.items(), key=lambda kv: (-kv[1][8], kv[0]))[: cfg.max_candidates]
            for it, rec in sorted_items:
                buf_req_idx.append(r_idx)
                buf_item_id.append(it)
                buf_ai_score.append(rec[0])
                buf_ai_rank.append(rec[1])
                buf_ui_score.append(rec[2])
                buf_ui_rank.append(rec[3])
                buf_uh_score.append(rec[4])
                buf_uh_rank.append(rec[5])
                buf_ploc_rank.append(rec[6])
                buf_preg_rank.append(rec[7])
                buf_rrf.append(rec[8])
                buf_nsrc.append(rec[9])

            reqs_in_batch += 1

        if reqs_in_batch >= batch_requests_limit:
            yield flush_batch()

    if buf_req_idx:
        yield flush_batch()
