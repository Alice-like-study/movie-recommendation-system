"""
将 MovieLens 清洗评分与当前用户在 SQLite 中的评分合并：
对同一 (ml_user_id, movieId)，以应用内 ratings 表为准覆盖 CSV 中的记录。
"""
from __future__ import annotations

import importlib.util
from pathlib import Path

import pandas as pd

PAPER_ROOT = Path(__file__).resolve().parents[3]
RATINGS_CSV = PAPER_ROOT / "data" / "ml-latest-small" / "ratings.csv"
# 完整 ml-latest 的 ratings 约数百 MB；本工程仅针对 small 子集联调，误换数据集易导致内存占满。
_MAX_RATINGS_CSV_BYTES = 40 * 1024 * 1024


def _load_build_rating_module():
    path = PAPER_ROOT / "project" / "project3.1.1" / "scripts" / "build_rating_matrix.py"
    spec = importlib.util.spec_from_file_location("build_rating_matrix", path)
    if spec is None or spec.loader is None:
        raise ImportError("无法加载 build_rating_matrix")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def load_clean_movielens_ratings() -> pd.DataFrame:
    if not RATINGS_CSV.is_file():
        raise FileNotFoundError(f"未找到评分数据: {RATINGS_CSV}")
    sz = RATINGS_CSV.stat().st_size
    if sz > _MAX_RATINGS_CSV_BYTES:
        raise ValueError(
            f"ratings.csv 体积过大（{sz // (1024 * 1024)}MB），本系统仅针对 "
            f"MovieLens ml-latest-small 设计。若误用 ml-latest 全量集请改回 small 子集。"
        )
    brm = _load_build_rating_module()
    raw = pd.read_csv(RATINGS_CSV, encoding="utf-8")
    return brm.clean_ratings(raw)


def merged_ratings(
    ml_user_id: int, overlay: list[tuple[int, float]]
) -> pd.DataFrame:
    """
    overlay: 应用内评分列表。非空时，从清洗后的 MovieLens 中删除该用户对 overlay 中
    涉及电影的原记录，再追加 overlay，使推荐模型能感知新评分（全量重训，见 README 策略说明）。
    """
    clean = load_clean_movielens_ratings()
    if not overlay:
        return clean
    mids = {m for m, _ in overlay}
    base = clean.loc[
        ~((clean["userId"] == ml_user_id) & (clean["movieId"].isin(mids)))
    ].copy()
    ov = pd.DataFrame(
        {
            "userId": [ml_user_id] * len(overlay),
            "movieId": [m for m, _ in overlay],
            "rating": [r for _, r in overlay],
        }
    )
    out = pd.concat([base, ov], ignore_index=True)
    out = out.drop_duplicates(subset=["userId", "movieId"], keep="last")
    return out.reset_index(drop=True)
