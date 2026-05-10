"""
在仓库根目录 paper/ 下执行，验收 project3 依赖链与推荐管线（不含 Streamlit UI）：

  python project/project3/scripts/smoke_check.py

Windows 上若默认 `python` 为 3.12 且未装 MSVC，可先仅用 pip 安装 pandas/scipy/streamlit，
再对 scikit-surprise 使用 conda-forge 或安装 Build Tools 后执行：

  py -3.11 project/project3/scripts/smoke_check.py

失败时非零退出，供 CI 或联调 3.1.9 使用。
"""
from __future__ import annotations

import sys
from pathlib import Path

_SCRIPTS = Path(__file__).resolve().parent
if str(_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS))

import db  # noqa: E402
import dynamic_recommend  # noqa: E402
import metrics_compare  # noqa: E402
import ratings_merge  # noqa: E402


def main() -> int:
    db.init_db()
    with db.db_session() as conn:
        n_movies = conn.execute("SELECT COUNT(*) FROM movies").fetchone()[0]
    if n_movies <= 0:
        print("FAIL: movies 表为空", file=sys.stderr)
        return 1

    clean = ratings_merge.load_clean_movielens_ratings()
    if len(clean) < 100:
        print("FAIL: MovieLens 清洗后行数过少", file=sys.stderr)
        return 1

    # 合并验收：用固定 MovieLens 用户做 overlay，勿与下面子集推荐用户混用。
    # clean 按时间排序后 iloc[0] 可能是尾部 userId，head(8000) 子集未必包含该用户，
    # 会导致 SVD「用户不在训练集中」等非确定失败。
    merge_uid = 1 if (clean["userId"] == 1).any() else int(clean["userId"].iloc[0])
    overlay_mid = int(clean.loc[clean["userId"] == merge_uid, "movieId"].iloc[0])
    merged = ratings_merge.merged_ratings(merge_uid, [(overlay_mid, 4.0)])
    if len(merged) < len(clean):
        print("FAIL: 合并后行数异常减少", file=sys.stderr)
        return 1

    # 子集加快 Surprise 与矩阵构建；推荐用户必须出现在 sample 内（取子集中交互最多者，稳定可复现）
    sample = merged.head(8000) if len(merged) > 8000 else merged
    ml_uid = int(sample["userId"].value_counts().idxmax())
    m = metrics_compare.surprise_metrics_compare(sample)
    for algo in ("user_based_knn", "svd"):
        if algo not in m or "rmse" not in m[algo]:
            print(f"FAIL: 指标缺少 {algo}", file=sys.stderr)
            return 1

    sr = dynamic_recommend.SessionRecommenders(sample)
    cf = sr.recommend_cf(ml_uid, 5)
    svd = sr.recommend_svd(ml_uid, 5)
    if len(cf) < 1 or len(svd) < 1:
        print("FAIL: Top-N 为空", file=sys.stderr)
        return 1

    print(
        f"OK: movies={n_movies}, merged={len(merged)}, "
        f"KNN RMSE={m['user_based_knn']['rmse']:.4f}, SVD RMSE={m['svd']['rmse']:.4f}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
