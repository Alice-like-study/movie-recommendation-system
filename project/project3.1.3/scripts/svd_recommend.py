"""
MovieLens ml-latest-small：与 3.1.1 相同清洗规则 → Surprise SVD 训练 → Top-N 推荐。
在仓库根目录（paper/）下运行:
  pip install -r project/project3.1.3/requirements.txt
  python project/project3.1.3/scripts/svd_recommend.py
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from surprise import Dataset, Reader, SVD
from surprise.model_selection import train_test_split

# paper/ 根目录（含 data/ml-latest-small）
ROOT = Path(__file__).resolve().parents[3]
DATA_DIR = ROOT / "data" / "ml-latest-small"


def load_ratings() -> pd.DataFrame:
    path = DATA_DIR / "ratings.csv"
    if not path.is_file():
        raise FileNotFoundError(f"未找到 {path}，请确认数据集已置于 data/ml-latest-small/")
    return pd.read_csv(path, encoding="utf-8")


def clean_ratings(df: pd.DataFrame) -> pd.DataFrame:
    """与 project3.1.1/scripts/build_rating_matrix.py 保持一致。"""
    df = df.dropna(subset=["userId", "movieId", "rating"])
    df = df.astype({"userId": "int64", "movieId": "int64"})
    valid = (df["rating"] >= 0.5) & (df["rating"] <= 5.0)
    rk = df["rating"].to_numpy(dtype=np.float64) * 2
    step_ok = np.isclose(rk, np.round(rk))
    df = df.loc[valid.to_numpy() & step_ok].copy()
    if "timestamp" in df.columns:
        df = df.sort_values("timestamp").drop_duplicates(
            subset=["userId", "movieId"], keep="last"
        )
    else:
        df = df.drop_duplicates(subset=["userId", "movieId"], keep="first")
    return df.reset_index(drop=True)


def _raw_uid_for_trainset(trainset, user_id: int) -> int | str:
    """load_from_df 使用整型列时 raw uid 为 int，否则常为 str，需与 trainset 一致。"""
    uid_i = int(user_id)
    if trainset.knows_user(uid_i):
        return uid_i
    uid_s = str(uid_i)
    if trainset.knows_user(uid_s):
        return uid_s
    raise ValueError(f"用户 {user_id} 不在训练集中，请换一名用户或改用全量训练。")


def top_n_for_user(
    algo: SVD,
    trainset,
    user_id: int,
    n: int = 10,
) -> list[tuple[str, float]]:
    """
    对训练集中出现的用户，在未交互过的物品上预测评分，返回 Top-N。
    raw uid 类型与 Dataset.load_from_df 的列 dtype 一致（整型列 → int，否则多为 str）。
    """
    raw_uid = _raw_uid_for_trainset(trainset, user_id)
    inner_uid = trainset.to_inner_uid(raw_uid)
    rated_inner = {j for (j, _) in trainset.ur[inner_uid]}
    preds: list[tuple[str, float]] = []
    for inner_iid in trainset.all_items():
        if inner_iid in rated_inner:
            continue
        raw_iid = trainset.to_raw_iid(inner_iid)
        est = algo.predict(raw_uid, raw_iid).est
        preds.append((raw_iid, est))
    preds.sort(key=lambda x: x[1], reverse=True)
    return preds[:n]


def main() -> None:
    parser = argparse.ArgumentParser(description="Surprise SVD Top-N 推荐演示")
    parser.add_argument("--user", type=int, default=1, help="MovieLens userId")
    parser.add_argument("--top", type=int, default=10, help="推荐条数 N")
    parser.add_argument(
        "--test-size",
        type=float,
        default=0.2,
        help="划分测试集比例（与 train_test_split 一致）",
    )
    parser.add_argument("--seed", type=int, default=42, help="随机种子")
    parser.add_argument(
        "--n-factors",
        type=int,
        default=50,
        help="隐因子维度 K（Surprise SVD 的 n_factors）",
    )
    parser.add_argument("--n-epochs", type=int, default=20, help="SGD 迭代轮数")
    parser.add_argument(
        "--lr-all",
        type=float,
        default=0.005,
        help="学习率（Surprise: lr_all）",
    )
    parser.add_argument(
        "--reg-all",
        type=float,
        default=0.02,
        help="正则化系数（Surprise: reg_all）",
    )
    args = parser.parse_args()

    print(f"数据目录: {DATA_DIR}")
    raw = load_ratings()
    clean = clean_ratings(raw)
    print(f"原始行数: {len(raw)}, 清洗后: {len(clean)}")

    reader = Reader(rating_scale=(0.5, 5.0))
    data = Dataset.load_from_df(clean[["userId", "movieId", "rating"]], reader)
    trainset, _testset = train_test_split(
        data, test_size=args.test_size, random_state=args.seed
    )

    algo = SVD(
        n_factors=args.n_factors,
        n_epochs=args.n_epochs,
        lr_all=args.lr_all,
        reg_all=args.reg_all,
        random_state=args.seed,
        verbose=False,
    )
    algo.fit(trainset)

    recs = top_n_for_user(algo, trainset, args.user, n=args.top)
    print(
        f"\nSVD 参数: n_factors={args.n_factors}, n_epochs={args.n_epochs}, "
        f"lr_all={args.lr_all}, reg_all={args.reg_all}, random_state={args.seed}"
    )
    print(f"用户 userId={args.user} 的 Top-{args.top} 推荐（movieId, 预测评分）:")
    for mid, est in recs:
        print(f"  {mid}\t{est:.4f}")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(e, file=sys.stderr)
        sys.exit(1)
