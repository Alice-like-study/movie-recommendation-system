"""
MovieLens ml-latest-small：导入、清洗、构建用户×物品稀疏评分矩阵（CSR）。
仓库根目录下运行: python project/scripts/build_rating_matrix.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse

# paper/ 根目录（含 data/ml-latest-small）
ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data" / "ml-latest-small"


def load_ratings() -> pd.DataFrame:
    path = DATA_DIR / "ratings.csv"
    if not path.is_file():
        raise FileNotFoundError(f"未找到 {path}，请确认数据集已置于 data/ml-latest-small/")
    df = pd.read_csv(path, encoding="utf-8")
    return df


def clean_ratings(df: pd.DataFrame) -> pd.DataFrame:
    df = df.dropna(subset=["userId", "movieId", "rating"])
    df = df.astype({"userId": "int64", "movieId": "int64"})
    valid = (df["rating"] >= 0.5) & (df["rating"] <= 5.0)
    rk = df["rating"].to_numpy(dtype=np.float64) * 2
    step_ok = np.isclose(rk, np.round(rk))
    df = df.loc[valid.to_numpy() & step_ok].copy()
    # 同一用户同一电影：保留时间最新一条
    if "timestamp" in df.columns:
        df = df.sort_values("timestamp").drop_duplicates(subset=["userId", "movieId"], keep="last")
    else:
        df = df.drop_duplicates(subset=["userId", "movieId"], keep="first")
    return df.reset_index(drop=True)


def build_csr(ratings: pd.DataFrame) -> tuple[sparse.csr_matrix, dict, dict]:
    u_ids = ratings["userId"].unique()
    i_ids = ratings["movieId"].unique()
    u_map = {uid: i for i, uid in enumerate(sorted(u_ids))}
    i_map = {mid: j for j, mid in enumerate(sorted(i_ids))}
    rows = ratings["userId"].map(u_map).to_numpy()
    cols = ratings["movieId"].map(i_map).to_numpy()
    vals = ratings["rating"].to_numpy(dtype=np.float64)
    mat = sparse.coo_matrix(
        (vals, (rows, cols)), shape=(len(u_map), len(i_map))
    ).tocsr()
    return mat, u_map, i_map


def main() -> None:
    print(f"数据目录: {DATA_DIR}")
    raw = load_ratings()
    clean = clean_ratings(raw)
    mat, u_map, i_map = build_csr(clean)
    print(f"原始行数: {len(raw)}, 清洗后: {len(clean)}")
    print(f"矩阵形状 (用户×电影): {mat.shape}, 非零元: {mat.nnz}, 稀疏度: {1 - mat.nnz / (mat.shape[0] * mat.shape[1]):.4f}")
    print(f"|U|={len(u_map)}, |I|={len(i_map)}")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(e, file=sys.stderr)
        sys.exit(1)
