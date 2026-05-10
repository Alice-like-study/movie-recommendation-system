"""
基于用户的协同过滤（User-CF）：余弦 / 皮尔逊相似度、Top-K 近邻、加权预测、Top-N 推荐。
复用 3.1.1 的清洗与 CSR 构建逻辑（动态加载 build_rating_matrix）。

在仓库根目录运行:
  python project/project3.1.2/scripts/user_based_cf.py --user-id 1 --k 40 --similarity cosine --top-n 10
"""
from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path

import numpy as np
from scipy import sparse

# paper/ 根目录
_ROOT = Path(__file__).resolve().parents[3]


def _load_build_rating_module():
    path = _ROOT / "project" / "project3.1.1" / "scripts" / "build_rating_matrix.py"
    if not path.is_file():
        raise FileNotFoundError(f"未找到 3.1.1 脚本: {path}")
    spec = importlib.util.spec_from_file_location("build_rating_matrix", path)
    if spec is None or spec.loader is None:
        raise ImportError("无法加载 build_rating_matrix 模块")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _co_rated_arrays(
    ru: sparse.csr_matrix, rv: sparse.csr_matrix
) -> tuple[np.ndarray, np.ndarray] | None:
    du = dict(zip(ru.indices.tolist(), ru.data.tolist()))
    dv = dict(zip(rv.indices.tolist(), rv.data.tolist()))
    common = sorted(set(du) & set(dv))
    if len(common) < 1:
        return None
    return np.array([du[j] for j in common], dtype=np.float64), np.array(
        [dv[j] for j in common], dtype=np.float64
    )


def similarity_cosine(a: np.ndarray, b: np.ndarray) -> float:
    na = np.linalg.norm(a)
    nb = np.linalg.norm(b)
    if na < 1e-12 or nb < 1e-12:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def similarity_pearson(a: np.ndarray, b: np.ndarray) -> float:
    if len(a) < 2:
        return 0.0
    ca = a - a.mean()
    cb = b - b.mean()
    da = np.linalg.norm(ca)
    db = np.linalg.norm(cb)
    if da < 1e-12 or db < 1e-12:
        return 0.0
    return float(np.dot(ca, cb) / (da * db))


class UserBasedCF:
    """User-CF：在共同评过分的物品上算 sim(u,v)，取 Top-K 近邻，对未评分物品做加权偏差预测。"""

    def __init__(
        self,
        R: sparse.csr_matrix,
        user_map: dict[int, int],
        item_map: dict[int, int],
        *,
        similarity: str = "cosine",
        k_neighbors: int = 40,
        min_common: int = 2,
    ) -> None:
        self.R = R.tocsr()
        self.user_map = user_map
        self.item_map = item_map
        self.inv_user = {j: uid for uid, j in user_map.items()}
        self.inv_item = {j: mid for mid, j in item_map.items()}
        self.similarity = similarity
        self.k_neighbors = k_neighbors
        self.min_common = min_common
        self.global_mean = float(self.R.data.mean()) if self.R.nnz else 0.0
        self._user_means: np.ndarray | None = None

    def _sim_fn(self, a: np.ndarray, b: np.ndarray) -> float:
        if self.similarity == "cosine":
            return similarity_cosine(a, b)
        if self.similarity == "pearson":
            return similarity_pearson(a, b)
        raise ValueError(f"未知 similarity: {self.similarity}")

    def user_inner_id(self, raw_user_id: int) -> int:
        if raw_user_id not in self.user_map:
            raise KeyError(f"userId 不在矩阵中: {raw_user_id}")
        return self.user_map[raw_user_id]

    def _user_means_vec(self) -> np.ndarray:
        if self._user_means is not None:
            return self._user_means
        n = self.R.shape[0]
        means = np.zeros(n, dtype=np.float64)
        for u in range(n):
            row = self.R.getrow(u)
            means[u] = row.data.mean() if row.nnz else self.global_mean
        self._user_means = means
        return means

    def pairwise_similarities(self, u: int) -> np.ndarray:
        """返回长度 n_users 的 sim(u, ·)，对角为 0。"""
        n = self.R.shape[0]
        sims = np.zeros(n, dtype=np.float64)
        row_u = self.R.getrow(u)
        if row_u.nnz == 0:
            return sims
        for v in range(n):
            if v == u:
                continue
            row_v = self.R.getrow(v)
            pair = _co_rated_arrays(row_u, row_v)
            if pair is None or len(pair[0]) < self.min_common:
                sims[v] = 0.0
            else:
                sims[v] = self._sim_fn(pair[0], pair[1])
        return sims

    def top_k_neighbors(self, u: int) -> list[tuple[int, float]]:
        sims = self.pairwise_similarities(u)
        idx = np.argsort(-sims)
        out: list[tuple[int, float]] = []
        for v in idx:
            if len(out) >= self.k_neighbors:
                break
            if v == u:
                continue
            s = sims[v]
            if s == 0.0:
                continue
            out.append((int(v), float(s)))
        return out

    def predict(
        self,
        u: int,
        item_inner: int,
        *,
        neighbors: list[tuple[int, float]] | None = None,
    ) -> float:
        """预测用户 u 对物品 item_inner 的评分；已观测位置返回真实评分。"""
        row_u = self.R.getrow(u)
        pos = row_u.indices.searchsorted(item_inner)
        if pos < len(row_u.indices) and row_u.indices[pos] == item_inner:
            return float(row_u.data[pos])
        means = self._user_means_vec()
        bar_u = float(means[u])
        if neighbors is None:
            neighbors = self.top_k_neighbors(u)
        num = 0.0
        den = 0.0
        for v, s in neighbors:
            row_v = self.R.getrow(v)
            idx = row_v.indices.searchsorted(item_inner)
            if idx >= len(row_v.indices) or row_v.indices[idx] != item_inner:
                continue
            r_vi = float(row_v.data[idx])
            bar_v = float(means[v])
            num += s * (r_vi - bar_v)
            den += abs(s)
        if den < 1e-12:
            return bar_u
        pred = bar_u + num / den
        return float(np.clip(pred, 0.5, 5.0))

    def top_n_recommendations(
        self, raw_user_id: int, n: int, *, exclude_rated: bool = True
    ) -> list[tuple[int, float]]:
        """返回 [(movieId, 预测分), ...] 按预测分降序。"""
        u = self.user_inner_id(raw_user_id)
        row_u = self.R.getrow(u)
        rated = set(row_u.indices.tolist()) if exclude_rated else set()
        neighbors = self.top_k_neighbors(u)
        n_items = self.R.shape[1]
        preds: list[tuple[int, float]] = []
        for j in range(n_items):
            if j in rated:
                continue
            p = self.predict(u, j, neighbors=neighbors)
            preds.append((self.inv_item[j], p))
        preds.sort(key=lambda x: -x[1])
        return preds[:n]


def main() -> None:
    p = argparse.ArgumentParser(description="User-CF Top-N（MovieLens 清洗矩阵）")
    p.add_argument("--user-id", type=int, default=1, help="业务 userId（MovieLens）")
    p.add_argument("--k", type=int, default=40, help="近邻数 K")
    p.add_argument(
        "--similarity",
        choices=("cosine", "pearson"),
        default="cosine",
        help="相似度度量，与论文式(2-1)/式(2-2)对应",
    )
    p.add_argument("--min-common", type=int, default=2, help="共同评分数下限，低于则 sim=0")
    p.add_argument("--top-n", type=int, default=10, help="推荐列表长度 N")
    args = p.parse_args()

    brm = _load_build_rating_module()
    raw = brm.load_ratings()
    clean = brm.clean_ratings(raw)
    R, user_map, item_map = brm.build_csr(clean)

    model = UserBasedCF(
        R,
        user_map,
        item_map,
        similarity=args.similarity,
        k_neighbors=args.k,
        min_common=args.min_common,
    )
    recs = model.top_n_recommendations(args.user_id, args.top_n)
    print(
        f"用户 userId={args.user_id} | K={args.k} | {args.similarity} | Top-{args.top_n}"
    )
    for rank, (mid, score) in enumerate(recs, 1):
        print(f"  {rank}. movieId={mid}\t预测分={score:.3f}")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(e, file=sys.stderr)
        sys.exit(1)
