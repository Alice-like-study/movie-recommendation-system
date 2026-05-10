"""
基于合并后的评分表构建 3.1.2 User-CF 与 3.1.3 Surprise SVD，供 Streamlit 调用。
"""
from __future__ import annotations

import importlib.util
from pathlib import Path

import pandas as pd
from surprise import Dataset, Reader, SVD

PAPER_ROOT = Path(__file__).resolve().parents[3]


def _load_module(name: str, rel: str):
    path = PAPER_ROOT / rel
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(rel)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class SessionRecommenders:
    """对同一 merged 帧懒加载两套模型。"""

    def __init__(
        self,
        merged: pd.DataFrame,
        *,
        k_neighbors: int = 40,
        similarity: str = "cosine",
        min_common: int = 2,
        n_factors: int = 50,
        n_epochs: int = 20,
        lr_all: float = 0.005,
        reg_all: float = 0.02,
        random_state: int = 42,
    ) -> None:
        self.merged = merged
        self._k_neighbors = k_neighbors
        self._similarity = similarity
        self._min_common = min_common
        self._n_factors = n_factors
        self._n_epochs = n_epochs
        self._lr_all = lr_all
        self._reg_all = reg_all
        self._random_state = random_state
        self._cf = None
        self._svd_algo = None
        self._trainset = None
        self._svd_mod = None

    def _ensure_cf(self):
        if self._cf is not None:
            return
        brm = _load_module(
            "build_rating_matrix", "project/project3.1.1/scripts/build_rating_matrix.py"
        )
        ubcf = _load_module(
            "user_based_cf", "project/project3.1.2/scripts/user_based_cf.py"
        )
        R, user_map, item_map = brm.build_csr(self.merged)
        self._cf = ubcf.UserBasedCF(
            R,
            user_map,
            item_map,
            similarity=self._similarity,
            k_neighbors=self._k_neighbors,
            min_common=self._min_common,
        )

    def _ensure_svd(self):
        if self._svd_algo is not None:
            return
        self._svd_mod = _load_module(
            "svd_recommend", "project/project3.1.3/scripts/svd_recommend.py"
        )
        reader = Reader(rating_scale=(0.5, 5.0))
        data = Dataset.load_from_df(
            self.merged[["userId", "movieId", "rating"]], reader
        )
        trainset = data.build_full_trainset()
        algo = SVD(
            n_factors=self._n_factors,
            n_epochs=self._n_epochs,
            lr_all=self._lr_all,
            reg_all=self._reg_all,
            random_state=self._random_state,
            verbose=False,
        )
        algo.fit(trainset)
        self._svd_algo = algo
        self._trainset = trainset

    def recommend_cf(self, ml_user_id: int, top_n: int) -> list[tuple[int, float]]:
        self._ensure_cf()
        assert self._cf is not None
        raw = self._cf.top_n_recommendations(ml_user_id, top_n)
        return [(int(mid), float(score)) for mid, score in raw]

    def recommend_svd(self, ml_user_id: int, top_n: int) -> list[tuple[int, float]]:
        self._ensure_svd()
        assert self._svd_algo is not None and self._trainset is not None
        assert self._svd_mod is not None
        raw_list = self._svd_mod.top_n_for_user(
            self._svd_algo, self._trainset, ml_user_id, n=top_n
        )
        return [(int(mid), float(score)) for mid, score in raw_list]
