"""
在合并后的评分表上做训练/测试划分，对比 User-based KNN（Surprise）与 SVD 的 RMSE、MAE，
供界面柱状图展示（与论文 4.5.5 指标对比口径一致；近邻侧与 3.1.2 自研 CF 同属协同过滤族）。
"""
from __future__ import annotations

import pandas as pd
from surprise import Dataset, Reader, SVD, accuracy
from surprise import KNNWithMeans
from surprise.model_selection import train_test_split


def surprise_metrics_compare(
    merged: pd.DataFrame,
    *,
    test_size: float = 0.2,
    random_state: int = 42,
    knn_k: int = 40,
    svd_factors: int = 50,
    svd_epochs: int = 15,
) -> dict[str, dict[str, float]]:
    reader = Reader(rating_scale=(0.5, 5.0))
    data = Dataset.load_from_df(merged[["userId", "movieId", "rating"]], reader)
    trainset, testset = train_test_split(
        data, test_size=test_size, random_state=random_state
    )

    sim_options = {
        "name": "pearson",
        "user_based": True,
        "min_support": 2,
    }
    knn = KNNWithMeans(k=knn_k, sim_options=sim_options, verbose=False)
    knn.fit(trainset)
    pred_knn = knn.test(testset)
    rmse_knn = float(accuracy.rmse(pred_knn, verbose=False))
    mae_knn = float(accuracy.mae(pred_knn, verbose=False))

    svd = SVD(
        n_factors=svd_factors,
        n_epochs=svd_epochs,
        random_state=random_state,
        verbose=False,
    )
    svd.fit(trainset)
    pred_svd = svd.test(testset)
    rmse_svd = float(accuracy.rmse(pred_svd, verbose=False))
    mae_svd = float(accuracy.mae(pred_svd, verbose=False))

    return {
        "user_based_knn": {"rmse": rmse_knn, "mae": mae_knn},
        "svd": {"rmse": rmse_svd, "mae": mae_svd},
    }
