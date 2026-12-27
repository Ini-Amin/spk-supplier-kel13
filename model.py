import numpy as np
import pandas as pd

COLUMNS = ["Price", "Defect rates", "Lead time", "Production volumes", "Availability"]
SUPPLIERS = [f"Supplier {i}" for i in range(1, 6)]
WEIGHTS = np.array([.25, .30, .20, .15, .10])
PAIRWISE = np.array([
    [1, 1/2, 2, 2, 3],
    [2, 1, 3, 3, 4],
    [1/2, 1/3, 1, 2, 3],
    [1/2, 1/3, 1/2, 1, 2],
    [1/3, 1/4, 1/3, 1/2, 1],
])
AHP_WEIGHTS = (PAIRWISE / PAIRWISE.sum(axis=0)).mean(axis=1)
CR = ((PAIRWISE @ AHP_WEIGHTS / AHP_WEIGHTS).mean() - 5) / 4 / 1.12


def evaluate(frame, weights=None):
    weights = WEIGHTS if weights is None else np.asarray(weights, dtype=float)
    if weights.shape != (5,) or (weights < 0).any() or weights.sum() <= 0:
        raise ValueError("Bobot harus lima angka nonnegatif dengan total lebih dari nol.")
    weights = weights / weights.sum()
    required = ["Supplier name", *COLUMNS]
    missing = set(required) - set(frame.columns)
    if missing:
        raise ValueError("Kolom yang belum tersedia: " + ", ".join(sorted(missing)))
    if len(frame) != 100 or set(frame["Supplier name"]) != set(SUPPLIERS):
        raise ValueError("Notebook memerlukan 100 baris dengan Supplier 1 sampai Supplier 5.")
    values = frame[COLUMNS].apply(pd.to_numeric, errors="coerce")
    if not np.isfinite(values).all().all() or (values < 0).any().any():
        raise ValueError("Kelima kriteria harus berupa angka nonnegatif dan terisi.")
    matrix = values.groupby(frame["Supplier name"]).mean().loc[SUPPLIERS]
    x = matrix.to_numpy()
    low, high = x.min(axis=0), x.max(axis=0)
    cost = np.array([True, True, True, False, False])
    if (low[cost] == 0).any() or (high == 0).any():
        raise ValueError("Agregasi menghasilkan pembagi nol dalam normalisasi notebook.")
    saw = np.column_stack([low[:3] / x[:, :3], x[:, 3:] / high[3:]])
    local = np.column_stack([1 / x[:, :3], x[:, 3:]])
    local /= local.sum(axis=0)
    utility = np.divide(np.where(cost, high-x, x-low), high-low,
                        out=np.ones_like(x), where=~np.isclose(high, low))
    weighted = x / np.linalg.norm(x, axis=0) * weights
    best = np.where(cost, weighted.min(axis=0), weighted.max(axis=0))
    worst = np.where(cost, weighted.max(axis=0), weighted.min(axis=0))
    plus = np.linalg.norm(weighted-best, axis=1)
    minus = np.linalg.norm(weighted-worst, axis=1)
    if np.any(plus + minus == 0):
        raise ValueError("Solusi ideal TOPSIS identik. Skor tidak terdefinisi.")
    scores = pd.DataFrame({"AHP": local @ AHP_WEIGHTS, "SAW": saw @ weights,
                           "SMART": utility @ weights, "TOPSIS": minus / (plus + minus)},
                          index=matrix.index)
    ranks = scores.rank(ascending=False, method="min").astype(int)
    ranks["Rata-rata ranking"] = ranks.mean(axis=1)
    return matrix, scores, ranks.sort_values("Rata-rata ranking", kind="stable")

# Versi model 2: evaluate menerima bobot sensitivitas dari slider.
