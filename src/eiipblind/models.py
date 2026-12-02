"""Models (L2 logistic regression headline, random forest, optional SVM/LightGBM) with nested group CV."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.model_selection import ParameterGrid
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from threadpoolctl import threadpool_limits

from eiipblind.config import ModelSpec
from eiipblind.errors import ConfigError
from eiipblind.features import ResidualSpec
from eiipblind.seeds import derive_seed
from eiipblind.splits import greedy_group_folds


def residual_design(b: np.ndarray, dv: np.ndarray, phase: np.ndarray, pref: np.ndarray) -> np.ndarray:
    """``[1, B, Δv², Δv ⊗ phase one-hot, √P_ref ⊗ Δv]``."""
    n = len(b)
    inter_phase = np.einsum("nc,np->ncp", dv, phase).reshape(n, -1)
    inter_pref = np.einsum("nc,nq->ncq", dv, np.sqrt(np.maximum(pref, 0))).reshape(n, -1)
    return np.hstack([np.ones((n, 1)), b, dv**2, inter_phase, inter_pref])


class Residualizer(BaseEstimator, TransformerMixin):  # type: ignore[misc]
    """Replace ΔP columns by OLS residuals on the trivial design; coefficients fit on training rows only."""

    def __init__(self, dp_idx: list[int], b_idx: list[int], dv_idx: list[int], phase_idx: list[int],
                 pref_idx: list[int]) -> None:
        self.dp_idx = dp_idx
        self.b_idx = b_idx
        self.dv_idx = dv_idx
        self.phase_idx = phase_idx
        self.pref_idx = pref_idx

    def _design(self, x: np.ndarray) -> np.ndarray:
        return residual_design(x[:, self.b_idx], x[:, self.dv_idx], x[:, self.phase_idx], x[:, self.pref_idx])

    def fit(self, x: np.ndarray, y: Any = None) -> Residualizer:
        d = self._design(x)
        target = x[:, self.dp_idx]
        self.beta_, *_ = np.linalg.lstsq(d, target, rcond=None)
        resid = target - d @ self.beta_
        ss_tot = ((target - target.mean(axis=0)) ** 2).sum(axis=0)
        self.r2_ = 1 - (resid**2).sum(axis=0) / np.maximum(ss_tot, 1e-300)
        return self

    def transform(self, x: np.ndarray) -> np.ndarray:
        out = np.array(x, dtype=float, copy=True)
        out[:, self.dp_idx] = x[:, self.dp_idx] - self._design(x) @ self.beta_
        return out


def _estimator(name: str, params: dict[str, Any], seed: int) -> Any:
    p = dict(params)
    if name == "lr":
        if p.get("penalty") == "l2":
            p.pop("penalty")  # l2 is the default; avoids the deprecated keyword in recent scikit-learn
        return LogisticRegression(random_state=seed, **p)
    if name == "rf":
        return RandomForestClassifier(random_state=seed, **p)
    if name == "svm":
        return SVC(random_state=seed, **p)
    if name == "lgbm":
        from lightgbm import LGBMClassifier

        p.pop("early_stopping_rounds", None)
        return LGBMClassifier(random_state=seed, verbose=-1, **p)
    raise ConfigError(f"unknown model {name!r}")


def make_pipeline(name: str, params: dict[str, Any], seed: int, columns: tuple[str, ...],
                  residual: ResidualSpec | None) -> Pipeline:
    steps: list[tuple[str, Any]] = [("impute", SimpleImputer(strategy="median", keep_empty_features=True))]
    if residual is not None:
        pos = {c: i for i, c in enumerate(columns)}
        steps.append(("resid", Residualizer(
            [pos[c] for c in residual.dp], [pos[c] for c in residual.b], [pos[c] for c in residual.dv],
            [pos[f"phase_{i}"] for i in range(3)], [pos[c] for c in residual.pref],
        )))
    if name in {"lr", "svm"}:
        steps.append(("scale", StandardScaler()))
    steps.append(("clf", _estimator(name, params, seed)))
    return Pipeline(steps)


def score(model: Pipeline, x: np.ndarray) -> np.ndarray:
    """Ranking score: positive-class probability, else the decision function."""
    if isinstance(model[-1], LogisticRegression):
        with threadpool_limits(limits=1, user_api="blas"):
            return model.predict_proba(x)[:, 1]
    if hasattr(model, "predict_proba") and hasattr(model[-1], "predict_proba"):
        return model.predict_proba(x)[:, 1]
    return model.decision_function(x)


@dataclass
class FittedModel:
    model: Pipeline
    params: dict[str, Any]
    inner_scores: dict[str, float] = field(default_factory=dict)


@threadpool_limits.wrap(limits=1, user_api="blas")
def fit_nested(
    x: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    ct: np.ndarray,
    name: str,
    spec: ModelSpec,
    seed: int,
    columns: tuple[str, ...],
    residual: ResidualSpec | None = None,
    inner_folds: int = 5,
) -> FittedModel:
    """Choose hyper-parameters by inner gene-grouped CV AUPRC, then refit on all training rows."""
    grid = list(ParameterGrid(spec.grid)) if spec.grid else [{}]
    best_params: dict[str, Any] = {**spec.fixed, **grid[0]}
    scores: dict[str, float] = {}
    if len(grid) > 1:
        assign, _ = greedy_group_folds(groups, y, ct, inner_folds, seed, "inner", max_attempts=20, strict=False)
        fold_of = np.array([assign[str(g)] for g in groups])
        best = -np.inf
        for g in grid:
            params = {**spec.fixed, **g}
            vals = []
            for f in range(inner_folds):
                tr, va = fold_of != f, fold_of == f
                if va.sum() == 0 or y[va].min() == y[va].max() or y[tr].min() == y[tr].max():
                    continue
                m = make_pipeline(name, params, seed, columns, residual).fit(x[tr], y[tr])
                vals.append(average_precision_score(y[va], score(m, x[va])))
            s = float(np.mean(vals)) if vals else -np.inf
            scores[repr(sorted(g.items(), key=lambda kv: kv[0]))] = s
            if s > best:
                best, best_params = s, params
    model = make_pipeline(name, best_params, seed, columns, residual).fit(x, y)
    return FittedModel(model, best_params, scores)


def model_seed(base: int, *labels: str) -> int:
    return derive_seed(base, "model", *labels)
