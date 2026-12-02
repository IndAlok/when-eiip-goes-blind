"""Metrics, evaluation slices, gene-block bootstrap and the locked pre-registered verdict (Section 12)."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from eiipblind.constants import SBS6
from eiipblind.errors import EiipBlindError

Metric = Callable[[np.ndarray, np.ndarray], float]
METRICS: dict[str, Metric] = {"auprc": average_precision_score, "auroc": roc_auc_score}


class BootstrapError(EiipBlindError):
    """Too many single-class resamples."""


class _RankedAveragePrecision:
    """Average precision with fixed score ranks and integer row multiplicities."""

    def __init__(self, y: np.ndarray, score: np.ndarray) -> None:
        _, ascending_rank = np.unique(score, return_inverse=True)
        self.rank = ascending_rank.max() - ascending_rank
        self.n_ranks = int(self.rank.max()) + 1
        self.y = y

    def __call__(self, weights: np.ndarray) -> float:
        total = np.bincount(self.rank, weights=weights, minlength=self.n_ranks)
        positives = np.bincount(self.rank, weights=weights * self.y, minlength=self.n_ranks)
        cum_total = total.cumsum()
        cum_pos = positives.cumsum()
        precision = np.divide(cum_pos, cum_total, out=np.zeros_like(cum_pos), where=cum_total > 0)
        return float(np.sum(positives * precision) / cum_pos[-1])


def slice_masks(ann: pd.DataFrame) -> dict[str, np.ndarray]:
    m = {c: (ann["sbs6"] == c).to_numpy() for c in SBS6}
    m["overall"] = np.ones(len(ann), dtype=bool)
    m["nonC>T"] = ~m["C>T"]
    m["eiip_blind"] = ann["eiip_blind"].to_numpy(dtype=bool)
    m["eiip_visible"] = ~m["eiip_blind"]
    return m


def slice_metrics(y: np.ndarray, s: np.ndarray, min_n: int) -> dict[str, float | int | bool]:
    n, npos = len(y), int(y.sum())
    out: dict[str, float | int | bool] = {"n": n, "n_pos": npos, "pi": npos / n if n else float("nan")}
    single = n == 0 or npos in (0, n)
    out["auprc"] = float("nan") if single else float(average_precision_score(y, s))
    out["auroc"] = float("nan") if single else float(roc_auc_score(y, s))
    out["underpowered"] = bool(single or n < min_n)
    return out


def gene_block_bootstrap(
    y: np.ndarray,
    s_a: np.ndarray,
    s_b: np.ndarray | None,
    groups: np.ndarray,
    metric: Metric = average_precision_score,
    b: int = 2000,
    seed: int = 20261007,
    max_redraw_frac: float = 0.10,
    level: float = 0.95,
) -> dict[str, float | int]:
    """Resample genes with replacement; CI of metric(A) (- metric(B)) from the percentile method."""
    y, s_a, groups = np.asarray(y), np.asarray(s_a), np.asarray(groups)
    s_b = None if s_b is None else np.asarray(s_b)
    rng = np.random.default_rng(seed)
    uniq, inv = np.unique(groups, return_inverse=True)
    order = np.argsort(inv, kind="stable")
    bounds = np.concatenate([[0], np.cumsum(np.bincount(inv, minlength=len(uniq)))])

    def stat(idx: np.ndarray) -> float:
        a = metric(y[idx], s_a[idx])
        return float(a if s_b is None else a - metric(y[idx], s_b[idx]))

    point = stat(np.arange(len(y)))
    if metric is average_precision_score:
        ranked_a = _RankedAveragePrecision(y, s_a)
        ranked_b = None if s_b is None else _RankedAveragePrecision(y, s_b)
        group_positives = np.bincount(inv, weights=y, minlength=len(uniq))
        group_sizes = np.diff(bounds)
    reps: list[float] = []
    redraws = 0
    while len(reps) < b:
        pick = rng.integers(0, len(uniq), size=len(uniq))
        if metric is average_precision_score:
            multiplicity = np.bincount(pick, minlength=len(uniq))
            positives = multiplicity @ group_positives
            both_classes = 0 < positives < multiplicity @ group_sizes
        else:
            idx = np.concatenate([order[bounds[g] : bounds[g + 1]] for g in pick])
            both_classes = y[idx].min() != y[idx].max()
        if not both_classes:
            redraws += 1
            if redraws > max_redraw_frac * b:
                raise BootstrapError("too many single-class resamples")
            continue
        if metric is average_precision_score:
            weights = multiplicity[inv]
            reps.append(ranked_a(weights) if ranked_b is None else ranked_a(weights) - ranked_b(weights))
        else:
            reps.append(stat(idx))
    arr = np.asarray(reps)
    alpha = (1 - level) / 2 * 100
    lo, hi = np.percentile(arr, [alpha, 100 - alpha])
    return {"delta": point, "ci_low": float(lo), "ci_high": float(hi), "b": b, "redraws": redraws,
            "frac_le_zero": float(np.mean(arr <= 0))}


# ---------------------------------------------------------------- verdict (locked; Section 12.2)
@dataclass
class Cmp:
    """One gene-bootstrap comparison."""

    delta: float
    ci_low: float
    ci_high: float

    @property
    def sig_pos(self) -> bool:
        return self.ci_low > 0

    @property
    def covers0(self) -> bool:
        return self.ci_low <= 0 <= self.ci_high


@dataclass
class Evidence:
    pc: dict[str, Cmp]  # PC1, PC1A, PC2, PC3, PC4V, PC4Z, PC7
    pc_s2: dict[str, Cmp]  # PC1, PC2, PC3 recomputed on S2
    n_ct: int
    pi_ct: float
    auprc_ct: dict[str, tuple[float, float, float]]  # S_eiip, S_voss, S_zcurve -> (value, lo, hi)
    vs_b: dict[str, Cmp] = field(default_factory=dict)


def decide_verdict(e: Evidence) -> tuple[str, str]:
    notes: list[str] = []
    if e.pc["PC1"].sig_pos and e.pc["PC1A"].ci_high >= 0:
        if e.pc_s2["PC1"].delta > 0:
            return "SUCCESS", "SUCCESS-1 (PC1 significant, with PC1A and the S2 sign check satisfied)"
        notes.append("SUCCESS-1 met on S3 but S2 sign disagrees")
    if e.n_ct >= 30:
        for key, s2key in (("PC2", "PC2"), ("PC3", "PC3"), ("PC4V", "PC2"), ("PC4Z", "PC3")):
            if e.pc[key].sig_pos:
                if e.pc_s2[s2key].delta > 0:
                    return "SUCCESS", f"SUCCESS-2 ({key} significant on C>T and the S2 sign check passed)"
                notes.append(f"SUCCESS-2 via {key} met on S3 but S2 sign disagrees")
    else:
        notes.append("C>T slice underpowered (n < 30): SUCCESS-2 not applicable")
    eiip_v = e.auprc_ct["S_eiip"][0]
    best = max(("S_voss", "S_zcurve"), key=lambda a: e.auprc_ct[a][0])
    best_v, best_lo = e.auprc_ct[best][0], e.auprc_ct[best][1]
    eiip_collapses = (eiip_v <= e.pi_ct + 0.05) or (best_v - eiip_v >= 0.05)
    retains = best_lo > e.pi_ct
    if e.n_ct >= 30 and eiip_collapses and retains:
        return "PARTIAL SUCCESS", f"PARTIAL (EIIP collapses on C>T and {best} retains signal)" + (
            ". " + ". ".join(notes) if notes else ""
        )
    if e.vs_b and all(c.covers0 and abs(c.delta) <= 0.02 for c in e.vs_b.values()):
        return "HONEST NEGATIVE", "HONEST NEGATIVE (all spectral vs B CIs cover 0, |delta| <= 0.02)"
    return "INCONCLUSIVE", "INCONCLUSIVE (no pre-registered pattern met)" + (
        ". " + ". ".join(notes) if notes else ""
    )
