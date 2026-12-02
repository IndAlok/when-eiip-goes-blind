"""Leakage-safe split schemes S1-S4 and the gene-overlap audit.

S1 EPEL published (not gene-disjoint; never headline), S2 EPEL gene-disjoint, S3 stratified gene
GroupKFold with out-of-fold predictions (primary), S4 chromosome holdout.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from eiipblind.errors import EiipBlindError, LeakageError
from eiipblind.seeds import derive_seed

S4_TRAIN = {str(c) for c in range(1, 19)}
S4_TEST = {"21", "22", "X"}


S3_DEVIATION = (
    "S3 greedy fold assignment: each gene goes to the fold with the smallest *increase* in that fold's deviation, "
    "and the pi and C>T proportion terms are weighted by the squared fold fill (n_fold / (N/K))^2. The literal "
    "locked cost scores a fold's absolute deviation, which overfills early folds and leaves others empty, so no "
    "assignment passes. Weights 1/2/1, gene ordering, tie-break seeds and the ±20% acceptance check are unchanged."
)


class SplitError(EiipBlindError):
    """No balanced fold assignment found."""


@dataclass(frozen=True)
class Fold:
    scheme: str
    fold: int
    train: np.ndarray  # integer row indices
    test: np.ndarray


def greedy_group_folds(
    groups: np.ndarray,
    y: np.ndarray,
    ct: np.ndarray,
    n_folds: int,
    seed: int,
    label: str = "S3",
    max_attempts: int = 100,
    strict: bool = True,
) -> tuple[dict[str, int], int]:
    """Stratified greedy gene-to-fold assignment with the deviation in S3_DEVIATION.

    The candidate cost is the increase in deviation after adding the gene to a fold.
    Accept when every fold's pi and C>T share are within ±20% relative of the global values. With
    ``strict=False`` (inner CV on small sets) the last attempt is returned instead of raising.
    """
    n_total, pi, cts = len(y), y.mean(), ct.mean()
    g = (
        pd.DataFrame({"g": groups, "y": y, "ct": ct.astype(int)})
        .groupby("g", sort=True)
        .agg(n=("y", "size"), pos=("y", "sum"), ct=("ct", "sum"))
    )
    assign: dict[str, int] = {}
    for attempt in range(1, max_attempts + 1):
        s = derive_seed(seed, label, str(attempt))
        g["tie"] = [derive_seed(s, str(k)) for k in g.index]
        order = g.sort_values(["n", "tie"], ascending=[False, True])
        fn, fp, fc = np.zeros(n_folds), np.zeros(n_folds), np.zeros(n_folds)
        assign = {}
        target = n_total / n_folds

        def dev(nn: np.ndarray, pp: np.ndarray, cc: np.ndarray) -> np.ndarray:
            with np.errstate(invalid="ignore", divide="ignore"):
                props = 2.0 * (pp / nn - pi) ** 2 + (cc / nn - cts) ** 2
            props = np.where(nn > 0, props, 0.0)
            return (nn / n_total - 1 / n_folds) ** 2 + (nn / target) ** 2 * props

        for gid, n, pos, c in zip(order.index, order["n"], order["pos"], order["ct"], strict=True):
            # deviation: marginal change of the fold's (fill-weighted) deviation, see S3_DEVIATION
            cost = dev(fn + n, fp + pos, fc + c) - dev(fn, fp, fc)
            best = int(np.argmin(cost))
            assign[str(gid)] = best
            fn[best] += n
            fp[best] += pos
            fc[best] += c
        with np.errstate(invalid="ignore", divide="ignore"):
            ok = bool(
                np.all(fn > 0)
                and np.all(np.abs(fp / fn - pi) <= 0.2 * pi)
                and (cts == 0 or np.all(np.abs(fc / fn - cts) <= 0.2 * cts))
            )
        if ok:
            return assign, attempt
    if strict:
        raise SplitError(f"{label}: no balanced assignment within {max_attempts} attempts")
    return assign, max_attempts


def make_folds(ann: pd.DataFrame, scheme: str, seed: int, n_folds: int = 5) -> tuple[list[Fold], dict]:
    """Return the folds of one scheme and a JSON-able description for the split lock."""
    idx = np.arange(len(ann))
    groups = ann["gene_group"].astype(str).to_numpy()
    is_train = (ann["epel_split"] == "train").to_numpy()
    info: dict = {"type": scheme}
    if scheme == "S1":
        folds = [Fold("S1", 0, idx[is_train], idx[~is_train])]
        info.update(n_train=int(is_train.sum()), n_test=int((~is_train).sum()),
                    shared_groups=len(set(groups[is_train]) & set(groups[~is_train])))
    elif scheme == "S2":
        train_groups = set(groups[is_train])
        test = idx[~is_train & ~np.isin(groups, list(train_groups))]
        folds = [Fold("S2", 0, idx[is_train], test)]
        info.update(n_train=int(is_train.sum()), n_test=len(test), removed_test=int((~is_train).sum()) - len(test))
    elif scheme == "S3":
        y = ann["label"].to_numpy()
        ct = (ann["sbs6"] == "C>T").to_numpy()
        assign, attempt = greedy_group_folds(groups, y, ct, n_folds, seed, "S3")
        fold_of = np.array([assign[g] for g in groups])
        folds = [Fold("S3", f, idx[fold_of != f], idx[fold_of == f]) for f in range(n_folds)]
        info.update(
            n_folds=n_folds,
            attempt=attempt,
            group_to_fold=assign,
            fold_stats=[
                {"fold": f, "n": int((fold_of == f).sum()), "pi": float(y[fold_of == f].mean()),
                 "ct_share": float(ct[fold_of == f].mean())}
                for f in range(n_folds)
            ],
        )
    elif scheme == "S4":
        chrom = ann["chrom"].astype(str).to_numpy()
        tr, te = idx[np.isin(chrom, list(S4_TRAIN))], idx[np.isin(chrom, list(S4_TEST))]
        te = te[~np.isin(groups[te], list(set(groups[tr])))]
        folds = [Fold("S4", 0, tr, te)]
        info.update(train=["1-18"], test=sorted(S4_TEST), n_train=len(tr), n_test=len(te))
    else:
        raise SplitError(f"unknown scheme {scheme}")
    if scheme != "S1":
        audit_no_group_overlap(folds, groups)
    return folds, info


def audit_no_group_overlap(folds: list[Fold], groups: np.ndarray) -> None:
    for f in folds:
        shared = set(groups[f.train]) & set(groups[f.test])
        if shared:
            raise LeakageError(f"{f.scheme} fold {f.fold}: {len(shared)} gene groups on both sides")


def leakage_audit(ann: pd.DataFrame, folds_by_scheme: dict[str, list[Fold]], ref_windows_101: list[str],
                  w_overlap: int = 201) -> pd.DataFrame:
    """Per scheme/fold: shared gene groups, test variants whose W=201 window overlaps a training variant's
    window (|pos_i - pos_j| < 201 on the same chromosome), and test variants whose 101-bp ref window is
    identical to a training window. Reported for every scheme; expected > 0 only for S1."""
    groups = ann["gene_group"].astype(str).to_numpy()
    chrom = ann["chrom"].astype(str).to_numpy()
    pos = ann["pos"].to_numpy()
    rows = []
    for scheme, folds in folds_by_scheme.items():
        for f in folds:
            near = 0
            for c in np.unique(chrom[f.test]):
                tr = np.sort(pos[f.train][chrom[f.train] == c])
                te = pos[f.test][chrom[f.test] == c]
                if len(tr) == 0:
                    continue
                i = np.clip(np.searchsorted(tr, te), 1, len(tr)) if len(tr) > 1 else np.ones(len(te), int)
                left = tr[np.clip(i - 1, 0, len(tr) - 1)]
                right = tr[np.clip(i, 0, len(tr) - 1)]
                d = np.minimum(np.abs(te - left), np.abs(te - right))
                near += int((d < w_overlap).sum())
            train_w = {ref_windows_101[i] for i in f.train}
            dup = sum(ref_windows_101[i] in train_w for i in f.test)
            rows.append({"scheme": scheme, "fold": f.fold, "n_train": len(f.train), "n_test": len(f.test),
                         "shared_groups": len(set(groups[f.train]) & set(groups[f.test])),
                         "test_window_overlap_201": near, "test_duplicate_window_101": dup})
    return pd.DataFrame(rows)
