"""Public aggregate tables, label lock, verdict and figures F1 through F5."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from eiipblind.constants import SBS6
from eiipblind.encodings import delta_v

IST = timezone(timedelta(hours=5, minutes=30))

PREREGISTERED_BLOCKS = """### SUCCESS (claim spectral encodings help)

Either of these rules can yield SUCCESS.

1. PC1 has a positive 95% interval on S3, PC1A's upper bound reaches zero or higher, and PC1 has a positive point estimate on S2.
2. PC2, PC3, PC4V or PC4Z has a positive 95% interval on the S3 C>T slice, with at least 30 variants and a positive S2 confirmation. PC4V and PC4Z compare with A_site on S3. Their S2 confirmations use PC2 and PC3, respectively, which compare with spectral EIIP.

### PARTIAL SUCCESS

On C>T, EIIP AUPRC is at most 0.05 above prevalence or trails the best alternative spectral arm by at least 0.05. That arm's 95% lower bound exceeds prevalence and the slice has at least 30 variants.

### HONEST NEGATIVE (still a valid course project)

The exploratory PC5 comparisons are the sole input to this rule. Each interval must cover zero and each absolute point estimate must be at most 0.02.
"""

HONEST_CLAIMS = """- The project evaluates period-3 DNA spectral changes under three encodings and reports whether rankings differ by substitution class.
- Real-data labels use COSMIC recurrence as a proxy, with r ≥ 7 for positives and r = 1 for negatives.
- The results address ranking performance under the stated splits and baselines.
"""

RELATED_WORK = """- EPEL used positional EIIP to rank synonymous cancer variants.
- Cadet et al. used Fourier spectra of encoded amino acid sequences to study how mutations affect protein activity in iSAR. [BMC Bioinformatics 19, 382 (2018)](https://doi.org/10.1186/s12859-018-2407-8).
- The scores and features are for research use.
"""

INTERPRETATION = {
    "SUCCESS": (
        "A pre-registered success rule fired under gene-grouped evaluation, and the confirmatory S2 split "
        "agrees in sign. The gain measures ranking performance against the stated baselines on proxy labels."
    ),
    "PARTIAL SUCCESS": (
        "EIIP spectral features lose signal on C>T while Voss or Z-curve retain it. The evidence concerns "
        "an encoding difference on that substitution class."
    ),
    "HONEST NEGATIVE": (
        "Period-3 / SNR deltas for single-nucleotide synonymous variants carry no detectable extra "
        "information beyond {Δv, codon phase, local ref P(1/3)} under gene-grouped evaluation."
    ),
    "INCONCLUSIVE": (
        "No pre-registered pattern was met. Confidence intervals and point estimates do not support either a "
        "positive or a clean negative reading, so no claim is made."
    ),
    "NOT EVALUABLE": (
        "The pre-registered rules require the headline model and the listed comparisons at the primary "
        "window, including the S2 confirmations."
    ),
}


def _fmt(x: float) -> str:
    return "" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.4f}"


def t1_ablation(metrics: pd.DataFrame, comps: pd.DataFrame) -> pd.DataFrame:
    """Rows = arm × window × model × split; AUPRC/AUROC overall, C>T and nonC>T, n, ΔAUPRC vs B."""
    piv = metrics.pivot_table(index=["arm", "w", "model", "split"], columns="slice", values="auprc")
    base = metrics[metrics["slice"] == "overall"].set_index(["arm", "w", "model", "split"])
    t1 = pd.DataFrame({
        "AUPRC": base["auprc"],
        "AUROC": base["auroc"],
        "AUPRC_C>T": piv.get("C>T"),
        "AUPRC_nonC>T": piv.get("nonC>T"),
        "n": base["n"],
        "pi": base["pi"],
    }).reset_index()
    t1["encoding"] = t1["arm"].str.split("_").str[-1]
    t1["feature_type"] = t1["arm"].str.split("_").str[0]
    vs_b = comps[comps["b"].str.startswith("B_") & (comps["slice"] == "overall")]
    vs_b = vs_b.rename(columns={"a": "arm", "delta": "dAUPRC_vs_B", "ci_low": "ci_low_vs_B",
                                "ci_high": "ci_high_vs_B"})
    t1 = t1.merge(vs_b[["arm", "w", "model", "split", "dAUPRC_vs_B", "ci_low_vs_B", "ci_high_vs_B"]]
                  .drop_duplicates(["arm", "w", "model", "split"]),
                  on=["arm", "w", "model", "split"], how="left")
    cols = ["arm", "encoding", "feature_type", "w", "model", "split", "AUPRC", "AUROC", "AUPRC_C>T",
            "AUPRC_nonC>T", "n", "pi", "dAUPRC_vs_B", "ci_low_vs_B", "ci_high_vs_B"]
    return t1[cols].sort_values(["split", "w", "model", "arm"]).reset_index(drop=True)


def write_verdict(
    path: Path,
    outcome: str,
    rule: str,
    comps: pd.DataFrame,
    per_class: pd.DataFrame,
    header: dict[str, str],
    deviations: list[str],
) -> None:
    lines = ["# Verdict for When EIIP Goes Blind", ""]
    lines += [f"- {k}: {v}" for k, v in header.items()]
    lines += ["", "## Outcome", "", f"**{outcome}**. {rule}", "", "## Pre-registered rules", "", PREREGISTERED_BLOCKS,
              "## Evidence table", "",
              "| ID | Model | A | B | slice | split | ΔAUPRC | 95% CI | B | redraws | n | π | significant | pre-registered |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in comps.itertuples(index=False):
        sig = "yes" if r.ci_low > 0 or r.ci_high < 0 else "no"
        lines.append(
            f"| {r.id} | {r.model} | {r.a} | {r.b} | {r.slice} | {r.split} | {r.delta:+.4f} | "
            f"[{r.ci_low:+.4f}, {r.ci_high:+.4f}] | {r.b_reps} | {r.redraws} | {r.n} | {r.pi:.3f} | {sig} | "
            f"{'yes' if r.preregistered else 'no'} |"
        )
    if len(per_class):
        model = header["Per-class figures model"]
        lines += ["", f"**Per-class AUPRC for {model} at the primary split and window**", "",
                  "| arm | slice | AUPRC | 95% CI | n_c | π_c |", "|---|---|---|---|---|---|"]
        for r in per_class.itertuples(index=False):
            lines.append(f"| {r.arm} | {r.slice} | {_fmt(r.auprc)} | [{_fmt(r.ci_low)}, {_fmt(r.ci_high)}] | "
                         f"{r.n} | {_fmt(r.pi)} |")
    lines += ["", "## Deviations", ""] + ([f"- {d}" for d in deviations] or ["None"])
    lines += ["", "## Scope", "", HONEST_CLAIMS, "## Related work", "", RELATED_WORK,
              "## Interpretation", "", INTERPRETATION[outcome], ""]
    path.write_text("\n".join(lines), encoding="utf-8", newline="\n")


def now_ist() -> str:
    return datetime.now(IST).isoformat(timespec="seconds")


# ------------------------------------------------------------------------------------------ figures
def _plt():  # type: ignore[no-untyped-def]
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


def f1_delta_v(out: Path) -> pd.DataFrame:
    """|Δv| heatmap by SBS-6 class (coding-strand pyrimidine form) from the constants."""
    rows: dict[str, list[float]] = {}
    labels = [*(f"Voss {b}" for b in "ACGT"), *(f"Z {a}" for a in "xyz"), "EIIP", "|Δv| Voss", "|Δv| Z"]
    for lab in labels:
        rows[lab] = []
    for cls in SBS6:
        r, a = cls.split(">")
        v, z, e = delta_v(r, a, "voss"), delta_v(r, a, "zcurve"), delta_v(r, a, "eiip")
        vals = [*np.abs(v), *np.abs(z), abs(e[0]), float(np.linalg.norm(v)), float(np.linalg.norm(z))]
        for lab, x in zip(labels, vals, strict=True):
            rows[lab].append(float(x))
    df = pd.DataFrame(rows, index=list(SBS6)).T
    plt = _plt()
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), gridspec_kw={"width_ratios": [7, 6]})
    top = df.drop(index="EIIP")
    axes[0].imshow(top.to_numpy(), cmap="viridis", aspect="auto")
    axes[0].set_xticks(range(6), SBS6)
    axes[0].set_yticks(range(len(top)), top.index)
    axes[0].set_title("|Δv| for Voss and Z-curve")
    for i in range(len(top)):
        for j in range(6):
            axes[0].text(j, i, f"{top.iat[i, j]:.2f}", ha="center", va="center", color="w", fontsize=7)
    axes[1].bar(SBS6, df.loc["EIIP"], color="#c0504d")
    axes[1].set_title("|ΔEIIP| (C>T and T>C ≈ 0.0005)")
    axes[1].set_yscale("log")
    fig.tight_layout()
    fig.savefig(out / "F1_delta_v.png", dpi=150)
    plt.close(fig)
    return df


def f2_per_class(per_class: pd.DataFrame, out: Path) -> None:
    plt = _plt()
    slices = ["overall", *SBS6]
    arms = list(dict.fromkeys(per_class["arm"]))
    fig, ax = plt.subplots(figsize=(11, 4.5))
    width = 0.8 / max(len(arms), 1)
    for k, arm in enumerate(arms):
        d = per_class[per_class["arm"] == arm].set_index("slice").reindex(slices)
        x = np.arange(len(slices)) + (k - (len(arms) - 1) / 2) * width
        ax.bar(x, d["auprc"], width, label=arm)
        has_interval = d["ci_low"].notna() & d["ci_high"].notna()
        lo, hi = d.loc[has_interval, "ci_low"], d.loc[has_interval, "ci_high"]
        ax.errorbar(x[has_interval.to_numpy()], (lo + hi) / 2, yerr=(hi - lo) / 2,
                    fmt="none", ecolor="black", capsize=2)
    pis = per_class.drop_duplicates("slice").set_index("slice").reindex(slices)["pi"]
    for i, p in enumerate(pis):
        ax.hlines(p, i - 0.45, i + 0.45, colors="k", linestyles="dashed", linewidth=1)
    ax.set_xticks(range(len(slices)), slices)
    ax.set_ylabel("AUPRC (gene-bootstrap 95% CI). Dashed = π_c")
    ax.set_ylim(0, 1)
    ax.legend(ncol=len(arms), fontsize=8, loc="upper center")
    fig.tight_layout()
    fig.savefig(out / "F2_per_class_auprc.png", dpi=150)
    plt.close(fig)


def f3_roc_pr(curves: dict[str, tuple[np.ndarray, np.ndarray]], out: Path) -> None:
    from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score, roc_curve

    plt = _plt()
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 4.5))
    pi = None
    for arm, (y, s) in curves.items():
        fpr, tpr, _ = roc_curve(y, s)
        pr, rc, _ = precision_recall_curve(y, s)
        a1.plot(fpr, tpr, label=f"{arm} (AUROC {roc_auc_score(y, s):.3f})")
        a2.plot(rc, pr, label=f"{arm} (AUPRC {average_precision_score(y, s):.3f})")
        pi = y.mean()
    a1.plot([0, 1], [0, 1], "k:", linewidth=1)
    if pi is not None:
        a2.axhline(pi, color="k", linestyle=":", linewidth=1, label=f"π = {pi:.3f}")
    a1.set(xlabel="FPR", ylabel="TPR", title="ROC (overall)")
    a2.set(xlabel="Recall", ylabel="Precision", title="PR (overall)", ylim=(0, 1))
    a1.legend(fontsize=7)
    a2.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out / "F3_roc_pr.png", dpi=150)
    plt.close(fig)


def f4_workflow(out: Path) -> None:
    """Workflow schematic in pipeline order."""
    plt = _plt()
    steps = ["Variants and labels", "Annotate variants", "Coding-strand\nwindows", "Splits and\nleakage audit",
             "Label lock", "Spectral and\nbaseline features", "Model fitting", "Rank held-out variants",
             "Metrics and\nbootstrap intervals", "Verdict, tables\nand figures"]
    fig, ax = plt.subplots(figsize=(12, 3.2))
    ax.set_xlim(0, 5 * 2.4)
    ax.set_ylim(0, 2.6)
    ax.axis("off")
    for i, s in enumerate(steps):
        row, col = divmod(i, 5)
        col = col if row == 0 else 4 - col  # snake layout
        x, yv = 0.15 + col * 2.4, 1.5 - row * 1.25
        ax.add_patch(plt.Rectangle((x, yv), 2.0, 0.85, facecolor="#e8eef7", edgecolor="#2f5597", lw=1.2))
        ax.text(x + 1.0, yv + 0.42, s, ha="center", va="center", fontsize=8)
        if i < len(steps) - 1:
            nrow, ncol = divmod(i + 1, 5)
            ncol = ncol if nrow == 0 else 4 - ncol
            if nrow == row:
                dx = 0.35 if ncol > col else -0.35
                sx = x + (2.0 if ncol > col else 0.0)
                ax.annotate("", xy=(sx + dx, yv + 0.42), xytext=(sx, yv + 0.42),
                            arrowprops={"arrowstyle": "->", "color": "#2f5597"})
            else:
                ax.annotate("", xy=(x + 1.0, yv - 0.4), xytext=(x + 1.0, yv),
                            arrowprops={"arrowstyle": "->", "color": "#2f5597"})
    fig.tight_layout()
    fig.savefig(out / "F4_workflow.png", dpi=150)
    plt.close(fig)


def f5_reliability(y: np.ndarray, p: np.ndarray, label: str, out: Path, bins: int = 10) -> None:
    """Reliability diagram with equal-frequency bins (uncalibrated model probabilities)."""
    plt = _plt()
    order = np.argsort(p, kind="stable")
    chunks = np.array_split(order, bins)
    mp = [p[c].mean() for c in chunks if len(c)]
    fy = [y[c].mean() for c in chunks if len(c)]
    fig, ax = plt.subplots(figsize=(4.8, 4.5))
    ax.plot([0, 1], [0, 1], "k:", linewidth=1)
    ax.plot(mp, fy, "o-", color="#2f5597")
    ax.set(xlabel="mean predicted probability", ylabel="observed positive fraction",
           title=f"F5 reliability - {label}", xlim=(0, 1), ylim=(0, 1))
    fig.tight_layout()
    fig.savefig(out / "F5_reliability.png", dpi=150)
    plt.close(fig)


EXTERNAL_TOOLS = ("E_epel_full", "E_silva", "E_trap", "E_synvep", "E_preddsmc", "E_epsmic")
EXTERNAL_NOTES = {
    "E_epel_full": "Published EPEL test scores from the full feature stack. S1 shares genes with training.",
    "E_silva": "Needs scores from the SilVA hg19 VCF pipeline and its reference feature data.",
    "E_trap": "Needs an hg19 TraP score download indexed by position and allele.",
    "E_synvep": "Needs synVep scores for hg19 VCF calls and a rule for combining transcript scores.",
    "E_preddsmc": "Needs PredDSMC scores for these calls or the fitted predictor and its 20 input features.",
    "E_epsmic": "Uses the published EPEL consensus test subset. AUPRC depends on this subset's prevalence.",
}


def _read_score_column(path: Path, column: str) -> pd.Series:
    df = pd.read_csv(path, sep=r"\s+", dtype={"chr": str, "pos": str})
    key = df["chr"].str.replace(r"^chr", "", regex=True) + "_" + df["pos"] + "_" + df["ref"] + "_" + df["alt"]
    return pd.Series(df[column].astype(float).to_numpy(), index=key)


def read_epel_scores(path: Path) -> pd.Series:
    """EPEL final test scores (``chr pos ref alt score``), indexed by variant key."""
    return _read_score_column(path, "score")


def read_epsmic_scores(path: Path) -> pd.Series:
    """Published epSMic scores from EPEL's consensus test table."""
    return _read_score_column(path, "epSMic")


def t2_external(ann: pd.DataFrame, folds_by_scheme: dict, external: dict[str, pd.Series]) -> pd.DataFrame:
    """External scores as single-score rankers on S1/S2 test sets; tools without scores print 'not run'."""
    from sklearn.metrics import average_precision_score, roc_auc_score

    rows = []
    y = ann["label"].to_numpy()
    keys = ann["variant_key"].to_numpy()
    for tool in EXTERNAL_TOOLS:
        for scheme in ("S1", "S2"):
            if scheme not in folds_by_scheme:
                continue
            test = folds_by_scheme[scheme][0].test
            s = external.get(tool)
            if s is None:
                rows.append({"tool": tool, "split": scheme, "status": "not run", "n_overlap": 0,
                             "pi_overlap": "", "AUPRC": "not run", "AUROC": "not run",
                             "note": EXTERNAL_NOTES[tool]})
                continue
            sc = s.reindex(keys[test]).to_numpy()
            ok = ~np.isnan(sc)
            yy = y[test][ok]
            good = ok.sum() > 0 and 0 < yy.sum() < len(yy)
            rows.append({"tool": tool, "split": scheme, "status": "ok" if good else "missing",
                         "n_overlap": int(ok.sum()),
                         "pi_overlap": f"{yy.mean():.4f}" if ok.any() else "",
                         "AUPRC": f"{average_precision_score(yy, sc[ok]):.4f}" if good else "",
                         "AUROC": f"{roc_auc_score(yy, sc[ok]):.4f}" if good else "",
                         "note": EXTERNAL_NOTES[tool]})
    return pd.DataFrame(rows, columns=["tool", "split", "status", "n_overlap", "pi_overlap", "AUPRC", "AUROC", "note"])


def class_counts(ann: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for part, mask in (("train", ann["epel_split"] == "train"), ("test", ann["epel_split"] == "test"),
                       ("pooled", pd.Series(True, index=ann.index))):
        d = ann[mask]
        for cls in [*SBS6, "eiip_blind"]:
            m = d["eiip_blind"] if cls == "eiip_blind" else d["sbs6"] == cls
            rows.append({"set": part, "class": cls, "n": int(m.sum()), "n_pos": int(d.loc[m, "label"].sum()),
                         "pi": float(d.loc[m, "label"].mean()) if m.any() else float("nan")})
    return pd.DataFrame(rows)


def write_label_lock(path: Path, ann: pd.DataFrame, exclusions: dict[str, int], retained_flags: dict[str, int],
                     label_source: str, ids_sha: dict[str, str], *, synthetic: bool = False) -> None:
    y = ann["label"]
    tr, te = ann["epel_split"] == "train", ann["epel_split"] == "test"
    blind = ann["eiip_blind"].astype(bool)
    first_synonymous = ann["synonymous_any"].astype(bool) & ~ann["transcript_fallback"].astype(bool)
    cls = ", ".join(f"{c}: {int((ann['sbs6'] == c).sum())}" for c in SBS6)
    phase = ", ".join(f"p={p}: {int((ann['codon_phase'] == p).sum())}" for p in range(3))
    lines = [
        "# LABEL_LOCK",
        "- Lock version: 1",
        f"- Locked at (IST): {now_ist()}",
        f"- Label path: {label_source}",
        "- Genome build: synthetic GRCh37-style fixture" if synthetic else "- Genome build: GRCh37 / hg19",
        "- Label rule: fixture generator plants a spectral signal and provides permuted labels for a null check."
        if synthetic else "- Label rule: COSMIC recurrence r >= 7 for positives and r = 1 for negatives.",
        f"- Exclusions: {exclusions['ref_mismatch']} reference mismatches, {exclusions['not_in_cds']} outside "
        f"coding sequence and {exclusions['n_frac_gt_10pct']} with more than 10% N in a window.",
        f"- Counts: N = {len(ann)}, N+ = {int(y.sum())}, N- = {int((1 - y).sum())}, pi = {y.mean():.4f} "
        f"(train {y[tr].mean():.4f}, test {y[te].mean():.4f})",
        f"- Mutation classes (SBS-6): {cls}",
        f"- Encoded EIIP-blind subset (encoded C>T or T>C): n = {int(blind.sum())}, "
        f"pi = {y[blind].mean() if blind.any() else float('nan'):.4f}",
        f"- Codon phase: {phase}",
        f"- Retained: {int(first_synonymous.sum())} synonymous in the "
        f"first-ranked transcript, {retained_flags['transcript_fallback_kept']} using a fallback transcript "
        f"and {retained_flags['not_synonymous_any_kept']} with no synonymous transcript.",
        f"- Train ID list SHA256: {ids_sha['train']}",
        f"- Test ID list SHA256: {ids_sha['test']}",
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8", newline="\n")
