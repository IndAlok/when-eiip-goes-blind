"""End-to-end experiment: variants -> annotation -> windows -> features -> splits -> models -> verdict."""

from __future__ import annotations

import json
import platform
import time
from dataclasses import dataclass
from importlib.metadata import version
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import pandas as pd

from eiipblind.annotate import MAX_N_FRAC, annotate, extract_windows, load_variants
from eiipblind.config import Comparison, Config, Experiment, current_git_commit, resolve, resolved_yaml, run_id
from eiipblind.constants import SBS6
from eiipblind.errors import ConfigError, LeakageError, PrivacyError
from eiipblind.evaluation import BootstrapError, Cmp, Evidence, decide_verdict, gene_block_bootstrap, slice_masks, slice_metrics
from eiipblind.features import arm_spec, build_feature_table, read_epel_features
from eiipblind.genome import Annotation, Reference
from eiipblind.hashing import sha256_file, sha256_text
from eiipblind.models import fit_nested, model_seed, score
from eiipblind.report import (
    class_counts,
    f1_delta_v,
    f2_per_class,
    f3_roc_pr,
    f4_workflow,
    f5_reliability,
    now_ist,
    read_epel_scores,
    read_epsmic_scores,
    t1_ablation,
    t2_external,
    write_label_lock,
    write_verdict,
)
from eiipblind.scoring import export_models
from eiipblind.seeds import derive_seed, set_global_seed
from eiipblind.splits import S3_DEVIATION, leakage_audit, make_folds

VERDICT_PCS = ("PC1", "PC1A", "PC2", "PC3", "PC4V", "PC4Z", "PC7")
S2_CONFIRM = {"PC1": "PC8_1", "PC2": "PC8_2", "PC3": "PC8_3"}
F2_ARMS = ("B_voss", "S_eiip", "S_voss", "S_zcurve", "D_onehot")


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


@dataclass
class Prepared:
    ann: pd.DataFrame  # retained variants, row order = feature row order
    windows: dict[int, tuple[list[str], list[str]]]
    exclusions: dict[str, int]
    retained_flags: dict[str, int]
    audit_refs: list[str]


def prepare(cfg: Config, exp: Experiment, root: Path) -> Prepared:
    """Load, annotate and window the variants; drop excluded rows identically for every arm."""
    p = cfg.paths
    df = load_variants(resolve(root, p.ids_train), resolve(root, p.ids_test), cfg.verify_epel_checksums)  # type: ignore[arg-type]
    log(f"loaded {len(df)} variants ({int(df['label'].sum())} positive)")
    ref_g = Reference(resolve(root, p.genome_fasta))  # type: ignore[arg-type]
    if cfg.build_guard:
        ref_g.build_guard()
    cache = resolve(root, p.data_dir) / "interim"  # type: ignore[operator]
    gtf = Annotation.from_gtf(resolve(root, p.annotation_gtf), cache_dir=cache)  # type: ignore[arg-type]
    log(f"annotation: {len(gtf.transcripts)} protein-coding transcripts")
    ann = annotate(df, ref_g, gtf)
    counts = ann["exclude_reason"].value_counts()
    exclusions = {reason: int(counts.get(reason, 0)) for reason in ("ref_mismatch", "not_in_cds", "n_frac_gt_10pct")}
    ann = ann[ann["exclude_reason"] == ""].reset_index(drop=True)

    windows: dict[int, tuple[list[str], list[str]]] = {}
    too_many_n = np.zeros(len(ann), dtype=bool)
    for w in sorted(set(exp.windows)):
        r, a, n = extract_windows(ann, ref_g, w)
        windows[w] = (r, a)
        too_many_n |= n > MAX_N_FRAC * w
    if too_many_n.any():
        exclusions["n_frac_gt_10pct"] = int(too_many_n.sum())
        keep = ~too_many_n
        ann = ann[keep].reset_index(drop=True)
        windows = {w: ([s for s, k in zip(r, keep, strict=True) if k], [s for s, k in zip(a, keep, strict=True) if k])
                   for w, (r, a) in windows.items()}
    retained_flags = {
        "not_synonymous_any_kept": int((~ann["synonymous_any"].astype(bool)).sum()),
        "transcript_fallback_kept": int(ann["transcript_fallback"].astype(bool).sum()),
    }
    if ann.empty:
        raise ConfigError("no variants survived annotation and window filtering")
    audit_refs = windows[101][0] if 101 in windows else extract_windows(ann, ref_g, 101)[0]
    log(f"retained {len(ann)} variants. Exclusions: {exclusions}. Retained flags: {retained_flags}")
    return Prepared(ann, windows, exclusions, retained_flags, audit_refs)


def _verdict_comparisons(exp: Experiment) -> list[Comparison]:
    """Read comparisons, keeping the S2 confirmation defaults for older experiment files."""
    comps = {c.id: c for c in exp.all_comparisons()}
    if "S2" in exp.splits:
        for pc, s2id in S2_CONFIRM.items():
            if pc in comps and s2id not in comps:
                c = comps[pc]
                comps[s2id] = c.model_copy(update={"id": s2id, "split": "S2"})
    return list(comps.values())


def private_run_dir(root: Path, run_dir: Path, public_out: Path, *private_files: Path) -> None:
    """Protect per-variant output from appearing in a public result or source directory."""
    checkout = root.resolve()
    private_roots = (checkout / "runs", checkout / "data" / "private")
    public = public_out.resolve()
    if public.is_relative_to(run_dir.resolve()):
        raise PrivacyError("the public results directory must be separate from private run output")
    for path in (run_dir, *private_files, *(run_dir / f for f in (
        "resolved_config.yaml", "run_settings.json", "split_lock.json", "predictions.csv",
    ))):
        dest = path.resolve()
        if dest.is_relative_to(public) or (
            dest.is_relative_to(checkout) and not any(dest.is_relative_to(p) for p in private_roots)
        ):
            raise PrivacyError(f"private run output must be in runs/, data/private/, or outside the checkout: {path}")


def _forest_checkpoint_dir(
    root: Path, run_dir: Path, cfg: Config, exp: Experiment, ids_sha: dict[str, str]
) -> Path:
    """Keep interrupted fits tied to the exact data, code and numerical environment."""
    files = sorted(Path(__file__).parent.glob("*.py"))
    files.extend(root / p for p in (cfg.paths.genome_fasta, cfg.paths.annotation_gtf))
    if "A_epelfile" in exp.arms and cfg.paths.epel_features:
        files.append(root / cfg.paths.epel_features)
    versions = [version(name) for name in ("numpy", "scipy", "scikit-learn", "pandas", "joblib")]
    digest = sha256_text("\n".join([
        platform.machine(), platform.python_version(), *versions, ids_sha["train"], ids_sha["test"],
        *(sha256_file(path) for path in files),
    ]))
    return run_dir / "forest-checkpoints" / digest


def _load_forest_checkpoint(path: Path, rows: np.ndarray) -> tuple[np.ndarray, str] | None:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        scores = np.asarray(data["scores"], dtype=float)
        params = data["params"]
        if (np.array_equal(data["rows"], rows) and scores.shape == rows.shape
                and ((0 <= scores) & (scores <= 1)).all() and isinstance(params, dict)):
            return scores, json.dumps(params)
    except (OSError, KeyError, ValueError, TypeError):
        return None
    return None


def _save_forest_checkpoint(path: Path, rows: np.ndarray, scores: np.ndarray, params: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with NamedTemporaryFile(mode="w", dir=path.parent, encoding="utf-8", delete=False) as handle:
            temporary = Path(handle.name)
            json.dump({"rows": rows.tolist(), "scores": scores.tolist(), "params": json.loads(params)}, handle)
        temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def run_experiment(
    cfg: Config,
    exp: Experiment,
    root: Path,
    models: list[str] | None = None,
    bootstrap_b: int | None = None,
    export: bool = True,
) -> Path:
    """Run every arm × window × model × split on identical splits; write results and the verdict."""
    t0 = time.time()
    set_global_seed(exp.seed)
    commit = current_git_commit(root)
    model_names = [m for m in exp.models if models is None or m in models]
    if not model_names:
        raise ConfigError("no models selected")
    b_reps = bootstrap_b if bootstrap_b is not None else exp.bootstrap.B
    if b_reps < 1:
        raise ConfigError("bootstrap replicates must be positive")
    rid = run_id(cfg, exp, commit, model_names, b_reps)
    run_dir = resolve(root, cfg.paths.runs_dir) / rid  # type: ignore[operator]
    out = resolve(root, cfg.paths.results_dir) / exp.experiment / cfg.profile  # type: ignore[operator]
    private_run_dir(root, run_dir, out)
    run_dir.mkdir(parents=True, exist_ok=True)
    out.mkdir(parents=True, exist_ok=True)
    (run_dir / "resolved_config.yaml").write_text(resolved_yaml(cfg, exp), encoding="utf-8")
    (run_dir / "run_settings.json").write_text(
        json.dumps({"models": model_names, "bootstrap": b_reps, "export": export}, indent=2) + "\n", encoding="utf-8")
    log(f"run {rid}: experiment={exp.experiment} profile={cfg.profile} models={model_names} B={b_reps}")

    prep = prepare(cfg, exp, root)
    ann = prep.ann
    y = ann["label"].to_numpy()
    groups = ann["gene_group"].astype(str).to_numpy()
    ct = (ann["sbs6"] == "C>T").to_numpy()

    split_info: dict[str, dict] = {}
    folds_by_scheme = {}
    for s in exp.splits:
        folds_by_scheme[s], split_info[s] = make_folds(ann, s, exp.seed, exp.outer_folds)
        log(f"split {s}: {[(len(f.train), len(f.test)) for f in folds_by_scheme[s]]}")
    (run_dir / "split_lock.json").write_text(json.dumps(split_info, indent=1, sort_keys=True), encoding="utf-8")
    audit = leakage_audit(ann, folds_by_scheme, prep.audit_refs)
    audit.to_csv(out / "leakage_audit.csv", index=False)
    leaky = audit[(audit["scheme"] != "S1") & ((audit["test_window_overlap_201"] > 0)
                                               | (audit["test_duplicate_window_101"] > 0))]
    if len(leaky):
        raise LeakageError(f"unexpected window overlap or duplication in a gene-disjoint split. "
                           f"See {out / 'leakage_audit.csv'}")

    ids_sha = {k: sha256_file(resolve(root, getattr(cfg.paths, f"ids_{k}"))) for k in ("train", "test")}  # type: ignore[arg-type]
    write_label_lock(out / "LABEL_LOCK.md", ann, prep.exclusions, prep.retained_flags, exp.label_source, ids_sha,
                     synthetic=cfg.profile == "synthetic")

    epel_feats = None
    if "A_epelfile" in exp.arms:
        if not cfg.paths.epel_features:
            raise ConfigError("arm A_epelfile needs paths.epel_features")
        epel_feats = read_epel_features(resolve(root, cfg.paths.epel_features))  # type: ignore[arg-type]

    # ------------------------------------------------------------------ train and predict
    forest_dir = _forest_checkpoint_dir(root, run_dir, cfg, exp, ids_sha) if "rf" in model_names else None
    forest_paths = []
    preds: list[pd.DataFrame] = []
    for w in exp.windows:
        table = build_feature_table(ann, *prep.windows[w], [a for a in exp.arms if a != "A_epelfile"] or ["A_site"])
        if epel_feats is not None:
            table = table.join(epel_feats, how="left")
        for arm in exp.arms:
            spec = arm_spec(arm, w)
            x = table[list(spec.columns)].to_numpy(dtype=float)
            for m in model_names:
                for scheme, folds in folds_by_scheme.items():
                    for f in folds:
                        seed = model_seed(exp.seed, arm, m, str(w), scheme, str(f.fold))
                        checkpoint, saved = None, None
                        if m == "rf" and forest_dir is not None:
                            checkpoint = forest_dir / f"{w}-{sha256_text(arm)}-{scheme}-{f.fold}.json"
                            private_run_dir(root, run_dir, out, checkpoint.parent, checkpoint)
                            forest_paths.append(checkpoint)
                            saved = _load_forest_checkpoint(checkpoint, f.test)
                        if saved is None:
                            fit = fit_nested(x[f.train], y[f.train], groups[f.train], ct[f.train], m, exp.models[m],
                                             seed, spec.columns, spec.residual, exp.inner_folds)
                            values = score(fit.model, x[f.test])
                            params = json.dumps(fit.params, default=str)
                            if checkpoint is not None:
                                _save_forest_checkpoint(checkpoint, f.test, values, params)
                        else:
                            values, params = saved
                            log(f"W={w} {arm:<18} {m}: restored {scheme} fold {f.fold}")
                        preds.append(pd.DataFrame({
                            "row": f.test, "arm": arm, "w": w, "model": m, "split": scheme, "fold": f.fold,
                            "score": values, "params": params,
                        }))
                log(f"W={w} {arm:<18} {m}: done ({time.time() - t0:.0f}s)")
    pred = pd.concat(preds, ignore_index=True)
    pred["variant_key"] = ann["variant_key"].to_numpy()[pred["row"]]
    pred["label"] = y[pred["row"]]
    pred.to_csv(run_dir / "predictions.csv", index=False)  # private (runs/ is git-ignored)

    # ------------------------------------------------------------------ metrics per slice
    masks = slice_masks(ann)
    mrows = []
    for (arm, w, m, s), g in pred.groupby(["arm", "w", "model", "split"], sort=True):
        rows = g["row"].to_numpy()
        for sl in exp.slices:
            mk = masks[sl][rows]
            mrows.append({"arm": arm, "w": w, "model": m, "split": s, "slice": sl,
                          **slice_metrics(y[rows][mk], g["score"].to_numpy()[mk], exp.min_slice_n)})
    metrics = pd.DataFrame(mrows)

    # ------------------------------------------------------------------ comparisons (gene-block bootstrap)
    def scores_for(arm: str, w: int, m: str, s: str) -> pd.Series | None:
        g = pred[(pred["arm"] == arm) & (pred["w"] == w) & (pred["model"] == m) & (pred["split"] == s)]
        return None if g.empty else g.set_index("row")["score"].sort_index()

    crow = []
    planned = _verdict_comparisons(exp)
    configured = {(c.id, c.model) for c in planned}
    exploratory = [c.model_copy(update={"model": m, "preregistered": False})
                   for c in planned if c.model == exp.headline_model
                   for m in model_names if (c.id, m) not in configured]
    for c in [*planned, *exploratory]:
        sa, sb = scores_for(c.a, c.w, c.model, c.split), scores_for(c.b, c.w, c.model, c.split)
        if sa is None or sb is None:
            continue
        rows = sa.index.to_numpy()
        mk = masks[c.slice][rows]
        r = rows[mk]
        if len(r) == 0 or y[r].min() == y[r].max():
            continue
        res = gene_block_bootstrap(y[r], sa.to_numpy()[mk], sb.reindex(rows).to_numpy()[mk], groups[r],
                                   b=b_reps, seed=derive_seed(exp.seed, "boot", c.id),
                                   max_redraw_frac=exp.bootstrap.max_redraw_frac, level=exp.bootstrap.level)
        stats = {k: v for k, v in res.items() if k != "b"}
        crow.append({**c.model_dump(), **stats, "b_reps": res["b"], "n": len(r), "pi": float(y[r].mean())})
        log(f"{c.id}: {c.a} vs {c.b} [{c.slice}, {c.split}, {c.model}] delta={res['delta']:+.4f} "
            f"CI=[{res['ci_low']:+.4f}, {res['ci_high']:+.4f}]")
    comps = pd.DataFrame(crow)
    if comps.empty:
        comps = pd.DataFrame(columns=[*Comparison.model_fields, "delta", "ci_low", "ci_high", "b_reps",
                                      "redraws", "n", "pi", "frac_le_zero"])

    # ------------------------------------------------------------------ per-class single-model CIs (F2 + verdict)
    pw, ps, hm = exp.primary_window, exp.primary_split, exp.headline_model
    figure_model = hm if hm in model_names else model_names[0]
    pc_rows = []
    for arm in [a for a in F2_ARMS if a in exp.arms]:
        sa = scores_for(arm, pw, figure_model, ps)
        if sa is None:
            continue
        rows = sa.index.to_numpy()
        for sl in ["overall", *SBS6]:
            mk = masks[sl][rows]
            r = rows[mk]
            rec = {"arm": arm, "slice": sl, "n": len(r), "pi": float(y[r].mean()) if len(r) else np.nan,
                   "auprc": np.nan, "ci_low": np.nan, "ci_high": np.nan}
            if len(r) and y[r].min() != y[r].max():
                try:
                    res = gene_block_bootstrap(y[r], sa.to_numpy()[mk], None, groups[r], b=b_reps,
                                               seed=derive_seed(exp.seed, "boot", "single", arm, sl),
                                               max_redraw_frac=exp.bootstrap.max_redraw_frac,
                                               level=exp.bootstrap.level)
                    rec.update(auprc=res["delta"], ci_low=res["ci_low"], ci_high=res["ci_high"])
                except BootstrapError:  # Small slices can produce too many single-class resamples.
                    rec["auprc"] = float(slice_metrics(y[r], sa.to_numpy()[mk], 1)["auprc"])
            pc_rows.append(rec)
    per_class = pd.DataFrame(pc_rows, columns=["arm", "slice", "n", "pi", "auprc", "ci_low", "ci_high"])

    # ------------------------------------------------------------------ verdict
    if hm in model_names:
        outcome, rule, deviations = _verdict(comps[comps["model"] == hm], per_class, ann, exp)
    else:
        outcome, rule, deviations = "NOT EVALUABLE", f"the pre-registered verdict requires {hm}", []
    metrics.to_csv(out / "metrics.csv", index=False)
    comps.to_csv(out / "comparisons.csv", index=False)
    per_class.to_csv(out / "per_class_auprc.csv", index=False)
    t1_ablation(metrics, comps).to_csv(out / "T1_ablation.csv", index=False)
    pd.Series(prep.exclusions, name="count").rename_axis("reason").to_csv(out / "exclusions.csv")
    pd.Series(prep.retained_flags, name="count").rename_axis("flag").to_csv(out / "retained_flags.csv")
    header = {
        "Date (IST)": now_ist(),
        "Git commit": commit,
        "Run ID": rid,
        "Profile": cfg.profile,
        "Label source": exp.label_source,
        "Experiment": exp.experiment,
        "n / n+ / π": f"{len(y)} / {int(y.sum())} / {y.mean():.4f}",
        "Primary": f"split {ps}, model {hm}, W = {pw}, bootstrap B = {b_reps}",
        "Models run": ", ".join(model_names),
        "Per-class figures model": figure_model,
    }
    if "S3" in exp.splits:
        deviations.append(S3_DEVIATION)
    if b_reps != exp.bootstrap.B:
        deviations.append(f"bootstrap B = {b_reps} instead of the pre-registered {exp.bootstrap.B}")
    if cfg.profile == "synthetic":
        deviations.append("The synthetic verdict checks recovery of a planted signal in fixture data.")
    write_verdict(out / "VERDICT.md", outcome, rule, comps, per_class, header, deviations)

    # ------------------------------------------------------------------ figures
    f1_delta_v(out)
    if len(per_class):
        f2_per_class(per_class, out)
    curves = {}
    for arm in [a for a in F2_ARMS if a in exp.arms]:
        sa = scores_for(arm, pw, figure_model, ps)
        if sa is not None:
            curves[arm] = (y[sa.index.to_numpy()], sa.to_numpy())
    if curves:
        f3_roc_pr(curves, out)
    f4_workflow(out)
    best = metrics[(metrics["slice"] == "overall") & (metrics["split"] == ps) & (metrics["w"] == pw)]
    best = best[best["model"].isin(["lr", "rf", "lgbm"])].sort_values("auprc", ascending=False).head(1)
    if len(best):
        b0 = best.iloc[0]
        sa = scores_for(b0["arm"], pw, b0["model"], ps)
        if sa is not None:
            f5_reliability(y[sa.index.to_numpy()], sa.to_numpy(), f"{b0['arm']} ({b0['model']})", out)

    # ------------------------------------------------------------------ T2 and class counts
    external = {}
    if cfg.paths.epel_scores:
        sp = resolve(root, cfg.paths.epel_scores)
        if sp is not None and sp.is_file():
            external["E_epel_full"] = read_epel_scores(sp)
    if cfg.paths.epel_dir:
        epel_dir = resolve(root, cfg.paths.epel_dir)
        tool_scores = epel_dir / "plot" / "cosmictest4toos_scores.txt"
        if tool_scores.is_file():
            external["E_epsmic"] = read_epsmic_scores(tool_scores)
    t2_external(ann, folds_by_scheme, external).to_csv(out / "T2_external.csv", index=False)
    class_counts(ann).to_csv(out / "class_counts.csv", index=False)
    # ------------------------------------------------------------------ export headline models for the demo
    if export and hm in model_names:
        mdir = resolve(root, cfg.paths.models_dir) / f"{exp.experiment}_{cfg.profile}"  # type: ignore[operator]
        saved = export_models(ann, prep.windows[pw], exp, mdir,
                              {"run_id": rid, "profile": cfg.profile, "experiment": exp.experiment,
                               "label_source": exp.label_source, "git_commit": commit})
        log(f"exported {len(saved)} {hm} models to {mdir}")
    elif export:
        log(f"model export requires the headline model {hm}")
    for checkpoint in forest_paths:
        checkpoint.unlink(missing_ok=True)
    log(f"VERDICT: {outcome} - {rule}")
    log(f"results in {out} ({time.time() - t0:.0f}s)")
    return out


def _verdict(comps: pd.DataFrame, per_class: pd.DataFrame, ann: pd.DataFrame,
             exp: Experiment) -> tuple[str, str, list[str]]:
    deviations: list[str] = []
    by_id = {r.id: Cmp(r.delta, r.ci_low, r.ci_high) for r in comps.itertuples(index=False)}
    missing = [k for k in VERDICT_PCS if k not in by_id] + [v for v in S2_CONFIRM.values() if v not in by_id]
    ct_rows = per_class[per_class["slice"] == "C>T"].set_index("arm")
    missing += [a for a in ("S_eiip", "S_voss", "S_zcurve") if a not in ct_rows.index]
    if missing:
        return "NOT EVALUABLE", f"missing comparisons: {', '.join(sorted(set(missing)))}", deviations
    ct = (ann["sbs6"] == "C>T").to_numpy()
    y = ann["label"].to_numpy()
    vs_b = {r.a: Cmp(r.delta, r.ci_low, r.ci_high) for r in comps.itertuples(index=False)
            if r.id.startswith("PC5_") and r.split == exp.primary_split}
    ev = Evidence(
        pc={k: by_id[k] for k in VERDICT_PCS},
        pc_s2={k: by_id[v] for k, v in S2_CONFIRM.items()},
        n_ct=int(ct.sum()),
        pi_ct=float(y[ct].mean()) if ct.any() else float("nan"),
        auprc_ct={a: (float(ct_rows.at[a, "auprc"]), float(ct_rows.at[a, "ci_low"]), float(ct_rows.at[a, "ci_high"]))
                  for a in ("S_eiip", "S_voss", "S_zcurve")},
        vs_b=vs_b,
    )
    outcome, rule = decide_verdict(ev)
    return outcome, rule, deviations
