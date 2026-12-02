"""Streamlit demo: score synonymous SNVs with the spectral models and browse experiment results.

Run with ``eiipblind demo`` (or ``streamlit run src/eiipblind/demo_app.py``). Research use only.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from eiipblind.config import load_config, project_root, resolve  # noqa: E402
from eiipblind.constants import EIIP, SBS6  # noqa: E402
from eiipblind.encodings import CHANNELS, delta_v, encode  # noqa: E402
from eiipblind.genome import Annotation, Reference  # noqa: E402
from eiipblind.scoring import load_models, read_vcf, score_variants, window_spectra  # noqa: E402
from eiipblind.spectral import k_star  # noqa: E402

ROOT = project_root()
W = 101

st.set_page_config(page_title="When EIIP Goes Blind", layout="wide")
st.title("When EIIP Goes Blind")
st.caption("Spectral (Voss / Z-curve / EIIP) versus positional DNA features for synonymous driver ranking")
st.info("Scores are for research use. The real-data models use COSMIC recurrence as a proxy for driver status.")


# ------------------------------------------------------------------------------------------ sidebar
@st.cache_resource(show_spinner="Indexing reference FASTA…")
def get_reference(path: str) -> Reference:
    return Reference(Path(path))


@st.cache_resource(show_spinner="Parsing GTF. The first load can take a minute.")
def get_annotation(path: str) -> Annotation:
    return Annotation.from_gtf(Path(path), cache_dir=ROOT / "data" / "interim")


@st.cache_resource(show_spinner="Loading models…")
def get_models(path: str) -> dict:
    return load_models(Path(path))


with st.sidebar:
    st.header("Setup")
    profile = st.selectbox("Profile", ["synthetic", "epel"], help="Sets default genome and annotation paths.")
    try:
        cfg = load_config(ROOT / "configs" / "default.yaml", profile)
        fa_default = str(resolve(ROOT, cfg.paths.genome_fasta))
        gtf_default = str(resolve(ROOT, cfg.paths.annotation_gtf))
    except Exception as exc:  # noqa: BLE001 - shown to the user
        st.warning(f"Config problem: {exc}")
        fa_default = gtf_default = ""
    fasta = st.text_input("Reference FASTA", fa_default, key=f"fasta_{profile}")
    gtf = st.text_input("Annotation GTF", gtf_default, key=f"gtf_{profile}")
    model_root = ROOT / "models"
    model_dirs = sorted(
        (p.name for p in model_root.glob(f"*_{profile}") if p.is_dir() and any(p.glob("*.joblib"))),
        key=lambda name: (name != f"mvp_{profile}", name),
    )
    model_dir = st.selectbox("Trained models", model_dirs or ["No weights available. Train a model first."],
                             key=f"models_{profile}")
    st.markdown("---")
    st.caption("Training an experiment exports local weights for the demo.")

tab_score, tab_inspect, tab_results, tab_blind = st.tabs(
    ["Score variants", "Inspect a variant", "Experiment results", "Why EIIP goes blind"])

# ------------------------------------------------------------------------------------------ scoring
with tab_score:
    st.subheader("Score synonymous SNVs")
    st.write("Enter one variant per line as `chr pos ref alt` (GRCh37, 1-based, genomic strand), or upload a VCF "
             "(≤ 1,000 SNVs).")
    example = ""
    ex_path = ROOT / "data" / "synthetic" / "ids_test.tsv"
    if profile == "synthetic" and ex_path.is_file():
        ex = pd.read_csv(ex_path, sep="\t").head(8)
        example = "\n".join(f"{r[0]} {r[1]} {r[2]} {r[3]}" for r in ex.itertuples(index=False))
    text = st.text_area("Variants", value=example, height=160, key=f"variants_{profile}")
    up = st.file_uploader("…or upload a VCF / TSV", type=["vcf", "txt", "tsv"], key=f"upload_{profile}")
    score_key = f"scored_{profile}"
    score_setup = (fasta, gtf, model_dir)
    if st.button("Score", type="primary"):
        st.session_state.pop(score_key, None)
        try:
            raw = up.getvalue().decode("utf-8", "replace") if up is not None else text
            variants = read_vcf(raw)
            if variants.empty:
                st.warning("No SNVs found in the input.")
            elif not Path(fasta).is_file() or not Path(gtf).is_file():
                st.info("The reference genome for this profile is not bundled with the hosted demo. "
                        "Switch to the synthetic profile to score variants here, or run the demo locally "
                        "with the full data.")
            else:
                ref_g = get_reference(fasta)
                if profile == "epel":
                    ref_g.build_guard()
                ann_g = get_annotation(gtf)
                bundles = get_models(str(model_root / model_dir)) if model_dirs else {}
                st.session_state[score_key] = (score_setup, score_variants(variants, ref_g, ann_g, bundles, W))
        except Exception as exc:  # noqa: BLE001 - shown to the user
            st.error(str(exc))

    previous_setup, previous_result = st.session_state.get(score_key, (None, None))
    scored = previous_result if previous_setup == score_setup else None
    if scored is not None:
        for warning in scored.warnings:
            st.warning(warning)
        a = scored.ann
        cols = ["variant_key", "gene_name", "strand", "encoded", "sbs6", "codon_phase", "synonymous_any",
                "eiip_blind", "exclude_reason"]
        num = [c for c in a.columns if c.startswith(("dP_", "dSNR_", "score_"))]
        show = a[[c for c in cols if c in a.columns] + num]
        st.dataframe(show, width="stretch", hide_index=True)
        n_blind = int(a["eiip_blind"].sum())
        if n_blind:
            st.warning(f"{n_blind} variant(s) are encoded C↔T on the coding strand: |ΔEIIP| = 0.0005, so EIIP "
                       "features barely see them. Compare the Voss / Z-curve columns.")
        excl = a[a["exclude_reason"] != ""]
        if len(excl):
            st.info(f"{len(excl)} variant(s) not scored: " + ", ".join(sorted(set(excl['exclude_reason']))))
        if (~a["synonymous_any"].fillna(False).astype(bool) & (a["exclude_reason"] == "")).any():
            st.info("Some variants have no synonymous transcript in this annotation. "
                    "See the label lock for the corresponding training cohort counts.")
        st.download_button("Download table (CSV)", show.to_csv(index=False), "eiipblind_scores.csv")

# ------------------------------------------------------------------------------------------ inspect
with tab_inspect:
    if scored is None or not scored.ref_windows:
        st.info("Score some variants first.")
    else:
        good = scored.ann[scored.ann["exclude_reason"] == ""].reset_index(drop=True)
        i = st.selectbox("Variant", range(len(good)), format_func=lambda k: good.at[k, "variant_key"])
        r = good.iloc[i]
        ref_w, alt_w = scored.ref_windows[i], scored.alt_windows[i]
        h, k = (W - 1) // 2, k_star(W)
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Encoded (coding strand)", r["encoded"])
        c2.metric("Codon phase", int(r["codon_phase"]))
        c3.metric("ΔP Voss (sum)", f"{r['dP_voss_sum']:+.3f}")
        c4.metric("ΔP EIIP", f"{r['dP_eiip']:+.2e}")
        if r["eiip_blind"]:
            st.warning("EIIP-blind substitution: ΔEIIP = ±0.0005 at the centre base.")
        st.code(f"ref  …{ref_w[h - 15:h]}[{ref_w[h]}]{ref_w[h + 1:h + 16]}…\n"
                f"alt  …{alt_w[h - 15:h]}[{alt_w[h]}]{alt_w[h + 1:h + 16]}…", language=None)

        enc = st.radio("Encoding", ["voss", "zcurve", "eiip"], horizontal=True)
        pr, pa = window_spectra(ref_w, alt_w, enc)
        if enc == "voss":
            pr, pa = np.vstack([pr, pr.sum(0)]), np.vstack([pa, pa.sum(0)])
            chans = (*CHANNELS["voss"], "sum")
        else:
            chans = CHANNELS[enc]
        fig, axes = plt.subplots(1, len(chans), figsize=(3.2 * len(chans), 2.8), squeeze=False)
        f = np.arange(W // 2 + 1) / W
        for j, ch in enumerate(chans):
            ax = axes[0, j]
            ax.plot(f, pr[j, : W // 2 + 1], label="ref", lw=1)
            ax.plot(f, pa[j, : W // 2 + 1], label="alt", lw=1, alpha=0.8)
            ax.axvline(k / W, color="k", ls=":", lw=1)
            ax.set_title(f"{enc} {ch}: ΔP(k*) = {pa[j, k] - pr[j, k]:+.3g}", fontsize=9)
            ax.set_xlabel("frequency (cycles/base)", fontsize=8)
            ax.tick_params(labelsize=7)
        axes[0, 0].legend(fontsize=7)
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)
        st.caption(f"Power spectra of the {W}-bp coding-strand window. The dotted line marks bin {k} (f ≈ 1/3).")

        u_r, u_a = encode(ref_w, enc), encode(alt_w, enc)
        fig2, ax2 = plt.subplots(figsize=(10, 2.2))
        lo, hi = h - 20, h + 21
        for j, ch in enumerate(CHANNELS[enc]):
            ax2.step(range(lo, hi), u_r[j, lo:hi] + 2.5 * j, where="mid", lw=1, label=f"{ch} ref")
            ax2.step(range(lo, hi), u_a[j, lo:hi] + 2.5 * j, where="mid", lw=1, ls="--")
        ax2.axvline(h, color="r", lw=0.8)
        ax2.set_yticks([])
        ax2.set_title(f"{enc} encoding around the variant (solid = ref, dashed = alt)", fontsize=9)
        st.pyplot(fig2)
        plt.close(fig2)

# ------------------------------------------------------------------------------------------ results
with tab_results:
    res_root = ROOT / "results"
    runs = sorted(p.parent.relative_to(res_root).as_posix() for p in res_root.glob("*/*/VERDICT.md")) \
        if res_root.is_dir() else []
    if not runs:
        st.info("No results yet. Run `eiipblind run --profile synthetic --models lr`.")
    else:
        sel = st.selectbox("Experiment / profile", runs)
        d = res_root / sel
        verdict = (d / "VERDICT.md").read_text(encoding="utf-8")
        outcome = next((ln.replace("**", "").strip() for ln in verdict.splitlines() if ln.startswith("**")), "")
        if outcome.startswith("SUCCESS"):
            st.success(f"Outcome: {outcome}")
        else:
            st.info(f"Outcome: {outcome}")
        if (d / "comparisons.csv").is_file():
            comps = pd.read_csv(d / "comparisons.csv")
            if len(comps):
                st.markdown("**Pre-registered and exploratory comparisons (gene-block bootstrap)**")
                comps["significant"] = (comps["ci_low"] > 0) | (comps["ci_high"] < 0)
                columns = ["id", "model", "a", "b", "slice", "split", "delta", "ci_low", "ci_high", "n",
                           "significant", "preregistered"]
                st.dataframe(comps[[c for c in columns if c in comps]], hide_index=True, width="stretch")
        figs = [f for f in ("F1_delta_v", "F2_per_class_auprc", "F3_roc_pr", "F4_workflow", "F5_reliability")
                if (d / f"{f}.png").is_file()]
        for name in figs:
            st.image(str(d / f"{name}.png"), caption=name.replace("_", " "))
        if (d / "T1_ablation.csv").is_file():
            t1 = pd.read_csv(d / "T1_ablation.csv")
            st.markdown("**T1 ablation**")
            split = st.multiselect("Split", sorted(t1["split"].unique()), default=sorted(t1["split"].unique()))
            st.dataframe(t1[t1["split"].isin(split)], hide_index=True, width="stretch")
        for extra in ("T2_external.csv", "leakage_audit.csv", "class_counts.csv"):
            if (d / extra).is_file():
                with st.expander(extra):
                    st.dataframe(pd.read_csv(d / extra), hide_index=True, width="stretch")
        with st.expander("Full VERDICT.md"):
            st.markdown(verdict)

# ------------------------------------------------------------------------------------------ explainer
with tab_blind:
    st.subheader("Why EIIP goes blind on C↔T")
    st.write("EIIP maps each base to one number. C (0.1340) and T (0.1335) are almost equal, so a C→T change "
             "moves the EIIP signal by only 0.0005, about 1% of a G→A change. Voss and Z-curve encode bases as "
             "vectors, so every substitution changes the signal by the same amount.")
    rows = []
    for cls in SBS6:
        r_, a_ = cls.split(">")
        rows.append({"substitution": cls, "ΔEIIP": delta_v(r_, a_, "eiip")[0],
                     "ΔVoss (A,C,G,T)": tuple(int(v) for v in delta_v(r_, a_, "voss")),
                     "ΔZ (x,y,z)": tuple(int(v) for v in delta_v(r_, a_, "zcurve"))})
    st.dataframe(pd.DataFrame(rows), hide_index=True)
    fig3, ax3 = plt.subplots(figsize=(6, 2.6))
    ax3.bar(list(EIIP), list(EIIP.values()), color=["#4472c4", "#c0504d", "#9bbb59", "#c0504d"])
    ax3.set_ylim(0.07, 0.14)
    ax3.set_title("EIIP value per base (C and T nearly identical)", fontsize=9)
    st.pyplot(fig3)
    plt.close(fig3)
    st.markdown("The project tests period-3 spectral features against recurrence proxy labels under three encodings. "
                "The verdict rules define HONEST NEGATIVE when the spectral arms match their trivial baselines.")
