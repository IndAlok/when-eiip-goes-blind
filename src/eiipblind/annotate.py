"""Variant loading, transcript annotation, mutation classes, gene groups and window extraction."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from eiipblind.constants import EIIP_BLIND_ENCODED, EPEL_TEST_SHA256, EPEL_TRAIN_SHA256
from eiipblind.errors import ChecksumError, ConfigError
from eiipblind.genome import Annotation, Reference, Transcript
from eiipblind.hashing import sha256_file
from eiipblind.sequence import complement, is_synonymous, make_window, revcomp

ID_COLUMNS = ["chrom", "pos", "ref", "alt", "gene_symbol", "label"]
MAX_N_FRAC = 0.10


def read_ids(path: Path) -> pd.DataFrame:
    """Read an EPEL-format TSV (header; columns chr, pos, ref, alt, Gene name, label)."""
    df = pd.read_csv(path, sep="\t", header=0, dtype=str, keep_default_na=False)
    if df.shape[1] < 6:
        raise ConfigError(f"{path}: expected 6 tab-separated columns, found {df.shape[1]}")
    df = df.iloc[:, :6]
    df.columns = ID_COLUMNS
    df["chrom"] = df["chrom"].str.strip().str.replace(r"^chr", "", regex=True)
    df["pos"] = df["pos"].astype(int)
    df["ref"] = df["ref"].str.upper().str.strip()
    df["alt"] = df["alt"].str.upper().str.strip()
    df["label"] = df["label"].astype(int)
    ok = (
        df["ref"].isin(list("ACGT"))
        & df["alt"].isin(list("ACGT"))
        & (df["ref"] != df["alt"])
        & df["label"].isin([0, 1])
        & (df["pos"] > 0)
    )
    if not ok.all():
        raise ConfigError(f"{path}: {int((~ok).sum())} malformed rows")
    df["variant_key"] = df["chrom"] + "_" + df["pos"].astype(str) + "_" + df["ref"] + "_" + df["alt"]
    return df


def load_variants(train: Path, test: Path, verify_epel: bool = False) -> pd.DataFrame:
    """Pool the train/test ID lists with an ``epel_split`` column; keys must be unique."""
    if verify_epel:
        for p, exp in ((train, EPEL_TRAIN_SHA256), (test, EPEL_TEST_SHA256)):
            got = sha256_file(p)
            if got != exp:
                raise ChecksumError(f"{p}: SHA256 {got} != pinned EPEL value {exp}")
    a, b = read_ids(train), read_ids(test)
    a["epel_split"], b["epel_split"] = "train", "test"
    df = pd.concat([a, b], ignore_index=True)
    dup = df["variant_key"].duplicated()
    if dup.any():
        raise ConfigError(f"{int(dup.sum())} duplicate variant keys across train/test")
    return df


def sbs6_class(ref: str, alt: str) -> str:
    """Pyrimidine-collapsed SBS-6 class from the genomic call (``C>T`` includes genomic ``G>A``)."""
    if ref in "AG":
        ref, alt = complement(ref), complement(alt)
    return f"{ref}>{alt}"


def sbs96_label(left: str, ref: str, alt: str, right: str) -> str:
    if ref in "AG":
        left, right = complement(right), complement(left)
        ref, alt = complement(ref), complement(alt)
    return f"{left}[{ref}>{alt}]{right}"


def _codon(ref_g: Reference, tx: Transcript, start_offset: int) -> str | None:
    bases = []
    for o in range(start_offset, start_offset + 3):
        gp = tx.genomic_pos(o)
        if gp is None:
            return None
        b = ref_g.base(tx.chrom, gp)
        bases.append(complement(b) if tx.strand == "-" else b)
    return "".join(bases)


def _annotate_one(ref_g: Reference, ann: Annotation, chrom: str, pos: int, ref: str, alt: str) -> dict:
    out: dict = {"in_cds": False, "synonymous_any": False, "transcript_fallback": False}
    cands = ann.overlapping(chrom, pos)
    if not cands:
        return out
    chosen: dict | None = None
    first: dict | None = None
    for i, tx in enumerate(cands):
        off = tx.cds_offset(pos)
        if off is None:
            continue
        phase = (off - tx.frame0) % 3
        ref_c = complement(ref) if tx.strand == "-" else ref
        alt_c = complement(alt) if tx.strand == "-" else alt
        rec = {
            "in_cds": True,
            "transcript_id": tx.tx_id,
            "gene_id": tx.gene_id,
            "gene_name": tx.gene_name,
            "strand": tx.strand,
            "cds_pos": off,
            "codon_phase": phase,
            "ref_coding": ref_c,
            "alt_coding": alt_c,
            "incomplete_cds": tx.incomplete,
            "transcript_fallback": i > 0,
        }
        first = first or rec
        codon = _codon(ref_g, tx, off - phase)
        if codon is not None and codon[phase] == ref_c:
            alt_codon = codon[:phase] + alt_c + codon[phase + 1 :]
            if is_synonymous(codon, alt_codon):
                chosen = {**rec, "ref_codon": codon, "alt_codon": alt_codon, "synonymous_any": True}
                break
    if chosen is None:
        chosen = {**first, "transcript_fallback": False, "synonymous_any": False} if first else out
    return chosen


def annotate(df: pd.DataFrame, ref_g: Reference, ann: Annotation) -> pd.DataFrame:
    """Add transcript, strand, phase, synonymity, mutation classes and an ``exclude_reason``."""
    rows = []
    for chrom, pos, ref, alt in df[["chrom", "pos", "ref", "alt"]].itertuples(index=False):
        try:
            g = ref_g.base(chrom, pos)
            left, right = ref_g.base(chrom, pos - 1) or "N", ref_g.base(chrom, pos + 1) or "N"
        except KeyError:
            g, left, right = "", "N", "N"
        rec = {"genome_ref": g}
        if g != ref:
            rec["exclude_reason"] = "ref_mismatch"
        else:
            rec.update(_annotate_one(ref_g, ann, chrom, pos, ref, alt))
            rec["exclude_reason"] = "" if rec.get("in_cds") else "not_in_cds"
        rec["sbs6"] = sbs6_class(ref, alt)
        rec["sbs96"] = sbs96_label(left, ref, alt, right)
        rows.append(rec)
    fields = [
        "genome_ref", "in_cds", "transcript_id", "gene_id", "gene_name", "strand", "cds_pos", "codon_phase",
        "ref_coding", "alt_coding", "incomplete_cds", "transcript_fallback", "ref_codon", "alt_codon",
        "synonymous_any", "exclude_reason", "sbs6", "sbs96",
    ]
    out = pd.concat([df.reset_index(drop=True), pd.DataFrame.from_records(rows, columns=fields)], axis=1)
    for flag in ("in_cds", "synonymous_any", "transcript_fallback"):
        out[flag] = out[flag].eq(True)
    out["encoded"] = ""
    coding = out["in_cds"]
    out.loc[coding, "encoded"] = (
        out.loc[coding, "ref_coding"].astype("string") + ">" + out.loc[coding, "alt_coding"].astype("string")
    )
    out["eiip_blind"] = out["encoded"].isin(EIIP_BLIND_ENCODED)
    out["gene_group"] = gene_groups(out)
    return out


def gene_groups(df: pd.DataFrame) -> pd.Series:
    """Union-find over GENCODE gene_id and EPEL gene symbol so no grouping ambiguity can leak."""
    parent: dict[str, str] = {}

    def find(x: str) -> str:
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: str, b: str) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)

    gid = df.get("gene_id", pd.Series(index=df.index, dtype="string")).astype("string").fillna("")
    sym = df["gene_symbol"].fillna("")
    for g, s in zip(gid, sym, strict=True):
        if g and s:
            union("id:" + g, "sym:" + s)
        elif g:
            find("id:" + g)
        else:
            find("sym:" + s)
    return pd.Series(
        [find("id:" + g) if g else find("sym:" + s) for g, s in zip(gid, sym, strict=True)], index=df.index
    )


def extract_windows(df: pd.DataFrame, ref_g: Reference, w: int) -> tuple[list[str], list[str], np.ndarray]:
    """Coding-strand ref/alt windows of length ``w`` centred on each variant; returns N-counts too."""
    h = (w - 1) // 2
    refs, alts, ns = [], [], []
    for chrom, pos, strand, alt_c in df[["chrom", "pos", "strand", "alt_coding"]].itertuples(index=False):
        clen = ref_g.length(chrom)
        lo, hi = pos - h, pos + h
        seq = ref_g.fetch(chrom, lo, hi)
        win = make_window(seq, max(0, 1 - lo), max(0, hi - clen), strand, alt_c)
        refs.append(win.ref)
        alts.append(win.alt)
        ns.append(win.n_count)
    return refs, alts, np.asarray(ns)


def coding_trinucleotide(ref_window: str) -> str:
    h = (len(ref_window) - 1) // 2
    return ref_window[h - 1 : h + 2]


__all__ = [
    "MAX_N_FRAC",
    "annotate",
    "coding_trinucleotide",
    "extract_windows",
    "load_variants",
    "read_ids",
    "revcomp",
    "sbs6_class",
    "sbs96_label",
]
