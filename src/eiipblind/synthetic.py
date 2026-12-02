"""Synthetic genome, GTF and EPEL-format variant lists with a planted spectral signal (offline runs).

Genes carry codon-biased CDSs (so period-3 structure exists) on both strands, split into three exons.
Candidate variants are synonymous substitutions; the label is a noisy threshold on the coding-strand
Voss ΔP at W = 101 plus a gene random effect, so spectral arms should beat the trivial baseline. A second
pair of ID files carries permuted (null) labels.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from eiipblind.constants import GLOBAL_SEED
from eiipblind.seeds import derive_seed
from eiipblind.sequence import GENETIC_CODE, complement, is_synonymous, revcomp
from eiipblind.spectral import spectral_deltas_batch

CHROMS = ("1", "2", "3", "7", "12", "19", "20", "21", "22", "X")
SENSE = [c for c, aa in GENETIC_CODE.items() if aa != "*"]


def _rand_seq(rng: np.random.Generator, n: int) -> str:
    return "".join(rng.choice(list("ACGT"), size=n))


def generate(out: Path, seed: int = GLOBAL_SEED, genes_per_chrom: int = 30, variants_per_gene: int = 6,
             w_signal: int = 101) -> dict[str, int]:
    rng = np.random.default_rng(derive_seed(seed, "synthetic"))
    weights = rng.dirichlet(np.full(len(SENSE), 0.6))
    weights *= np.array([3.0 if c[2] in "GC" else 1.0 for c in SENSE])
    weights /= weights.sum()
    out.mkdir(parents=True, exist_ok=True)

    fasta: dict[str, str] = {}
    gtf: list[str] = []
    cands: list[dict] = []
    gnum = 0
    for chrom in CHROMS:
        parts = [_rand_seq(rng, 2000)]
        cursor = 2000
        for _ in range(genes_per_chrom):
            gnum += 1
            gid, tid, gname = f"ENSGSYN{gnum:08d}.1", f"ENSTSYN{gnum:08d}.1", f"SYN{gnum:04d}"
            n_codons = int(rng.integers(150, 260))
            body = "".join(rng.choice(SENSE, size=n_codons - 2, p=weights))
            cds = "ATG" + body + "TAA"
            strand = "+" if rng.random() < 0.5 else "-"
            cuts = sorted(rng.choice(np.arange(60, len(cds) - 60), size=2, replace=False))
            exons_cds = [cds[: cuts[0]], cds[cuts[0] : cuts[1]], cds[cuts[1] :]]
            introns = [_rand_seq(rng, int(rng.integers(150, 400))) for _ in range(2)]
            # Build the gene on the coding strand, then orient on the genome.
            pieces, seg_coding = [], []
            off = 0
            for k, ex in enumerate(exons_cds):
                seg_coding.append((off, off + len(ex) - 1))
                pieces.append(ex)
                off += len(ex)
                if k < 2:
                    pieces.append(introns[k])
                    off += len(introns[k])
            gene_coding = "".join(pieces)
            glen = len(gene_coding)
            gstart = cursor + 1  # 1-based genomic start of the gene span
            gene_genomic = gene_coding if strand == "+" else revcomp(gene_coding)
            parts.append(gene_genomic)
            cursor += glen
            # Exon/CDS genomic coordinates and GTF rows (CDS excludes nothing; stop kept inside for simplicity).
            seg_g = []
            for a, b in seg_coding:
                if strand == "+":
                    seg_g.append((gstart + a, gstart + b))
                else:
                    seg_g.append((gstart + glen - 1 - b, gstart + glen - 1 - a))
            attrs = (f'gene_id "{gid}"; transcript_id "{tid}"; gene_type "protein_coding"; gene_name "{gname}"; '
                     f'transcript_type "protein_coding"; tag "Ensembl_canonical";')
            span = (min(s for s, _ in seg_g), max(e for _, e in seg_g))
            gtf.append(f"chr{chrom}\tSYN\tgene\t{span[0]}\t{span[1]}\t.\t{strand}\t.\t{attrs}")
            gtf.append(f"chr{chrom}\tSYN\ttranscript\t{span[0]}\t{span[1]}\t.\t{strand}\t.\t{attrs}")
            done = 0
            for s, e in seg_g:
                frame = (3 - done % 3) % 3
                gtf.append(f"chr{chrom}\tSYN\texon\t{s}\t{e}\t.\t{strand}\t.\t{attrs}")
                gtf.append(f"chr{chrom}\tSYN\tCDS\t{s}\t{e}\t.\t{strand}\t{frame}\t{attrs}")
                done += e - s + 1
            # Sample all synonymous single-base candidates in the sense codons used here. Most
            # change the third base. Some leucine and arginine codons allow a first-base change.
            # The standard code gives no single-base synonymous change at the second base here.
            cds_to_gene = [i for a, b in seg_coding for i in range(a, b + 1)]
            sites = []
            for ci in range(1, n_codons - 1):
                codon = cds[3 * ci : 3 * ci + 3]
                for p in range(3):
                    for alt in "ACGT":
                        if alt != codon[p] and is_synonymous(codon, codon[:p] + alt + codon[p + 1 :]):
                            sites.append((3 * ci + p, alt))
            pick = rng.choice(len(sites), size=min(variants_per_gene, len(sites)), replace=False)
            for j in pick:
                cpos, alt_c = sites[j]
                gi = cds_to_gene[cpos]
                gpos = gstart + gi if strand == "+" else gstart + glen - 1 - gi
                ref_c = cds[cpos]
                cands.append({"chrom": chrom, "pos": gpos, "ref": ref_c if strand == "+" else complement(ref_c),
                              "alt": alt_c if strand == "+" else complement(alt_c), "gene": gname,
                              "strand": strand, "gnum": gnum, "ref_c": ref_c, "alt_c": alt_c})
            spacer = int(rng.integers(500, 1500))
            parts.append(_rand_seq(rng, spacer))
            cursor += spacer
        parts.append(_rand_seq(rng, 2000))
        fasta[chrom] = "".join(parts)

    # Planted signal: coding-strand Voss ΔP (summed) at W = w_signal, plus a gene effect and noise.
    h = (w_signal - 1) // 2
    refs, alts = [], []
    for c in cands:
        g = fasta[c["chrom"]][c["pos"] - 1 - h : c["pos"] + h]
        win = g if c["strand"] == "+" else revcomp(g)
        assert win[h] == c["ref_c"]
        refs.append(win)
        alts.append(win[:h] + c["alt_c"] + win[h + 1 :])
    dp = spectral_deltas_batch(refs, alts, "voss").delta_p[:, 4]
    z = (dp - dp.mean()) / (dp.std() + 1e-12)
    gene_eff = rng.normal(0, 0.5, size=gnum + 1)
    latent = 1.2 * z + gene_eff[[c["gnum"] for c in cands]] + rng.normal(0, 1.0, size=len(cands))
    labels = (latent > np.median(latent)).astype(int)
    null = rng.permutation(labels)

    # Like EPEL: mostly gene-disjoint test genes (15%), plus part of another 10% of genes shared with train.
    gene_of = np.array([c["gnum"] for c in cands])
    genes = rng.permutation(np.unique(gene_of))
    n15, n10 = int(0.15 * len(genes)), int(0.10 * len(genes))
    is_test = np.isin(gene_of, genes[:n15])
    shared = np.flatnonzero(np.isin(gene_of, genes[n15 : n15 + n10]))
    is_test[rng.choice(shared, size=len(shared) // 3, replace=False)] = True

    with (out / "genome.fa").open("w", encoding="utf-8", newline="\n") as fh:
        for chrom, seq in fasta.items():
            fh.write(f">chr{chrom}\n")
            for i in range(0, len(seq), 60):
                fh.write(seq[i : i + 60] + "\n")
    for stale in out.glob("genome.fa.fai"):
        stale.unlink()
    (out / "annotation.gtf").write_text("##description: synthetic GRCh37-style fixture\n" + "\n".join(gtf) + "\n",
                                        encoding="utf-8", newline="\n")
    header = "chr\tpos\tref\talt\tGene name\tlabel\n"
    for name, labs in (("ids", labels), ("ids_null", null)):
        for split, mask in (("train", ~is_test), ("test", is_test)):
            rows = [f"{c['chrom']}\t{c['pos']}\t{c['ref']}\t{c['alt']}\t{c['gene']}\t{lab}"
                    for c, lab, m in zip(cands, labs, mask, strict=True) if m]
            (out / f"{name}_{split}.tsv").write_text(header + "\n".join(rows) + "\n", encoding="utf-8", newline="\n")
    return {"genes": gnum, "variants": len(cands), "test": int(is_test.sum()), "positives": int(labels.sum())}
