"""hg19 reference access (with the GRCh37 build guard) and GENCODE CDS transcript models."""

from __future__ import annotations

import gzip
import pickle
import re
import tempfile
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from eiipblind.constants import HG19_CHR1_LENGTH
from eiipblind.errors import BuildGuardError, MissingArtifactError
from eiipblind.hashing import verify_sha256


class Reference:
    """Random access to a FASTA through pyfaidx; accepts ``1``/``chr1`` style chromosome names."""

    def __init__(self, path: Path) -> None:
        from pyfaidx import Fasta

        if not path.is_file():
            raise MissingArtifactError(f"reference FASTA not found: {path}")
        self.path = path
        self.fa = Fasta(str(path), as_raw=True, sequence_always_upper=True, rebuild=False)
        self._names = set(self.fa.keys())

    def name(self, chrom: str) -> str:
        c = str(chrom)
        bare = c[3:] if c.lower().startswith("chr") else c
        for cand in (c, "chr" + bare, bare, "chrM" if bare in {"M", "MT"} else ""):
            if cand in self._names:
                return cand
        raise KeyError(f"chromosome {chrom!r} not in {self.path.name}")

    def length(self, chrom: str) -> int:
        return len(self.fa[self.name(chrom)])

    def fetch(self, chrom: str, start: int, end: int) -> str:
        """1-based inclusive slice, clipped to the chromosome."""
        n = self.name(chrom)
        start = max(start, 1)
        end = min(end, len(self.fa[n]))
        return "" if end < start else str(self.fa[n][start - 1 : end])

    def base(self, chrom: str, pos: int) -> str:
        return self.fetch(chrom, pos, pos)

    def build_guard(self) -> None:
        """Stop unless chr1 has the GRCh37 length (hg38 chr1 is 248,956,422)."""
        try:
            n = self.length("1")
        except KeyError as exc:
            raise BuildGuardError(f"{self.path} has no chr1; cannot confirm GRCh37") from exc
        if n != HG19_CHR1_LENGTH:
            raise BuildGuardError(f"chr1 length {n} != {HG19_CHR1_LENGTH}: {self.path} is not hg19/GRCh37")


_ATTR = re.compile(r'(\w+) "([^"]*)"')


@dataclass
class Transcript:
    """A protein-coding transcript's CDS: segments in transcript (5'->3') order."""

    tx_id: str
    gene_id: str
    gene_name: str
    chrom: str
    strand: str
    tags: frozenset[str]
    segments: list[tuple[int, int]] = field(default_factory=list)
    frame0: int = 0

    @property
    def cds_len(self) -> int:
        return sum(e - s + 1 for s, e in self.segments)

    @property
    def incomplete(self) -> bool:
        return bool({"cds_start_NF", "cds_end_NF"} & self.tags) or (self.cds_len - self.frame0) % 3 != 0

    def rank_key(self) -> tuple[int, int, int, int, int, str]:
        """Locked selection order: complete CDS, MANE_Select, Ensembl_canonical, APPRIS, longest, id."""
        appris = 9
        for i in range(1, 6):
            if f"appris_principal_{i}" in self.tags:
                appris = i
                break
        return (
            int(self.incomplete),
            0 if "MANE_Select" in self.tags else 1,
            0 if "Ensembl_canonical" in self.tags else 1,
            appris,
            -self.cds_len,
            self.tx_id,
        )

    def cds_offset(self, pos: int) -> int | None:
        """0-based offset of genomic ``pos`` in the spliced CDS (transcript orientation)."""
        off = 0
        for s, e in self.segments:
            if s <= pos <= e:
                return off + (pos - s if self.strand == "+" else e - pos)
            off += e - s + 1
        return None

    def genomic_pos(self, offset: int) -> int | None:
        """Inverse of :meth:`cds_offset`."""
        if offset < 0:
            return None
        for s, e in self.segments:
            n = e - s + 1
            if offset < n:
                return s + offset if self.strand == "+" else e - offset
            offset -= n
        return None


class Annotation:
    """Protein-coding CDS models with a simple per-chromosome interval lookup."""

    def __init__(self, transcripts: list[Transcript]) -> None:
        self.transcripts = transcripts
        by_chrom: dict[str, list[tuple[int, int, int]]] = defaultdict(list)
        for i, tx in enumerate(transcripts):
            for s, e in tx.segments:
                by_chrom[_bare(tx.chrom)].append((s, e, i))
        self._idx = {
            c: (np.array([r[0] for r in rows]), np.array([r[1] for r in rows]), np.array([r[2] for r in rows]))
            for c, rows in by_chrom.items()
        }

    def overlapping(self, chrom: str, pos: int) -> list[Transcript]:
        idx = self._idx.get(_bare(chrom))
        if idx is None:
            return []
        s, e, t = idx
        hits = np.unique(t[(s <= pos) & (e >= pos)])
        return sorted((self.transcripts[i] for i in hits), key=Transcript.rank_key)

    @classmethod
    def from_gtf(cls, path: Path, cache_dir: Path | None = None) -> Annotation:
        if not path.is_file():
            raise MissingArtifactError(f"annotation GTF not found: {path}")
        cache = None
        if cache_dir is not None:
            st = path.stat()
            cache = cache_dir / f"{path.name}.{st.st_size}.{int(st.st_mtime)}.cds.pkl"
            if cache.is_file():
                with cache.open("rb") as fh:
                    return cls(pickle.load(fh))
        txs = parse_gtf_cds(path)
        if cache is not None:
            cache.parent.mkdir(parents=True, exist_ok=True)
            with cache.open("wb") as fh:
                pickle.dump(txs, fh)
        return cls(txs)


def _bare(chrom: str) -> str:
    return chrom[3:] if chrom.lower().startswith("chr") else chrom


def parse_gtf_cds(path: Path) -> list[Transcript]:
    """Read CDS rows of protein-coding genes/transcripts from a (gzipped) GENCODE GTF."""
    opener = gzip.open if path.suffix == ".gz" else open
    txs: dict[str, Transcript] = {}
    frames: dict[str, list[tuple[int, int, int]]] = defaultdict(list)
    with opener(path, "rt", encoding="utf-8") as fh:  # type: ignore[operator]
        for line in fh:
            if "\tCDS\t" not in line or line.startswith("#"):
                continue
            f = line.rstrip("\n").split("\t")
            if len(f) < 9 or f[2] != "CDS":
                continue
            attrs: dict[str, str] = {}
            tags: set[str] = set()
            for k, v in _ATTR.findall(f[8]):
                if k == "tag":
                    tags.add(v)
                else:
                    attrs.setdefault(k, v)
            if attrs.get("gene_type") != "protein_coding" or attrs.get("transcript_type") != "protein_coding":
                continue
            tid = attrs["transcript_id"]
            if tid not in txs:
                txs[tid] = Transcript(
                    tx_id=tid,
                    gene_id=attrs.get("gene_id", "").split(".")[0],
                    gene_name=attrs.get("gene_name", ""),
                    chrom=f[0],
                    strand=f[6],
                    tags=frozenset(tags),
                )
            frame = int(f[7]) if f[7] in {"0", "1", "2"} else 0
            frames[tid].append((int(f[3]), int(f[4]), frame))
    for tid, tx in txs.items():
        segs = sorted(frames[tid], key=lambda r: r[0], reverse=tx.strand == "-")
        tx.segments = [(s, e) for s, e, _ in segs]
        tx.frame0 = segs[0][2]
    return list(txs.values())


def download(url: str, out: Path, expected_sha256: str, decompress_gz: bool = False) -> Path:
    """Verify existing files and check new downloads before moving them into place."""
    import shutil
    import urllib.request

    if out.is_file():
        verify_sha256(out, expected_sha256)
        return out
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as scratch:
        tmp = Path(scratch) / out.name
        with urllib.request.urlopen(url) as resp, tmp.open("wb") as dst:  # noqa: S310 - fixed https URLs
            if decompress_gz:
                with gzip.GzipFile(fileobj=resp) as src:
                    shutil.copyfileobj(src, dst, length=1 << 20)
            else:
                shutil.copyfileobj(resp, dst, length=1 << 20)
        verify_sha256(tmp, expected_sha256)
        tmp.replace(out)
    return out
