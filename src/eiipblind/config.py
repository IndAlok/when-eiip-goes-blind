"""Configuration: profile YAML (data paths) and experiment YAML (arms, splits, models, comparisons).

Loading order (later wins): ``configs/default.yaml``, then the profile YAML, then ``--set`` overrides.
"""

from __future__ import annotations

import copy
import subprocess
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from eiipblind.constants import GLOBAL_SEED, PROFILES
from eiipblind.errors import ConfigError
from eiipblind.hashing import sha256_text


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class PathsConfig(_Strict):
    """Input/output locations; relative paths resolve against the project root."""

    data_dir: str = "data"
    runs_dir: str = "runs"
    results_dir: str = "results"
    epel_dir: str | None = None
    genome_fasta: str
    annotation_gtf: str
    ids_train: str
    ids_test: str
    epel_features: str | None = None
    epel_scores: str | None = None
    models_dir: str = "models"


class Config(_Strict):
    """Resolved project configuration."""

    profile: str
    seed: int = GLOBAL_SEED
    build_guard: bool = True
    verify_epel_checksums: bool = False
    paths: PathsConfig

    @field_validator("profile")
    @classmethod
    def _known_profile(cls, v: str) -> str:
        if v not in PROFILES:
            raise ValueError(f"unknown profile {v!r}; expected one of {', '.join(PROFILES)}")
        return v


class ModelSpec(_Strict):
    grid: dict[str, list[Any]] = Field(default_factory=dict)
    fixed: dict[str, Any] = Field(default_factory=dict)


class Comparison(_Strict):
    id: str
    a: str
    b: str
    slice: str = "overall"
    split: str = "S3"
    w: int = 101
    model: str = "lr"
    preregistered: bool = False


class BootstrapSpec(_Strict):
    B: int = 2000
    level: float = 0.95
    max_redraw_frac: float = 0.10


class Experiment(_Strict):
    """One experiment: every arm is trained on identical splits."""

    experiment: str
    label_source: str = "epel_A"
    seed: int = GLOBAL_SEED
    windows: list[int]
    primary_window: int = 101
    splits: list[str]
    primary_split: str = "S3"
    models: dict[str, ModelSpec]
    headline_model: str = "lr"
    inner_folds: int = 5
    outer_folds: int = 5
    arms: list[str]
    slices: list[str]
    min_slice_n: int = 30
    bootstrap: BootstrapSpec = Field(default_factory=BootstrapSpec)
    comparisons: list[Comparison] = Field(default_factory=list)
    expand_vs_b: list[str] = Field(default_factory=list)

    def all_comparisons(self) -> list[Comparison]:
        """Pre-registered comparisons plus the exploratory ``S_enc`` / ``SB_enc`` vs ``B_enc`` expansion."""
        out = list(self.comparisons)
        w, split, model = self.primary_window, self.primary_split, self.headline_model
        for enc in self.expand_vs_b:
            for kind in ("S", "SB"):
                a, b = f"{kind}_{enc}", f"B_{enc}"
                if a in self.arms and b in self.arms:
                    out.append(Comparison(id=f"PC5_{kind}_{enc}", a=a, b=b, split=split, w=w, model=model))
        return out


def _read_yaml(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise ConfigError(f"config file not found: {path}")
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    except yaml.YAMLError as exc:
        raise ConfigError(f"invalid YAML in {path}: {exc}") from exc
    if not isinstance(data, dict):
        raise ConfigError(f"{path} must contain a mapping at top level")
    return data


def deep_merge(base: Mapping[str, Any], update: Mapping[str, Any]) -> dict[str, Any]:
    out = copy.deepcopy(dict(base))
    for key, value in update.items():
        if isinstance(value, Mapping) and isinstance(out.get(key), Mapping):
            out[key] = deep_merge(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


def apply_overrides(data: dict[str, Any], overrides: Sequence[str]) -> dict[str, Any]:
    """Apply ``dotted.key=value`` overrides; values are parsed as YAML."""
    out = copy.deepcopy(data)
    for item in overrides:
        key, sep, raw = item.partition("=")
        keys = key.strip().split(".")
        if not sep or not all(keys):
            raise ConfigError(f"override must look like dotted.key=value, got {item!r}")
        node = out
        for k in keys[:-1]:
            node = node.setdefault(k, {})
            if not isinstance(node, dict):
                raise ConfigError(f"override {item!r}: {k!r} is not a section")
        node[keys[-1]] = yaml.safe_load(raw)
    return out


def load_config(
    path: Path | str = Path("configs/default.yaml"),
    profile: str | None = None,
    overrides: Sequence[str] = (),
) -> Config:
    path = Path(path)
    data = _read_yaml(path)
    chosen = profile or data.get("profile")
    if chosen not in PROFILES:
        raise ConfigError(f"unknown profile {chosen!r}; expected one of {', '.join(PROFILES)}")
    data["profile"] = chosen
    data = deep_merge(data, _read_yaml(path.parent / "profiles" / f"{chosen}.yaml"))
    data = apply_overrides(data, overrides)
    try:
        return Config.model_validate(data)
    except ValidationError as exc:
        raise ConfigError(f"invalid configuration:\n{exc}") from exc


def load_experiment(path: Path | str, overrides: Sequence[str] = ()) -> Experiment:
    data = apply_overrides(_read_yaml(Path(path)), overrides)
    try:
        exp = Experiment.model_validate(data)
    except ValidationError as exc:
        raise ConfigError(f"invalid experiment {path}:\n{exc}") from exc
    if exp.primary_window not in exp.windows:
        raise ConfigError("primary_window must be one of windows")
    unknown = {s for s in exp.splits if s not in {"S1", "S2", "S3", "S4"}}
    if unknown:
        raise ConfigError(f"unknown split schemes: {sorted(unknown)}")
    return exp


def resolved_yaml(*models: BaseModel) -> str:
    """Deterministic YAML of one or more resolved configs."""
    return "---\n".join(
        yaml.safe_dump(m.model_dump(mode="json"), sort_keys=True, default_flow_style=False) for m in models
    )


def run_id(cfg: Config, exp: Experiment, git_commit: str, models: list[str], bootstrap: int) -> str:
    settings = yaml.safe_dump({"models": models, "bootstrap": bootstrap}, sort_keys=True)
    return sha256_text(resolved_yaml(cfg, exp) + git_commit + "\n" + settings)[:12]


def current_git_commit(root: Path | None = None) -> str:
    try:
        dirty = subprocess.run(
            ["git", "--no-optional-locks", "status", "--porcelain", "--untracked-files=normal", "--",
             "src", "configs", "pyproject.toml", "uv.lock", ".python-version"],
            cwd=root, capture_output=True, text=True, check=True, timeout=10,
        )
        if dirty.stdout:
            return "uncommitted"
        out = subprocess.run(["git", "rev-parse", "HEAD"], cwd=root, capture_output=True, text=True,
                             check=True, timeout=10)
    except (OSError, subprocess.SubprocessError):
        return "uncommitted"
    return out.stdout.strip() or "uncommitted"


def project_root() -> Path:
    """Directory holding this project's pyproject.toml (cwd ancestors first, then the source tree)."""
    here = Path.cwd().resolve()
    for cand in [here, *here.parents, *Path(__file__).resolve().parents]:
        pp = cand / "pyproject.toml"
        if pp.is_file() and 'name = "when-eiip-goes-blind"' in pp.read_text(encoding="utf-8", errors="ignore"):
            return cand
    raise ConfigError("project root not found. Run from a checkout containing this project's pyproject.toml.")


def resolve(root: Path, p: str | None) -> Path | None:
    if p is None:
        return None
    q = Path(p)
    return q if q.is_absolute() else root / q
