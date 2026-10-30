"""Jobs as flake outputs, and the policy meet.

A job is plain data in the user's flake, so `nix eval --json` reads it
purely and on any client system:

    shukkaJobs.train = {
      app = "train";                      # apps.<system>.train of this flake
      # or: image = "ghcr.io/me/train:v1"; entrypoint = [ "/bin/train" ];
      args = [ "--epochs" "3" ];
      gpu = { count = 1; minVram = 24; models = [ "RTX_4090" "A100_SXM4" ]; minCuda = 12.8; };
      disk = 40;
      maxDuration = "2h";
    };

A job says what it needs. What someone will pay for it is policy, which is
local to each user ($XDG_CONFIG_HOME/shukka/policy.{nix,json}):

    { maxPrice = 0.6; minReliability = 0.98; providers = [ "vast" ];
      gpu.models = [ ... ]; maxDuration = "1h"; verifiedOnly = true; }

Job, policy and explicit CLI flags are layers, and the offers shukka may
rent are those every layer accepts. So layers combine by a meet: lower
bounds take the max, upper bounds the min, allow-lists intersect. A policy
can narrow a job but never widen it, and the order of layers is irrelevant.
"""

from __future__ import annotations

import json
import os
import re
import shlex
import subprocess
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any

from .provider import Constraints, gpu_key

NIX_TIMEOUT = 300


class JobError(ValueError):
    pass


def parse_duration(v: Any) -> float:
    if isinstance(v, (int, float)) and not isinstance(v, bool):
        return float(v)
    m = re.fullmatch(r"(\d+(?:\.\d+)?)([smh]?)", str(v).strip())
    if not m:
        raise JobError(f"bad duration {v!r} (use seconds or e.g. 90s, 30m, 2h)")
    return float(m.group(1)) * {"": 1, "s": 1, "m": 60, "h": 3600}[m.group(2)]


@dataclass(frozen=True)
class Layer:
    """Constraints from one source. None means: no opinion."""
    # lower bounds (meet: max)
    gpu_count: int | None = None
    min_vram: float | None = None
    min_cuda: float | None = None
    disk_gb: int | None = None
    min_reliability: float | None = None
    # upper bounds (meet: min)
    max_price: float | None = None
    max_duration: float | None = None
    # allow-lists (meet: intersection)
    gpu_models: tuple[str, ...] | None = None
    providers: tuple[str, ...] | None = None
    # requirement flag (meet: or)
    verified: bool | None = None


LOWER = {"gpu_count", "min_vram", "min_cuda", "disk_gb", "min_reliability"}
UPPER = {"max_price", "max_duration"}
LISTS = {"gpu_models": gpu_key, "providers": str.lower}


def meet(a: Layer, b: Layer) -> Layer:
    out = {}
    for f in fields(Layer):
        x, y = getattr(a, f.name), getattr(b, f.name)
        if x is None or y is None:
            out[f.name] = y if x is None else x
        elif f.name in LOWER:
            out[f.name] = max(x, y)
        elif f.name in UPPER:
            out[f.name] = min(x, y)
        elif f.name in LISTS:
            key = LISTS[f.name]
            keep = {key(v) for v in y}
            both = tuple(v for v in x if key(v) in keep)
            if not both:
                raise JobError(f"the layers allow no common {f.name.replace('_', ' ')}: "
                               f"{list(x)} vs {list(y)}")
            out[f.name] = both
        else:  # verified
            out[f.name] = x or y
    return Layer(**out)


def meet_all(layers: list[Layer]) -> Layer:
    acc = Layer()
    for layer in layers:
        acc = meet(acc, layer)
    return acc


# Parsing. Unknown keys are errors, so a typo cannot silently drop a limit.

def _check_keys(d: dict, allowed: set[str], where: str) -> None:
    extra = set(d) - allowed
    if extra:
        hint = ""
        if where == "job" and extra & {"maxPrice", "minReliability", "providers", "verifiedOnly"}:
            hint = " (price, reliability, providers and trust are policy: put them in your policy file)"
        raise JobError(f"unknown {where} key(s) {sorted(extra)}{hint}")


def _strs(v: Any, what: str) -> tuple[str, ...]:
    if not isinstance(v, list) or not all(isinstance(x, str) for x in v):
        raise JobError(f"{what} must be a list of strings")
    return tuple(v)


def _gpu_layer(g: dict, where: str, allowed: set[str]) -> dict:
    if not isinstance(g, dict):
        raise JobError(f"{where} gpu must be an attribute set")
    _check_keys(g, allowed, f"{where} gpu")
    out: dict[str, Any] = {}
    if "count" in g:
        out["gpu_count"] = int(g["count"])
    if "minVram" in g:
        out["min_vram"] = float(g["minVram"])
    if "minCuda" in g:
        out["min_cuda"] = float(g["minCuda"])
    if "models" in g:
        out["gpu_models"] = _strs(g["models"], f"{where} gpu.models")
    return out


@dataclass(frozen=True)
class Job:
    name: str
    flake: str  # the flake ref without fragment
    app: str | None
    image: str | None
    entrypoint: tuple[str, ...]
    args: tuple[str, ...]
    needs: Layer

    @property
    def deploy(self) -> str:
        return "nix" if self.app else "oci"

    @property
    def target(self) -> str:
        return f"{self.flake}#{self.app}" if self.app else self.image  # type: ignore[return-value]


def parse_job(d: Any, name: str, flake: str) -> Job:
    if not isinstance(d, dict):
        raise JobError(f"shukkaJobs.{name} must be an attribute set")
    _check_keys(d, {"app", "image", "entrypoint", "args", "gpu", "disk", "maxDuration"}, "job")
    app, image = d.get("app"), d.get("image")
    if (app is None) == (image is None):
        raise JobError(f"shukkaJobs.{name} needs exactly one of `app` (Nix) or `image` (OCI)")
    entry: tuple[str, ...] = ()
    if image is not None:
        e = d.get("entrypoint")
        if e is None:
            raise JobError(f"shukkaJobs.{name}: an `image` job needs `entrypoint`")
        entry = tuple(shlex.split(e)) if isinstance(e, str) else _strs(e, "entrypoint")
    elif "entrypoint" in d:
        raise JobError(f"shukkaJobs.{name}: `entrypoint` is only for `image` jobs")
    needs: dict[str, Any] = _gpu_layer(d.get("gpu", {}), "job", {"count", "minVram", "minCuda", "models"})
    if "disk" in d:
        needs["disk_gb"] = int(d["disk"])
    if "maxDuration" in d:
        needs["max_duration"] = parse_duration(d["maxDuration"])
    return Job(name=name, flake=flake, app=app, image=image, entrypoint=entry,
               args=_strs(d.get("args", []), "args"), needs=Layer(**needs))


def parse_policy(d: Any, source: str = "policy") -> Layer:
    if not isinstance(d, dict):
        raise JobError(f"{source} must be an attribute set")
    _check_keys(d, {"maxPrice", "minReliability", "providers", "gpu", "maxDuration", "verifiedOnly"}, "policy")
    out: dict[str, Any] = _gpu_layer(d.get("gpu", {}), "policy", {"models"})
    if "maxPrice" in d:
        out["max_price"] = float(d["maxPrice"])
    if "minReliability" in d:
        out["min_reliability"] = float(d["minReliability"])
    if "providers" in d:
        out["providers"] = _strs(d["providers"], "policy providers")
    if "maxDuration" in d:
        out["max_duration"] = parse_duration(d["maxDuration"])
    if d.get("verifiedOnly"):
        out["verified"] = True
    return Layer(**out)


# Loading.

def nix_bin() -> list[str]:
    # The e2e tests put a stub `nix` on PATH for the remote side; the client
    # side can be pointed at the real one.
    return shlex.split(os.environ.get("SHUKKA_CLIENT_NIX", "nix"))


def _nix_eval_json(*args: str) -> Any:
    try:
        p = subprocess.run([*nix_bin(), "eval", "--json", *args], capture_output=True, text=True,
                           timeout=NIX_TIMEOUT)
    except FileNotFoundError:
        raise JobError("`nix` not found; flake jobs need Nix on the client to evaluate them") from None
    except subprocess.TimeoutExpired:
        raise JobError(f"nix eval timed out after {NIX_TIMEOUT}s") from None
    if p.returncode != 0:
        raise JobError(f"nix eval {' '.join(args)} failed:\n{p.stderr.strip()[-1500:]}")
    return json.loads(p.stdout)


def load_job(ref: str) -> Job:
    """`./dir#train` or `github:me/repo#train` -> shukkaJobs.train of that flake."""
    flake, hash_, name = ref.partition("#")
    if not hash_ or not name:
        raise JobError(f"job ref {ref!r} needs a job name, e.g. .#train")
    flake = flake or "."
    # A local directory is evaluated as a path: flake, so untracked files work
    # the same way the upload does.
    eval_ref = f"path:{Path(flake).resolve()}" if ":" not in flake and Path(flake).is_dir() else flake
    data = _nix_eval_json(f"{eval_ref}#shukkaJobs.{name}")
    return parse_job(data, name, flake)


def policy_path() -> Path | None:
    if p := os.environ.get("SHUKKA_POLICY"):
        return Path(p)
    base = Path(os.environ.get("XDG_CONFIG_HOME") or Path.home() / ".config") / "shukka"
    for name in ("policy.nix", "policy.json"):
        if (base / name).exists():
            return base / name
    return None


def load_policy(path: Path | None) -> Layer:
    if path is None:
        return Layer()
    if not path.exists():
        raise JobError(f"policy file {path} does not exist")
    data = _nix_eval_json("--file", str(path)) if path.suffix == ".nix" else json.loads(path.read_text())
    return parse_policy(data, str(path))


# Back to the runner's world.

def resolve(layers: list[Layer], *, verified_default: bool = True) -> tuple[Constraints, float, str]:
    """Meet the layers and fill defaults: constraints, max duration, provider."""
    m = meet_all(layers)
    c = Constraints(
        gpu_names=list(m.gpu_models or ()),
        min_vram_gb=m.min_vram,
        max_price=m.max_price,
        min_reliability=0.95 if m.min_reliability is None else m.min_reliability,
        num_gpus=m.gpu_count or 1,
        min_cuda=m.min_cuda,
        disk_gb=m.disk_gb or 40,
        verified=True if m.verified else verified_default,
    )
    provider = (m.providers or ("vast",))[0]
    return c, 3600.0 if m.max_duration is None else m.max_duration, provider
