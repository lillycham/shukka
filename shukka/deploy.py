"""Deployment: how the job's environment gets onto the instance.

A deployment is independent of the provider that schedules the instance,
but the two meet at create time: plan() says what to boot, and prepare()
runs after ssh is up. The runner wraps both in its cleanup bracket.

  nix  boot a CUDA base image, install Nix, `nix run` the flake (default)
  oci  boot a ready-made image (for example one built by the flake's
       dockerTools output in CI) and run its entrypoint; no Nix on the host
"""

from __future__ import annotations

import shlex
import sys
from dataclasses import dataclass
from importlib import resources
from pathlib import Path
from typing import TYPE_CHECKING, Protocol

from .transport import Transport

if TYPE_CHECKING:
    from .runner import RunSpec

# These budgets also contribute to the watchdog's total rental lifetime.
PREPARE_ALLOWANCE = 1500
COLLECT_TIMEOUT = 1800


def watchdog_onstart(seconds: float, heartbeat_timeout: float, command: str = "") -> str:
    """Send the watchdog with the create request, before SSH or uploads."""
    script = resources.files("shukka").joinpath("watchdog.sh").read_text()
    config = (
        f"export SHUKKA_WATCHDOG_S={max(1, int(seconds))}\n"
        f"export SHUKKA_HEARTBEAT_TIMEOUT_S={int(heartbeat_timeout)}\n"
    )
    if command:
        config += f"export SHUKKA_WATCHDOG_CMD={shlex.quote(command)}\n"
    return f"nohup bash -c {shlex.quote(config + script)} </dev/null >/dev/null 2>&1 &"


@dataclass
class LaunchPlan:
    """What Scheduling needs from Deployment to create the instance."""
    image: str
    onstart: str = ""


class Deployment(Protocol):
    name: str

    def plan(self, spec: RunSpec) -> LaunchPlan:
        """Pure: no network, so dry runs can show it."""

    def describe(self, spec: RunSpec, work: str) -> list[str]:
        """Dry-run lines: what prepare() and the bootstrap would do."""

    def prepare(self, transport: Transport, spec: RunSpec) -> dict[str, str]:
        """Put the job on the reachable instance; return the bootstrap env for this mode."""


def resolve_flake(ref: str, work: str) -> tuple[str, Path | None]:
    """Local flake directories are uploaded and evaluated on the instance."""
    path, hash_, attr = ref.partition("#")
    local = path[len("path:"):] if path.startswith("path:") else path
    if (path.startswith("path:") or ":" not in path) and Path(local or ".").is_dir():
        return f"path:{work}/flake" + (f"#{attr}" if hash_ else ""), Path(local or ".").resolve()
    return ref, None


class NixDeployment:
    name = "nix"

    def plan(self, spec: RunSpec) -> LaunchPlan:
        return LaunchPlan(image=spec.image)

    def describe(self, spec: RunSpec, work: str) -> list[str]:
        remote_ref, local = resolve_flake(spec.target, work)
        lines = [f"boot {spec.image}, install Nix"]
        if local:
            lines.append(f"upload {local}")
        return lines + [f"nix run {remote_ref}"]

    def prepare(self, transport: Transport, spec: RunSpec) -> dict[str, str]:
        remote_ref, local = resolve_flake(spec.target, transport.work)
        if local:
            print(f"[shukka] uploading flake {local}", file=sys.stderr, flush=True)
            transport.upload_dir(local, f"{transport.work}/flake")
        return {
            "SHUKKA_MODE": "nix",
            "SHUKKA_FLAKE": remote_ref,
            "SHUKKA_NIX_CONFIG": spec.nix_config,
            "SHUKKA_INSTALL_NIX": "1" if spec.install_nix else "0",
        }


class OciDeployment:
    name = "oci"

    def plan(self, spec: RunSpec) -> LaunchPlan:
        return LaunchPlan(image=spec.target)

    def _argv(self, spec: RunSpec) -> list[str]:
        if not spec.entrypoint:
            raise ValueError("--deploy oci needs --entrypoint (the provider replaces the image's own)")
        return shlex.split(spec.entrypoint)

    def describe(self, spec: RunSpec, work: str) -> list[str]:
        return [f"boot {spec.target} (no Nix install)", f"run {shlex.join(self._argv(spec))}"]

    def prepare(self, transport: Transport, spec: RunSpec) -> dict[str, str]:
        command_file = f"{transport.work}/command"
        transport.put_file(command_file, b"".join(a.encode() + b"\0" for a in self._argv(spec)))
        return {"SHUKKA_MODE": "command", "SHUKKA_COMMAND_FILE": command_file}


DEPLOYMENTS: dict[str, type] = {"nix": NixDeployment, "oci": OciDeployment}


def make_deployment(name: str) -> Deployment:
    try:
        return DEPLOYMENTS[name]()
    except KeyError:
        raise SystemExit(f"unknown deployment {name!r}") from None
