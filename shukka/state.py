"""Local run state: one JSON file per run, written atomically.

The instance id is persisted the moment the provider returns it, so an
interrupted or killed client can always be recovered with `shukka cleanup`.
"""

from __future__ import annotations

import json
import os
import re
import secrets
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

# Phases, in order. Terminal phases need no cleanup.
CREATED = "created"
CREATING = "creating"  # create call sent; instance id may not be known yet
PROVISIONED = "provisioned"
RUNNING = "running"
COLLECTING = "collecting"
DESTROYING = "destroying"
DESTROYED = "destroyed"
DESTROY_FAILED = "destroy_failed"
DRY_RUN = "dry_run"
ABORTED = "aborted"  # stopped before any instance was requested

TERMINAL = {DESTROYED, DRY_RUN, ABORTED}

LABEL_PREFIX = "shukka-"


def state_dir() -> Path:
    if d := os.environ.get("SHUKKA_STATE_DIR"):
        return Path(d)
    base = os.environ.get("XDG_STATE_HOME") or str(Path.home() / ".local" / "state")
    return Path(base) / "shukka"


def runs_dir() -> Path:
    p = state_dir() / "runs"
    p.mkdir(parents=True, exist_ok=True)
    return p


def new_run_id() -> str:
    return time.strftime("%Y%m%d-%H%M%S") + "-" + secrets.token_hex(3)


def label_for(run_id: str) -> str:
    return LABEL_PREFIX + run_id


def run_id_from_label(label: str | None) -> str | None:
    if not isinstance(label, str) or not label.startswith(LABEL_PREFIX):
        return None
    run_id = label[len(LABEL_PREFIX):]
    # Orphan recovery uses this name for a local state file.
    if not re.fullmatch(r"[A-Za-z0-9_-]+", run_id):
        return None
    return run_id


@dataclass
class Run:
    run_id: str
    provider: str
    flake: str
    phase: str = CREATED
    pid: int = field(default_factory=os.getpid)
    instance_id: str | None = None
    offer: dict[str, Any] | None = None
    workload_exit: int | None = None
    error: str | None = None
    artifacts_dir: str | None = None
    created_at: float = field(default_factory=time.time)
    updated_at: float = field(default_factory=time.time)
    history: list[list[Any]] = field(default_factory=list)

    @property
    def path(self) -> Path:
        return runs_dir() / f"{self.run_id}.json"

    @property
    def log_path(self) -> Path:
        return runs_dir() / f"{self.run_id}.log"

    def set(self, phase: str | None = None, **fields: Any) -> None:
        for k, v in fields.items():
            setattr(self, k, v)
        if phase is not None and phase != self.phase:
            self.phase = phase
            self.history.append([time.time(), phase])
        self.save()

    def save(self) -> None:
        self.updated_at = time.time()
        tmp = self.path.with_suffix(".json.tmp")
        with open(tmp, "w") as f:
            json.dump(asdict(self), f, indent=2)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, self.path)

    def owner_alive(self) -> bool:
        """True if the process that owns this run is still alive."""
        if self.pid == os.getpid():
            return True
        try:
            os.kill(self.pid, 0)
        except ProcessLookupError:
            return False
        except PermissionError:
            return True
        return True


def load(run_id: str) -> Run:
    with open(runs_dir() / f"{run_id}.json") as f:
        return Run(**json.load(f))


def all_runs() -> list[Run]:
    out = []
    for p in sorted(runs_dir().glob("*.json")):
        try:
            with open(p) as f:
                out.append(Run(**json.load(f)))
        except (OSError, ValueError, TypeError):
            continue
    return out
