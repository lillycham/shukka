"""A fake provider that keeps its instances in a JSON file.

The file lives in the state directory, so separate processes (a killed run
and a later `shukka cleanup`) see the same fake account. Pair it with
LocalTransport to run the whole pipeline without a GPU.

Fault injection, for tests: SHUKKA_MOCK_FAIL is a comma list of
  create        create raises after the instance exists (lost response)
  ready         the instance never becomes ready
  ready-once    the first instance never becomes ready
  error-once    the first instance reports a host error
  destroy-once  the first destroy call raises
"""

from __future__ import annotations

import json
import os
import shlex
import signal
import subprocess
import sys
from pathlib import Path

from . import state
from .provider import Constraints, Instance, Offer, ProviderError, filter_and_sort

DEFAULT_OFFERS = [
    {"id": "101", "gpu_name": "RTX 4090", "num_gpus": 1, "gpu_ram": 24576, "dph_total": 0.45, "reliability": 0.995},
    {"id": "102", "gpu_name": "RTX 3090", "num_gpus": 1, "gpu_ram": 24576, "dph_total": 0.22, "reliability": 0.97},
    {"id": "103", "gpu_name": "A100 SXM4", "num_gpus": 1, "gpu_ram": 81920, "dph_total": 1.10, "reliability": 0.999},
    {"id": "104", "gpu_name": "RTX 4090", "num_gpus": 1, "gpu_ram": 24576, "dph_total": 0.38, "reliability": 0.91},
]


def _faults() -> set[str]:
    return {f for f in os.environ.get("SHUKKA_MOCK_FAIL", "").split(",") if f}


class MockProvider:
    name = "mock"
    paid = False

    def __init__(self) -> None:
        self.path = state.state_dir() / "mock-account.json"

    def _load(self) -> dict:
        if self.path.exists():
            return json.loads(self.path.read_text())
        return {"next_id": 9000, "instances": {}, "destroy_calls": 0}

    def _save(self, d: dict) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(d, indent=2))
        os.replace(tmp, self.path)

    def search(self, c: Constraints) -> list[Offer]:
        offers = [Offer(id=o["id"], gpu_name=o["gpu_name"], num_gpus=o["num_gpus"],
                        vram_gb=o["gpu_ram"] / 1000, price=o["dph_total"],
                        reliability=o["reliability"], raw=o) for o in DEFAULT_OFFERS]
        return filter_and_sort(offers, c)

    def create(self, offer: Offer, *, image: str, disk_gb: int, label: str, onstart: str) -> str:
        d = self._load()
        iid = str(d["next_id"])
        first = d["next_id"] == 9000
        d["next_id"] += 1
        d["instances"][iid] = {"id": iid, "label": label, "image": image, "offer": offer.id,
                               "status": "running", "onstart": onstart,
                               "stuck": first and "ready-once" in _faults(),
                               "broken": first and "error-once" in _faults()}
        self._save(d)
        work = state.state_dir() / "mock-remote" / iid
        watchdog_command = f"{shlex.quote(sys.executable)} -m shukka.mock {iid}"
        env = {
            **os.environ,
            "SHUKKA_WORK": str(work),
            "SHUKKA_INSTANCE_ID": iid,
            "SHUKKA_WATCHDOG_CMD": os.environ.get("SHUKKA_WATCHDOG_CMD") or watchdog_command,
        }
        subprocess.run(["bash", "-c", onstart], env=env, check=True, timeout=30,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        if "create" in _faults():
            raise ProviderError("mock: connection reset after create")
        return iid

    def get(self, instance_id: str) -> Instance | None:
        i = self._load()["instances"].get(str(instance_id))
        if i is None:
            return None
        if "ready" in _faults() or i.get("stuck"):
            return Instance(id=i["id"], status="loading", label=i["label"])
        if i.get("broken"):
            return Instance(id=i["id"], status="created", label=i["label"], error="Error response from daemon: mock")
        return Instance(id=i["id"], status=i["status"], label=i["label"],
                        ssh_host="localhost", ssh_port=22)

    def list(self) -> list[Instance]:
        return [Instance(id=i["id"], status=i["status"], label=i["label"])
                for i in self._load()["instances"].values()]

    def destroy(self, instance_id: str) -> None:
        d = self._load()
        d["destroy_calls"] += 1
        self._save(d)
        if "destroy-once" in _faults() and d["destroy_calls"] == 1:
            raise ProviderError("mock: destroy failed (transient)")
        d["instances"].pop(str(instance_id), None)
        self._save(d)
        _stop_remote(str(instance_id))


def _stop_remote(instance_id: str) -> None:
    """Like a real destroy stopping the container: end its processes."""
    work = state.state_dir() / "mock-remote" / instance_id
    me = {os.getpid(), os.getppid()}
    for name in ("pid", "watchdog.pid"):
        try:
            pid = int((work / name).read_text().strip())
        except (OSError, ValueError):
            continue
        if pid in me:
            continue
        # The bootstrap's TERM trap stops the workload it waits on.
        try:
            os.kill(pid, signal.SIGTERM)
        except (ProcessLookupError, PermissionError):
            pass


def mock_account_path() -> Path:
    return state.state_dir() / "mock-account.json"


if __name__ == "__main__":
    # `python -m shukka.mock ID` destroys a mock instance; the watchdog
    # tests use it as SHUKKA_WATCHDOG_CMD.
    import sys
    MockProvider().destroy(sys.argv[1])
