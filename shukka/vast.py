"""Vast.ai provider: a thin wrapper over the `vastai` CLI with --raw JSON.

The CLI reads its API key from VAST_API_KEY or its own config
(`vastai set api-key ...`). Set SHUKKA_VASTAI to use a different binary
(tests use a fake one).

Checked against vastai 1.5.6: the CLI prints HTTP errors as text
("Failed with error 404: ...") and exits 0, so errors are detected by
output shape, never by exit code alone.
"""

from __future__ import annotations

import json
import os
import shlex
import subprocess
from typing import Any

from .provider import Constraints, Instance, Offer, ProviderError, filter_and_sort

CLI_TIMEOUT = 60


def redact(data: Any) -> Any:
    """Hide key-like fields (create returns an instance_api_key) in messages."""
    if isinstance(data, dict):
        return {k: "<redacted>" if any(s in k.lower() for s in ("key", "token", "secret")) else redact(v)
                for k, v in data.items()}
    if isinstance(data, list):
        return [redact(v) for v in data]
    return data


# Words of a status_msg that mean the instance will not start. Vast still says "loading" or "created".
FAILURES = ("error response from daemon", "failed to", "no space left")

class VastProvider:
    name = "vast"
    paid = True

    def __init__(self) -> None:
        self.bin = shlex.split(os.environ.get("SHUKKA_VASTAI", "vastai"))

    def _cli(self, *args: str, check_success: bool = True) -> Any:
        cmd = [*self.bin, *args, "--raw"]
        try:
            p = subprocess.run(cmd, capture_output=True, text=True, timeout=CLI_TIMEOUT)
        except FileNotFoundError:
            raise ProviderError(f"{self.bin[0]} not found; run inside `nix develop`") from None
        except subprocess.TimeoutExpired:
            raise ProviderError(f"vastai {args[0]} {args[1] if len(args) > 1 else ''} timed out") from None
        out = p.stdout.strip()
        if p.returncode != 0:
            raise ProviderError(f"vastai {' '.join(args[:2])} failed ({p.returncode}): "
                                f"{(p.stderr or out).strip()[:500]}")
        try:
            data = json.loads(out) if out else None
        except ValueError:
            # The CLI prints some errors as text and still exits 0.
            raise ProviderError(f"vastai {' '.join(args[:2])}: unexpected output: {out[:500]}") from None
        if check_success and isinstance(data, dict) and data.get("success") is False:
            raise ProviderError(f"vastai {' '.join(args[:2])}: "
                                f"{data.get('msg') or data.get('error') or redact(data)}")
        return data

    @staticmethod
    def query(c: Constraints) -> str:
        q = ["rentable=true", f"num_gpus>={c.num_gpus}", f"disk_space>={c.disk_gb}"]
        if c.verified:
            q.append("verified=true")
        # One model goes into the query; an allow-list is filtered client-side.
        if len(c.gpu_names) == 1:
            q.append(f"gpu_name={c.gpu_names[0].replace(' ', '_')}")
        if c.min_vram_gb is not None:
            q.append(f"gpu_ram>={c.min_vram_gb:g}")
        if c.max_price is not None:
            q.append(f"dph_total<={c.max_price:g}")
        if c.min_reliability is not None:
            q.append(f"reliability>={c.min_reliability:g}")
        if c.min_cuda is not None:
            q.append(f"cuda_vers>={c.min_cuda:g}")
        return " ".join(q)

    @staticmethod
    def parse_offer(o: dict[str, Any]) -> Offer:
        return Offer(
            id=str(o["id"]),
            gpu_name=str(o.get("gpu_name", "?")),
            num_gpus=int(o.get("num_gpus") or 1),
            vram_gb=float(o.get("gpu_ram") or 0) / 1000,  # MB; the query multiplies GB by 1000
            price=float(o.get("dph_total") or 0),
            reliability=float(o.get("reliability2", o.get("reliability")) or 0),
            raw=o,
        )

    def search(self, c: Constraints) -> list[Offer]:
        # Sorting happens client-side in filter_and_sort.
        data = self._cli("search", "offers", self.query(c))
        if isinstance(data, dict):
            data = data.get("offers", [])
        return filter_and_sort([self.parse_offer(o) for o in data or []], c)

    def create(self, offer: Offer, *, image: str, disk_gb: int, label: str, onstart: str) -> str:
        # Seen live on 2026-10-30: the API answered success=false together
        # with a valid new_contract, and the instance existed. The contract
        # id is what counts.
        data = self._cli("create", "instance", offer.id, "--image", image,
                         "--disk", str(disk_gb), "--ssh", "--direct",
                         "--label", label, "--onstart-cmd", onstart, check_success=False)
        iid = (data or {}).get("new_contract") if isinstance(data, dict) else None
        if not iid:
            raise ProviderError(f"vastai create instance: no instance id in {redact(data)}")
        return str(iid)

    @staticmethod
    def parse_instance(i: dict[str, Any]) -> Instance:
        if not str(i["id"]).isdigit():
            raise ValueError("invalid instance id")
        port = i.get("ssh_port")
        host = i.get("ssh_host")
        # With --direct, prefer the public IP and the mapped 22/tcp port.
        ports = (i.get("ports") or {}).get("22/tcp")
        if i.get("public_ipaddr") and ports:
            host = i["public_ipaddr"].strip()
            port = ports[0].get("HostPort")
        status = str(i.get("actual_status") or "unknown")
        message = str(i.get("status_msg") or "")
        failed = status != "running" and any(w in message.lower() for w in FAILURES)
        return Instance(id=str(i["id"]), status=status,
                        label=i.get("label"), ssh_host=host,
                        ssh_port=int(port) if port else None,
                        error=message if failed else None)

    def list(self) -> list[Instance]:
        data = self._cli("show", "instances")
        if isinstance(data, dict):
            data = data.get("instances")
        if not isinstance(data, list):
            raise ProviderError("vastai show instances: expected an instance list")
        try:
            return [self.parse_instance(i) for i in data]
        except (KeyError, TypeError, ValueError, AttributeError) as e:
            raise ProviderError("vastai show instances: malformed instance data") from e

    def get(self, instance_id: str) -> Instance | None:
        # Go through the list: a destroyed id simply disappears from it, which
        # is more robust than parsing the error for a missing single instance.
        for i in self.list():
            if i.id == str(instance_id):
                return i
        return None

    def destroy(self, instance_id: str) -> None:
        try:
            # Without --yes the CLI asks [y/N] on stdin and prints "Aborted.".
            self._cli("destroy", "instance", str(instance_id), "--yes")
        except ProviderError:
            # Already gone counts as success; anything else is re-raised.
            if self.get(instance_id) is not None:
                raise
