"""The provider interface. VastProvider and MockProvider implement it."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol


class ProviderError(RuntimeError):
    pass


class BootFailed(ProviderError):
    """The instance did not come up. No workload ran, so another offer can be tried."""


@dataclass
class Constraints:
    gpu_names: list[str] = field(default_factory=list)  # allow-list, e.g. ["RTX_4090"]; [] = any
    min_vram_gb: float | None = None
    max_price: float | None = None  # USD per hour, total
    min_reliability: float | None = None  # 0..1
    num_gpus: int = 1
    min_cuda: float | None = None
    disk_gb: int = 40
    verified: bool = True


@dataclass
class Offer:
    id: str
    gpu_name: str
    num_gpus: int
    vram_gb: float
    price: float  # USD per hour
    reliability: float
    raw: dict[str, Any]

    def summary(self) -> str:
        return (f"offer {self.id}: {self.num_gpus}x {self.gpu_name} "
                f"{self.vram_gb:.0f} GB, ${self.price:.3f}/h, "
                f"reliability {self.reliability:.3f}")


@dataclass
class Instance:
    id: str
    status: str  # "running", "loading", "exited", ... provider-specific
    label: str | None = None
    ssh_host: str | None = None
    ssh_port: int | None = None
    error: str | None = None  # the host says the instance cannot start

    @property
    def ready(self) -> bool:
        return self.status == "running" and bool(self.ssh_host) and bool(self.ssh_port)


class Provider(Protocol):
    name: str
    paid: bool  # True if creating an instance costs money

    def search(self, c: Constraints) -> list[Offer]:
        """Matching offers, cheapest first."""

    def create(self, offer: Offer, *, image: str, disk_gb: int, label: str,
               onstart: str) -> str:
        """Rent the offer and return the instance id."""

    def get(self, instance_id: str) -> Instance | None:
        """None if the instance does not exist (any more)."""

    def list(self) -> list[Instance]:
        """All instances on the account."""

    def destroy(self, instance_id: str) -> None:
        """Destroy the instance. Must succeed if it is already gone."""


def gpu_key(name: str) -> str:
    """Vast writes "RTX 4090" as RTX_4090 in queries; compare names in one form."""
    return name.replace(" ", "_").lower()


def filter_and_sort(offers: list[Offer], c: Constraints) -> list[Offer]:
    """Apply constraints client-side too, so a loose server query is safe."""
    def ok(o: Offer) -> bool:
        if c.gpu_names and gpu_key(o.gpu_name) not in {gpu_key(n) for n in c.gpu_names}:
            return False
        if c.min_vram_gb is not None and o.vram_gb < c.min_vram_gb:
            return False
        if c.max_price is not None and o.price > c.max_price:
            return False
        if c.min_reliability is not None and o.reliability < c.min_reliability:
            return False
        if o.num_gpus < c.num_gpus:
            return False
        return True
    return sorted(filter(ok, offers), key=lambda o: o.price)
