"""The run pipeline and idempotent cleanup."""

from __future__ import annotations

import os
import shlex
import signal
import sys
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from importlib import resources
from pathlib import Path

from . import state
from .deploy import (
    COLLECT_TIMEOUT,
    PREPARE_ALLOWANCE,
    Deployment,
    LaunchPlan,
    make_deployment,
    watchdog_onstart,
)
from .mock import MockProvider
from .provider import BootFailed, Constraints, Instance, Offer, Provider, ProviderError
from .state import Run
from .transport import Heartbeat, LocalTransport, SSHTransport, Transport, TransportError, tee
from .vast import VastProvider

EXIT_INFRA = 1
EXIT_NO_OFFER = 2
EXIT_DESTROY_FAILED = 3
EXIT_NOT_CONFIRMED = 4
EXIT_INTERRUPTED = 130

def say(msg: str) -> None:
    print(f"[shukka] {msg}", file=sys.stderr, flush=True)


def make_provider(name: str) -> Provider:
    if name == "vast":
        return VastProvider()
    if name == "mock":
        return MockProvider()
    raise SystemExit(f"unknown provider {name!r}")


def make_transport(provider: Provider, inst: Instance, identity: str | None) -> Transport:
    if provider.name == "mock":
        return LocalTransport(str(state.state_dir() / "mock-remote" / inst.id))
    assert inst.ssh_host and inst.ssh_port
    return SSHTransport(inst.ssh_host, inst.ssh_port, identity=identity)


@dataclass
class RunSpec:
    target: str  # a flake ref (deploy nix) or an image ref (deploy oci)
    args: list[str] = field(default_factory=list)
    constraints: Constraints = field(default_factory=Constraints)
    provider: str = "vast"
    deploy: str = "nix"
    image: str = "nvidia/cuda:12.4.1-base-ubuntu22.04"  # base image for deploy nix
    entrypoint: str | None = None  # command for deploy oci
    identity: str | None = None
    max_duration: float = 3600
    ready_timeout: float = 900
    watchdog_grace: float = 900
    heartbeat_timeout: float = 600  # 0 disables the heartbeat check
    out_dir: Path = Path("shukka-out")
    yes: bool = False
    dry_run: bool = False
    install_nix: bool = True
    nix_config: str = ""
    offer: str | None = None  # rent this offer and no other
    max_offers: int = 3  # offers to try when an instance does not come up


class Interrupted(BaseException):
    pass


class NotConfirmed(Exception):
    pass


def _raise_interrupted(signum, frame):
    raise Interrupted(signal.Signals(signum).name)


@contextmanager
def interrupts_as_exceptions():
    old = {s: signal.signal(s, _raise_interrupted) for s in (signal.SIGTERM, signal.SIGHUP)}
    try:
        yield
    finally:
        for s, h in old.items():
            signal.signal(s, h)


@contextmanager
def signals_masked():
    """Cleanup must not be cut short by a second Ctrl-C."""
    sigs = (signal.SIGINT, signal.SIGTERM, signal.SIGHUP)
    old = {s: signal.signal(s, signal.SIG_IGN) for s in sigs}
    try:
        yield
    finally:
        for s, h in old.items():
            signal.signal(s, h)


def bootstrap_script() -> bytes:
    return resources.files("shukka").joinpath("bootstrap.sh").read_bytes()


def env_sh(values: dict[str, str]) -> bytes:
    return "".join(f"export {k}={shlex.quote(v)}\n" for k, v in values.items()).encode()


def rental_lifetime(spec: RunSpec) -> float:
    return (
        spec.ready_timeout
        + PREPARE_ALLOWANCE
        + spec.max_duration
        + COLLECT_TIMEOUT
        + spec.watchdog_grace
    )


def confirm(offer: Offer, spec: RunSpec) -> bool:
    lifetime = rental_lifetime(spec)
    cost = offer.price * lifetime / 3600
    prompt = (f"Rent {offer.summary()}\n  for up to {spec.max_duration / 3600:.2f} h "
              f"of workload time?\n  Watchdog cap: {lifetime / 3600:.2f} h after container start "
              f"(about ${cost:.2f} compute at that cap).\n"
              "  Pre-start billing and provider fees can add cost. Type 'yes' to continue: ")
    if not sys.stdin.isatty():
        say("not confirmed: stdin is not a terminal; pass --yes to rent without a prompt")
        return False
    try:
        return input(prompt).strip().lower() == "yes"
    except EOFError:
        return False


def stale_runs() -> list[Run]:
    return [r for r in state.all_runs() if r.phase not in state.TERMINAL and not r.owner_alive()]


def run(spec: RunSpec) -> int:
    provider = make_provider(spec.provider)
    deployment = make_deployment(spec.deploy)
    try:
        plan = deployment.plan(spec)
        deployment.describe(spec, "/workspace/shukka")  # validates the spec early
    except ValueError as e:
        say(f"error: {e}")
        return EXIT_INFRA
    for r in stale_runs():
        say(f"WARNING: run {r.run_id} ({r.provider}, instance {r.instance_id}) is unfinished "
            f"and its client is gone. Run `shukka cleanup` to destroy it.")

    r = Run(run_id=state.new_run_id(), provider=provider.name, flake=spec.target)
    r.save()
    say(f"run {r.run_id}; state in {r.path}")

    try:
        offers = provider.search(spec.constraints)
    except ProviderError as e:
        r.set(state.ABORTED, error=str(e))
        say(f"offer search failed: {e}")
        return EXIT_INFRA
    if not offers:
        r.set(state.ABORTED, error="no matching offer")
        say("no offer matches the constraints")
        return EXIT_NO_OFFER
    if spec.offer is not None:
        offers = [o for o in offers if o.id == spec.offer]
        if not offers:
            r.set(state.ABORTED, error=f"offer {spec.offer} does not match")
            say(f"offer {spec.offer} is gone or does not match the constraints")
            return EXIT_NO_OFFER
    offer = offers[0]
    say(f"selected {offer.summary()} ({len(offers)} matched)")
    offers = offers[:max(1, spec.max_offers)]

    if spec.dry_run:
        say("dry run: nothing will be rented")
        say(f"  would create: image={plan.image} disk={spec.constraints.disk_gb}GB "
            f"label={state.label_for(r.run_id)}")
        for line in deployment.describe(spec, "/workspace/shukka"):
            say(f"  {deployment.name}: {line}")
        lifetime = rental_lifetime(spec)
        say(f"  max workload duration {spec.max_duration:.0f}s; watchdog cap {lifetime:.0f}s after container start")
        say(f"  compute at that cap: ${offer.price * lifetime / 3600:.2f}; pre-start billing and provider fees are extra")
        say(f"  tries up to {len(offers)} offer(s) if an instance does not come up")
        for o in offers[1:5]:
            say(f"  alternative: {o.summary()}")
        r.set(state.DRY_RUN, offer=offer.raw)
        return 0

    rc = EXIT_INFRA
    transport: Transport | None = None
    try:
        with interrupts_as_exceptions():
            rc, transport = _provision_and_run(spec, provider, deployment, plan, r, offers)
    except NotConfirmed:
        _record_cleanup(r, error="not confirmed")
        rc = EXIT_NOT_CONFIRMED
    except (KeyboardInterrupt, Interrupted) as e:
        say(f"interrupted ({type(e).__name__} {e}); cleaning up")
        _record_cleanup(r, error=f"interrupted: {e}")
        rc = EXIT_INTERRUPTED
        if transport is None:
            transport = getattr(r, "_transport", None)
        if transport is not None:
            with signals_masked():
                try:
                    transport.kill_detached()
                except Exception:
                    pass
    except (ProviderError, TransportError, TimeoutError) as e:
        say(f"error: {e}")
        _record_cleanup(r, error=str(e))
        rc = EXIT_INFRA
        t = getattr(r, "_transport", None)
        if isinstance(e, TimeoutError) and t is not None:
            with signals_masked():
                t.kill_detached()
    except Exception as e:  # never skip cleanup
        say(f"unexpected error: {type(e).__name__}: {e}")
        _record_cleanup(r, error=f"{type(e).__name__}: {e}")
        rc = EXIT_INFRA
    finally:
        transport = transport or getattr(r, "_transport", None)
        rc = _finish_run(spec, r, provider, transport, rc)
    if r.phase == state.DESTROYED and r.workload_exit is not None and rc == r.workload_exit:
        say(f"done: workload exit {rc}; instance destroyed; artifacts in {r.artifacts_dir}")
    return rc


def _record_cleanup(r: Run, phase: str | None = None, **fields) -> None:
    """A full disk must not prevent the provider's destroy call."""
    try:
        r.set(phase, **fields)
    except Exception as e:
        say(f"could not save cleanup state for {r.run_id}: {e}")


def _finish_run(spec: RunSpec, r: Run, provider: Provider,
                transport: Transport | None, rc: int) -> int:
    should_collect = (
        transport is not None
        and rc != EXIT_INTERRUPTED
        and r.phase in (state.RUNNING, state.COLLECTING)
    )
    with signals_masked():
        try:
            if should_collect:
                _collect(spec, r, transport)
        except Exception as e:
            say(f"artifact collection failed: {e}; the instance will still be destroyed")
            _record_cleanup(r, error=f"{r.error or ''}; artifacts: {e}")
            if rc == 0:
                rc = EXIT_INFRA
        finally:
            destroyed = _release_instance(r, provider)
    if not destroyed and rc == 0:
        return EXIT_DESTROY_FAILED
    return rc


def _release_instance(r: Run, provider: Provider) -> bool:
    try:
        heartbeat = getattr(r, "_heartbeat", None)
        if heartbeat is not None:
            heartbeat.stop()
    except Exception as e:
        say(f"could not stop heartbeat: {e}")
    finally:
        destroyed = destroy_run(r, provider)
    return destroyed


def _boot_first(spec: RunSpec, provider: Provider, plan: LaunchPlan, r: Run,
                offers: list[Offer]) -> tuple[Instance, Transport]:
    """Boot the first offer that comes up. A failed instance is destroyed before the next is rented."""
    for n, offer in enumerate(offers):
        needs_confirmation = provider.paid and not spec.yes
        if needs_confirmation and not confirm(offer, spec):
            raise NotConfirmed()
        try:
            return _boot(spec, provider, plan, r, offer)
        except BootFailed as e:
            if n == len(offers) - 1:
                raise
            say(f"error: {e}; trying the next offer")
            r._transport = None
            if not destroy_run(r, provider):
                raise ProviderError(f"could not destroy instance {r.instance_id}; renting no more") from e
            r.set(instance_id=None)
    raise ProviderError("no offers to try")


def _boot(spec: RunSpec, provider: Provider, plan: LaunchPlan, r: Run,
          offer: Offer) -> tuple[Instance, Transport]:
    label = state.label_for(r.run_id)
    onstart = watchdog_onstart(rental_lifetime(spec), spec.heartbeat_timeout,
                              os.environ.get("SHUKKA_WATCHDOG_CMD", ""))
    if plan.onstart:
        onstart = onstart + "\n" + plan.onstart
    r.set(state.CREATING, offer=offer.raw)
    try:
        iid = provider.create(offer, image=plan.image, disk_gb=spec.constraints.disk_gb,
                              label=label, onstart=onstart)
    except ProviderError as e:
        # The request may have succeeded even though the response was lost.
        found = _find_by_label(provider, label)
        if found:
            r.set(instance_id=found.id)
            say(f"create reported an error but instance {found.id} exists; it will be destroyed")
        raise BootFailed(f"create failed for offer {offer.id}: {e}") from e
    r.set(state.PROVISIONED, instance_id=iid)
    say(f"instance {iid} created (label {label}); waiting for it to start")

    deadline = time.monotonic() + spec.ready_timeout
    inst = None
    last_status = None
    while time.monotonic() < deadline:
        inst = provider.get(iid)
        if inst is None:
            raise BootFailed(f"instance {iid} disappeared while starting")
        if inst.error:
            raise BootFailed(f"instance {iid} failed on the host: {inst.error[:200]}")
        if inst.status != last_status:
            say(f"instance status: {inst.status}")
            last_status = inst.status
        if inst.ready:
            break
        time.sleep(float(os.environ.get("SHUKKA_POLL_S", "10")))
    else:
        raise BootFailed(f"instance {iid} not ready after {spec.ready_timeout:.0f}s (status {last_status})")

    transport = make_transport(provider, inst, spec.identity)
    r._transport = transport  # so the interrupt handler can reach it
    say(f"connecting: {transport.describe()}")
    try:
        transport.wait_reachable(timeout=max(60.0, deadline - time.monotonic()))
    except (TransportError, TimeoutError) as e:
        raise BootFailed(str(e)) from e
    return inst, transport


def _start_heartbeat(spec: RunSpec, r: Run, transport: Transport) -> None:
    if spec.heartbeat_timeout <= 0:
        return
    transport.check(f"touch {shlex.quote(transport.work)}/heartbeat")
    interval = max(1.0, min(30.0, spec.heartbeat_timeout / 3))
    heartbeat = Heartbeat(transport, interval=interval)
    r._heartbeat = heartbeat
    heartbeat.start()


def _provision_and_run(spec: RunSpec, provider: Provider, deployment: Deployment, plan: LaunchPlan,
                       r: Run, offers: list[Offer]) -> tuple[int, Transport]:
    inst, transport = _boot_first(spec, provider, plan, r, offers)
    _start_heartbeat(spec, r, transport)
    transport.wait_watchdog()
    mode_env = deployment.prepare(transport, spec)
    args_file = f"{transport.work}/args"
    transport.put_file(args_file, b"".join(a.encode() + b"\0" for a in spec.args))
    transport.put_file(f"{transport.work}/env.sh", env_sh({
        **mode_env,
        "SHUKKA_ARGS_FILE": args_file,
        "SHUKKA_INSTANCE_ID": inst.id,
        "SHUKKA_RUN_ID": r.run_id,
    }), mode="600")
    transport.put_file(f"{transport.work}/bootstrap.sh", bootstrap_script(), mode="755")

    r.set(state.RUNNING)
    transport.start_detached("bootstrap.sh")
    sink, close = tee(r.log_path)
    try:
        rc = transport.stream_until_done(sink, deadline=time.monotonic() + spec.max_duration)
    finally:
        close()
    r.set(state.COLLECTING, workload_exit=rc)
    return rc, transport


def _collect(spec: RunSpec, r: Run, transport: Transport) -> None:
    dest = (spec.out_dir / r.run_id).resolve()
    transport.download_dir(f"{transport.work}/out", dest, timeout=COLLECT_TIMEOUT)
    r.set(artifacts_dir=str(dest))
    n = sum(1 for p in dest.rglob("*") if p.is_file())
    say(f"collected {n} artifact file(s) into {dest}")


def _find_by_label(provider: Provider, label: str) -> Instance | None:
    return next((i for i in provider.list() if i.label == label), None)


def _destroy_instance(provider: Provider, iid: str, attempts: int, verify_s: float) -> None:
    """Retry destruction, then require a successful lookup that proves absence."""
    for attempt in range(attempts):
        try:
            provider.destroy(iid)
            break
        except Exception as e:
            say(f"destroy {iid} failed (attempt {attempt + 1}/{attempts}): {e}")
            if attempt == attempts - 1:
                raise
            time.sleep(min(20, 2 ** attempt))

    deadline = time.monotonic() + verify_s
    while True:
        try:
            if provider.get(iid) is None:
                return
        except Exception as e:
            say(f"could not verify destruction of {iid}: {e}")
        if time.monotonic() >= deadline:
            raise ProviderError(f"could not confirm instance {iid} is gone after {verify_s:.0f}s")
        time.sleep(float(os.environ.get("SHUKKA_POLL_S", "5")))


def _cleanup_failed(r: Run, error: Exception) -> bool:
    _record_cleanup(r, state.DESTROY_FAILED, error=f"{r.error or ''}; cleanup: {error}")
    identity = r.instance_id or f"unknown id (label {state.label_for(r.run_id)})"
    bar = "!" * 72
    say(f"\n{bar}\nINSTANCE {identity} MAY STILL BE RUNNING AND BILLING.\n"
        f"  error: {error}\n  retry: shukka cleanup {r.run_id}\n{bar}")
    return False


def destroy_run(r: Run, provider: Provider, *, attempts: int = 4, verify_s: float = 120) -> bool:
    """Destroy the run's instance and confirm it is gone. Safe to repeat."""
    if r.phase in state.TERMINAL:
        return True
    if r.phase == state.CREATED:
        _record_cleanup(r, state.ABORTED)
        return True

    try:
        if r.instance_id is None:
            found = _find_by_label(provider, state.label_for(r.run_id))
            if found is None:
                raise ProviderError("create outcome is unresolved; no labelled instance is visible yet")
            _record_cleanup(r, instance_id=found.id)
        _record_cleanup(r, state.DESTROYING)
        _destroy_instance(provider, r.instance_id, attempts, verify_s)
    except Exception as e:
        return _cleanup_failed(r, e)

    _record_cleanup(r, state.DESTROYED)
    say(f"instance {r.instance_id} destroyed")
    return True


def cleanup(run_ids: list[str], *, force: bool, orphans: bool, sweep_provider: str | None) -> int:
    """Destroy instances of unfinished runs and report (or kill) orphans."""
    failed = 0
    runs = [state.load(i) for i in run_ids] if run_ids else state.all_runs()
    providers: dict[str, Provider] = {}
    for r in runs:
        if r.phase in state.TERMINAL:
            continue
        if r.owner_alive() and not force:
            say(f"skip {r.run_id}: its client (pid {r.pid}) is still running; use --force")
            continue
        p = providers.setdefault(r.provider, make_provider(r.provider))
        say(f"cleaning up run {r.run_id} (phase {r.phase}, instance {r.instance_id})")
        if not destroy_run(r, p):
            failed += 1

    if sweep_provider and not run_ids:
        p = providers.setdefault(sweep_provider, make_provider(sweep_provider))
        try:
            instances = p.list()
        except ProviderError as e:
            say(f"could not list {sweep_provider} instances for the orphan sweep: {e}")
            return 1
        known = {r.run_id: r for r in state.all_runs()}
        for inst in instances:
            rid = state.run_id_from_label(inst.label)
            if rid is None:
                continue
            r = known.get(rid)
            if r is not None and r.phase not in state.TERMINAL and r.owner_alive() and not force:
                continue
            if r is None and not orphans:
                say(f"ORPHAN: instance {inst.id} ({inst.label}, {inst.status}) has no local state. "
                    f"It may belong to another machine. Destroy it with --orphans.")
                failed += 1
                continue
            say(f"destroying leftover instance {inst.id} ({inst.label})")
            if r is None:
                r = Run(run_id=rid, provider=p.name, flake="(orphan)")
            _record_cleanup(r, state.PROVISIONED, instance_id=inst.id)
            if not destroy_run(r, p):
                failed += 1
    return 1 if failed else 0
