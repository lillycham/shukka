"""shukka: run a Nix flake app on a rented Vast.ai GPU, then destroy it."""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

from . import runner, state
from .provider import Constraints, ProviderError


def duration(s: str) -> float:
    m = re.fullmatch(r"(\d+(?:\.\d+)?)([smh]?)", s.strip())
    if not m:
        raise argparse.ArgumentTypeError(f"bad duration {s!r} (use e.g. 90s, 30m, 2h)")
    return float(m.group(1)) * {"": 1, "s": 1, "m": 60, "h": 3600}[m.group(2)]


def add_constraints(p: argparse.ArgumentParser) -> None:
    g = p.add_argument_group("offer constraints")
    g.add_argument("--gpu", help="GPU model, e.g. RTX_4090 (spaces as _)")
    g.add_argument("--min-vram", type=float, metavar="GB", help="minimum VRAM per GPU in GB")
    g.add_argument("--max-price", type=float, metavar="USD", help="maximum total price per hour")
    g.add_argument("--min-reliability", type=float, default=0.95, metavar="R",
                   help="minimum host reliability, 0..1 (default 0.95)")
    g.add_argument("--num-gpus", type=int, default=1)
    g.add_argument("--min-cuda", type=float, help="minimum CUDA version the host driver supports")
    g.add_argument("--disk", type=int, default=40, metavar="GB", help="disk size (default 40)")
    g.add_argument("--unverified", action="store_true", help="allow unverified hosts")
    p.add_argument("--provider", choices=["vast", "mock"], default="vast")


def constraints(a: argparse.Namespace) -> Constraints:
    return Constraints(gpu_name=a.gpu, min_vram_gb=a.min_vram, max_price=a.max_price,
                       min_reliability=a.min_reliability, num_gpus=a.num_gpus,
                       min_cuda=a.min_cuda, disk_gb=a.disk, verified=not a.unverified)


def cmd_run(a: argparse.Namespace) -> int:
    if a.max_price is None and a.provider == "vast" and not a.dry_run:
        print("shukka: --max-price is required for real runs", file=sys.stderr)
        return 2
    spec = runner.RunSpec(
        target=a.target, args=a.args, constraints=constraints(a), provider=a.provider,
        deploy=a.deploy, entrypoint=a.entrypoint, image=a.image, identity=a.ssh_key, max_duration=a.max_duration,
        ready_timeout=a.ready_timeout, watchdog_grace=a.watchdog_grace,
        heartbeat_timeout=a.heartbeat_timeout, out_dir=Path(a.out),
        yes=a.yes, dry_run=a.dry_run, install_nix=not a.no_install_nix, nix_config=a.nix_config)
    return runner.run(spec)


def cmd_offers(a: argparse.Namespace) -> int:
    try:
        offers = runner.make_provider(a.provider).search(constraints(a))
    except ProviderError as e:
        print(f"shukka: {e}", file=sys.stderr)
        return 1
    for o in offers[: a.limit]:
        print(o.summary())
    if not offers:
        print("no matching offers", file=sys.stderr)
    return 0 if offers else runner.EXIT_NO_OFFER


def fmt_run(r: state.Run) -> str:
    when = time.strftime("%Y-%m-%d %H:%M", time.localtime(r.created_at))
    alive = " (client alive)" if r.phase not in state.TERMINAL and r.owner_alive() else ""
    ex = "" if r.workload_exit is None else f" exit={r.workload_exit}"
    return f"{r.run_id}  {when}  {r.provider:4}  {r.phase:14}{alive}  instance={r.instance_id}{ex}  {r.flake}"


def cmd_list(a: argparse.Namespace) -> int:
    runs = state.all_runs()
    if a.active:
        runs = [r for r in runs if r.phase not in state.TERMINAL]
    for r in runs:
        print(fmt_run(r))
    return 0


def cmd_status(a: argparse.Namespace) -> int:
    runs = state.all_runs()
    if not runs:
        print("no runs")
        return 0
    r = state.load(a.run_id) if a.run_id else max(runs, key=lambda r: r.created_at)
    print(json.dumps({k: v for k, v in vars(r).items() if not k.startswith("_")}, indent=2))
    print(f"log: {r.log_path}")
    return 0


def cmd_cleanup(a: argparse.Namespace) -> int:
    return runner.cleanup(a.run_ids, force=a.force, orphans=a.orphans,
                          sweep_provider=None if a.no_sweep else a.provider)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="shukka", description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("run", help="run a flake app (or an image) on a rented GPU",
                       description="Run TARGET on a rented GPU. With --deploy nix (the default), "
                                   "TARGET is a flake app such as github:me/repo#train or ./dir#app. "
                                   "With --deploy oci, it is an image such as ghcr.io/me/train:v1. "
                                   "Arguments after -- go to the app.")
    r.add_argument("target", help="flake app ref (nix) or image ref (oci)")
    r.add_argument("args", nargs="*", help="arguments for the app (put them after --)")
    add_constraints(r)
    r.add_argument("--deploy", choices=["nix", "oci"], default="nix",
                   help="nix: install Nix and run the flake (default); oci: boot TARGET as the image")
    r.add_argument("--entrypoint", help="command to run inside the image (required for --deploy oci)")
    r.add_argument("--image", default=runner.RunSpec.image, help="base image for --deploy nix (CUDA base)")
    r.add_argument("--ssh-key", help="ssh identity file registered with Vast")
    r.add_argument("--max-duration", type=duration, default=3600.0, help="workload time limit (default 1h)")
    r.add_argument("--ready-timeout", type=duration, default=900.0, help="time to wait for boot (default 15m)")
    r.add_argument("--watchdog-grace", type=duration, default=900.0,
                   help="extra time after --max-duration before the on-instance watchdog "
                        "self-destructs (default 15m)")
    r.add_argument("--heartbeat-timeout", type=duration, default=600.0,
                   help="the instance destroys itself if the client is silent this long "
                        "(default 10m, 0 = off)")
    r.add_argument("--out", default="shukka-out", help="local artifact directory (default ./shukka-out)")
    r.add_argument("--nix-config", default="", help="extra nix.conf lines for the instance")
    r.add_argument("--no-install-nix", action="store_true", help="fail if the image has no Nix")
    r.add_argument("-y", "--yes", action="store_true", help="rent without the confirmation prompt")
    r.add_argument("-n", "--dry-run", action="store_true", help="search and plan, rent nothing")
    r.set_defaults(fn=cmd_run)

    o = sub.add_parser("offers", help="list matching offers (free)")
    add_constraints(o)
    o.add_argument("--limit", type=int, default=10)
    o.set_defaults(fn=cmd_offers)

    ls = sub.add_parser("list", help="list runs")
    ls.add_argument("--active", action="store_true", help="only runs that may hold an instance")
    ls.set_defaults(fn=cmd_list)

    st = sub.add_parser("status", help="show one run (default: latest)")
    st.add_argument("run_id", nargs="?")
    st.set_defaults(fn=cmd_status)

    c = sub.add_parser("cleanup", help="destroy instances of interrupted runs (idempotent)")
    c.add_argument("run_ids", nargs="*")
    c.add_argument("--force", action="store_true", help="also clean runs whose client looks alive")
    c.add_argument("--orphans", action="store_true", help="destroy shukka-labelled instances with no local state")
    c.add_argument("--no-sweep", action="store_true", help="do not list provider instances")
    c.add_argument("--provider", choices=["vast", "mock"], default="vast", help="provider to sweep")
    c.set_defaults(fn=cmd_cleanup)

    a = p.parse_args(argv)
    return a.fn(a)


if __name__ == "__main__":
    sys.exit(main())
