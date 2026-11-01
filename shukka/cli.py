"""shukka: run a Nix flake app on a rented Vast.ai GPU, then destroy it."""

from __future__ import annotations

import argparse
import json
import shlex
import sys
import time
from pathlib import Path

from . import job as jobs
from . import runner, state
from .provider import Constraints, ProviderError


def duration(s: str) -> float:
    try:
        return jobs.parse_duration(s)
    except jobs.JobError as e:
        raise argparse.ArgumentTypeError(str(e)) from None


def split_list(s: str | None) -> list[str]:
    return [x.strip() for x in s.split(",") if x.strip()] if s else []


def add_constraints(p: argparse.ArgumentParser) -> None:
    g = p.add_argument_group("offer constraints")
    g.add_argument("--gpu", help="GPU model or comma list, e.g. RTX_4090,RTX_3090 (spaces as _)")
    g.add_argument("--min-vram", type=float, metavar="GB", help="minimum VRAM per GPU in GB")
    g.add_argument("--max-price", type=float, metavar="USD", help="maximum total price per hour")
    g.add_argument("--min-reliability", type=float, metavar="R",
                   help="minimum host reliability, 0..1 (default 0.95)")
    g.add_argument("--num-gpus", type=int, help="number of GPUs (default 1)")
    g.add_argument("--min-cuda", type=float, help="minimum CUDA version the host driver supports")
    g.add_argument("--disk", type=int, metavar="GB", help="disk size (default 40)")
    g.add_argument("--unverified", action="store_true", help="allow unverified hosts")
    p.add_argument("--provider", choices=["vast", "mock"], help="provider (default vast)")


def cli_layer(a: argparse.Namespace) -> jobs.Layer:
    """Flags the user typed are one more layer; defaults come after the meet."""
    return jobs.Layer(
        gpu_count=a.num_gpus, min_vram=a.min_vram, min_cuda=a.min_cuda, disk_gb=a.disk,
        min_reliability=a.min_reliability, max_price=a.max_price,
        max_duration=getattr(a, "max_duration", None),
        gpu_models=tuple(split_list(a.gpu)) or None,
        providers=(a.provider,) if a.provider else None)


def constraints(a: argparse.Namespace) -> Constraints:
    return jobs.resolve([cli_layer(a)], verified_default=not a.unverified)[0]


def cmd_run(a: argparse.Namespace) -> int:
    target, deploy, entrypoint, args = a.target, a.deploy, a.entrypoint, a.args
    layers = [cli_layer(a)]
    if a.job:
        try:
            job = jobs.load_job(a.target)
            policy_file = Path(a.policy) if a.policy else jobs.policy_path()
            policy = jobs.load_policy(policy_file)
            layers = [job.needs, policy, cli_layer(a)]
            jobs.meet_all(layers)  # report an empty meet before anything else
        except jobs.JobError as e:
            print(f"shukka: {e}", file=sys.stderr)
            return 2
        target, deploy, args = job.target, job.deploy, [*job.args, *a.args]
        entrypoint = shlex.join(job.entrypoint) if job.entrypoint else None
        runner.say(f"job {job.name}: {deploy} {target}; policy {policy_file or '(none)'}")
    try:
        c, max_duration, provider = jobs.resolve(layers, verified_default=not a.unverified)
    except jobs.JobError as e:
        print(f"shukka: {e}", file=sys.stderr)
        return 2
    if c.max_price is None and provider == "vast" and not a.dry_run:
        print("shukka: a maximum price is required for real runs (--max-price, or maxPrice in "
              "your policy)", file=sys.stderr)
        return 2
    spec = runner.RunSpec(
        target=target, args=args, constraints=c, provider=provider,
        deploy=deploy, entrypoint=entrypoint, image=a.image, identity=a.ssh_key, max_duration=max_duration,
        ready_timeout=a.ready_timeout, watchdog_grace=a.watchdog_grace,
        offer=a.offer, max_offers=a.max_offers,
        heartbeat_timeout=a.heartbeat_timeout, out_dir=Path(a.out),
        yes=a.yes, dry_run=a.dry_run, install_nix=not a.no_install_nix, nix_config=a.nix_config)
    return runner.run(spec)


def cmd_offers(a: argparse.Namespace) -> int:
    try:
        offers = runner.make_provider(a.provider or "vast").search(constraints(a))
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
    r.add_argument("target", help="flake app ref (nix), image ref (oci), or job ref with --job")
    r.add_argument("--job", action="store_true",
                   help="TARGET is a job, e.g. .#train for the flake output shukkaJobs.train")
    r.add_argument("--policy", help="policy file (default $XDG_CONFIG_HOME/shukka/policy.{nix,json})")
    r.add_argument("args", nargs="*", help="arguments for the app (put them after --)")
    add_constraints(r)
    r.add_argument("--deploy", choices=["nix", "oci"], default="nix",
                   help="nix: install Nix and run the flake (default); oci: boot TARGET as the image")
    r.add_argument("--entrypoint", help="command to run inside the image (required for --deploy oci)")
    r.add_argument("--image", default=runner.RunSpec.image, help="base image for --deploy nix (CUDA base)")
    r.add_argument("--ssh-key", help="ssh identity file registered with Vast")
    r.add_argument("--max-duration", type=duration, help="workload time limit (default 1h)")
    r.add_argument("--ready-timeout", type=duration, default=900.0, help="time to wait for boot (default 15m)")
    r.add_argument("--offer", help="rent this offer id and no other; it must still match every constraint")
    r.add_argument("--max-offers", type=int, default=3,
                   help="offers to try when an instance does not come up (default 3)")
    r.add_argument("--watchdog-grace", type=duration, default=900.0,
                   help="extra time in the watchdog cap, after boot, preparation, workload "
                        "and collection budgets (default 15m)")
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
