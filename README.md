# shukka

Run a Nix flake app on a rented Vast.ai GPU with one command. shukka rents
the cheapest matching offer, installs Nix in a CUDA container, runs the app,
streams its log, downloads its outputs, and destroys the instance.

Status: MVP. The full pipeline is tested against a mock provider. Live
results on Vast.ai, 2026-10-30, all on RTX 3060 hosts at about $0.055/h:

- The fixture app ran end to end: boot, Nix install, remote flake build,
  log stream, artifacts and destroy took about 4 minutes.
- `examples/cuda-check` built a CUDA 12.8 program with nvcc on the instance
  and ran a vector add at 346 GB/s with no errors. The whole run took
  3 minutes and the on-instance part took 70 s.
- The client was killed with SIGKILL during the workload. The on-instance
  watchdog destroyed the instance 292 s later, on a 300 s timer.
- The same test with `--heartbeat-timeout 1m`: the instance destroyed
  itself 69 s after the SIGKILL.
- `--deploy oci` with the stock `pytorch/pytorch:2.5.1-cuda12.4-cudnn9-runtime`
  image ran a PyTorch matmul on the GPU, and the watchdog armed. The whole
  run took 3 minutes; the image pull took 2 min 46 s of that.

## Quick start

```bash
nix develop            # python3, vastai, openssh
vastai set api-key ... # once; or export VAST_API_KEY
# Add your ssh public key in the Vast console (Account > SSH keys).

# Free: list matching offers.
python -m shukka offers --gpu RTX_4090 --min-vram 24 --max-price 0.6

# Free: plan only, rent nothing.
python -m shukka run github:me/repo#train --gpu RTX_4090 --min-vram 24 \
  --max-price 0.6 --min-reliability 0.98 --dry-run -- --epochs 3

# Paid: asks you to type "yes" before it rents.
python -m shukka run ./my-flake#train --gpu RTX_4090 --min-vram 24 \
  --max-price 0.6 --max-duration 2h -- --epochs 3
```

`nix run .` also works and puts `vastai` and `ssh` on PATH.

To boot a ready-made image instead (no Nix on the host), use `--deploy oci`:

```bash
python -m shukka run ghcr.io/me/train:v1 --deploy oci --entrypoint /bin/train \
  --gpu RTX_4090 --max-price 0.6 -- --epochs 3
```

## Jobs as flake outputs

A job is plain data in your flake. `nix eval --json` reads it purely, on
any client system, and the flake needs no shukka input:

```nix
shukkaJobs.train = {
  app = "train";                       # apps.<system>.train of this flake
  # or: image = "ghcr.io/me/train:v1"; entrypoint = [ "/bin/train" ];
  args = [ "--epochs" "3" ];
  gpu = { count = 1; minVram = 24; models = [ "RTX_4090" "A100_SXM4" ]; minCuda = 12.8; };
  disk = 40;
  maxDuration = "2h";
};
```

```bash
python -m shukka run --job .#train -- --extra-arg
```

A job says what it needs. What to pay for it is **policy**, and each user
has their own (`$XDG_CONFIG_HOME/shukka/policy.nix` or `policy.json`, or
`--policy FILE`):

```nix
{ maxPrice = 0.4; minReliability = 0.98; providers = [ "vast" ];
  gpu.models = [ "RTX_4090" "RTX_3090" ]; maxDuration = "1h"; verifiedOnly = true; }
```

The job, the policy and the CLI flags you type are layers. shukka may rent
only an offer that every layer accepts, so the layers combine by a meet:

- Lower bounds (VRAM, CUDA, GPU count, disk, reliability) take the maximum.
- Upper bounds (price, duration) take the minimum.
- Allow-lists (GPU models, providers) intersect.
- `verifiedOnly` holds if any layer sets it.

A policy can narrow a job but never widen it, and the order of layers does
not matter. If the allow-lists have nothing in common, shukka stops before
it rents. Price, reliability, providers and trust are policy keys, and a job
that sets them is rejected. Unknown keys are errors in both files, so a typo
cannot silently drop a limit. `examples/cuda-check` has a complete job.

## Architecture

```
              Job specification            (RunSpec; CLI flags for now)
             ┌───────┴────────┐
        Deployment ──plan──▶ Scheduling    (shukka/deploy.py, shukka/provider.py)
                              │
             ┌──────────── bracket ───────┐
             │ deploy → execute → collect │ (runner.py, transport.py)
             └──── always: destroy ───────┘
                              ▼
                    Artifacts + logs
```

- **Scheduling** (`Provider`) finds and rents instances: `vast`, or `mock`
  for tests.
- **Deployment** (`Deployment`) decides how the job gets onto the
  instance. `plan()` gives the image and the onstart hook for the create call.
  `prepare()` runs after ssh comes up and returns the bootstrap mode.
  - `nix` (default): boot a CUDA base image, install Nix, `nix run` the flake.
  - `oci`: boot the target image and run `--entrypoint` in it. Vast replaces
    the image's own entrypoint with its ssh setup, so the command must be
    given. The image must have `bash`, `timeout`, and the usual shell tools.
    It also needs `curl`, or `apt-get` so the watchdog can install it.
- The two choices are independent. They meet only at create time.
- Cleanup is a bracket around everything after the create call.

## How it works

1. **Search** with `vastai search offers` (free). The constraints are
   `--gpu`, `--min-vram` (GB), `--max-price` (USD/h, required for real runs),
   `--min-reliability` (default 0.95), `--num-gpus`, `--min-cuda`, `--disk`.
   Constraints are applied again on the client, and the cheapest offer wins.
2. **Confirm.** A paid provider rents only after you type `yes` at a
   terminal, or with `--yes`. With no terminal and no `--yes`, it stops
   (exit 4). Each fallback offer needs its own confirmation.
   The prompt shows the watchdog cap and compute cost at that cap.
   Pre-start billing and provider fees can add cost.
3. **Create** the instance (default image `nvidia/cuda:12.4.1-base-ubuntu22.04`)
   with the label `shukka-<run-id>`. The instance id goes to local state as
   soon as the API returns it.
4. **Bootstrap** over ssh (`shukka/bootstrap.sh`): first check the watchdog
   that the container's onstart hook starts, then link the NVIDIA driver libraries into
   `/run/opengl-driver/lib` for Nix-built CUDA programs, then run the job.
   In `nix` mode, it installs Nix with the Determinate installer
   (`--init none`) and runs `nix run <flake> -- <args>`. In `oci` mode, it
   runs `<entrypoint> <args>`.
5. **Evaluate remotely.** The client never evaluates or builds the flake, so
   macOS clients work. A local flake directory is tarred, uploaded and run
   as `path:/workspace/shukka/flake#attr`. Remote refs (`github:...`) are
   passed through.
6. **Stream** `run.log` while the workload runs detached (`nohup`), so an ssh
   drop does not kill it. The client reconnects and resumes at the byte
   offset it reached. The log is also saved to the state directory.
7. **Collect** everything the app writes to `$SHUKKA_OUT` into
   `./shukka-out/<run-id>/`. This also happens when the workload fails.
   If an instance does not come up, shukka destroys it and rents the next
   offer, up to `--max-offers` (default 3). A create error, a host error in
   `status_msg`, `--ready-timeout` and a refused ssh all count. A failure
   after the workload starts does not. `--offer ID` rents one offer only.
8. **Destroy**, retry up to 4 times, then poll until the instance has gone
   from `show instances`.

The exit code is the workload's exit code. Other codes: 1 for an
infrastructure error, 2 for no matching offer, 3 if destroy failed after a
successful workload, 4 for no confirmation, and 130 for an interrupt.

## Cleanup and recovery

- Destroy runs in a `finally` block, with SIGINT, SIGTERM and SIGHUP ignored
  while it runs. SIGTERM and SIGHUP are handled like Ctrl-C.
- Each run has a JSON state file in `$XDG_STATE_HOME/shukka/runs/` (override
  with `SHUKKA_STATE_DIR`). The file records the phase, the instance id, the
  owner pid and a history.
- If destroy cannot be confirmed, shukka prints a large warning with the
  instance id and the commands to fix it, and exits non-zero. It never fails
  silently.
- A failed instance lookup never proves that an instance is gone.
  After an uncertain create, shukka retains the unresolved state and stops fallback.
  A later `cleanup` can recover the instance by its label.
  If no instance appears, check the provider console; shukka cannot prove that the create failed.
- Artifact collection cannot prevent the destroy attempt, even if the transfer times out
  or the local state disk is full. Artifact failure gives a nonzero exit code.
  Shukka preserves any partial local download, then destroys the instance to stop charges.
  Remote artifacts are not recoverable after destruction.
- `shukka run` warns about unfinished runs whose client process has died.
- `shukka cleanup` is idempotent:
  - It destroys the instance of every unfinished run whose client has died.
    Add `--force` to include runs whose client looks alive.
  - If a run was killed between the create request and the save of its id,
    cleanup finds the instance by its label.
  - It sweeps the account for `shukka-*` instances. If such an instance has
    no local state (for example, it is from another machine), cleanup reports
    it as an ORPHAN and exits 1. Add `--orphans` to destroy those instances.
- The container's onstart hook starts a watchdog, before SSH or job upload.
  The client checks that it is present before it uploads or runs the job.
  The watchdog destroys the instance in two cases:
  - The client sends no heartbeat for `--heartbeat-timeout` (default
    10 min; 0 turns it off). The client touches `heartbeat` on the instance
    about every 30 s, until it starts to destroy the instance. A SIGKILL, a
    laptop that sleeps or a lost network all stop the heartbeat.
  - The hard cap is reached. It includes `--ready-timeout`, a 25 min preparation
    allowance, `--max-duration`, a 30 min collection allowance, and `--watchdog-grace`
    (default 15 min). The cap starts in the onstart hook.
  Before the first SSH heartbeat, the hard cap protects the instance.
  A live heartbeat cannot extend that cap. The watchdog retries failed destroy requests.
  The self-destroy uses Vast's per-instance key. A live test confirmed that
  this key can destroy its own instance.
- If the bootstrap process dies without an exit code (for example, an OOM
  kill), the client stops the wait, reports it, and destroys the instance.
- `shukka list [--active]` and `shukka status [run-id]` show the state.

## Testing

```bash
nix shell nixpkgs#python3 -c python -m unittest discover -s tests -v
nix build   # also runs the tests
```

- `tests/test_e2e.py` runs the whole CLI against `MockProvider`. The mock
  keeps its fake account in a JSON file, so a killed client and a later
  `cleanup` see the same instances. `LocalTransport` runs the "remote" side
  with local bash, and a stub `nix` runs the fixture app.
  - It covers: success with log and artifacts, dry run, no offer, workload
    failure, the `--max-duration` limit, SIGTERM and SIGINT, SIGKILL
    followed by `cleanup`, the heartbeat watchdog after a SIGKILL, a
    heartbeat that keeps a live run alive, a killed bootstrap, a lost
    create response, a ready timeout, a transient destroy failure, the
    orphan sweep, and the confirmation rule.
  - `SHUKKA_WATCHDOG_CMD` replaces the Vast self-destroy command. The
    heartbeat tests use it to destroy the mock instance.
  - `SHUKKA_E2E_REAL_NIX=1` runs it with the real local `nix`, which evaluates
    the fixture flake.
- `tests/test_vast.py` tests `VastProvider` against `tests/fake_vastai`. The
  fake copies the 1.5.6 CLI's `--raw` output, including its habit of
  printing HTTP errors as text with exit 0.

Mock fault injection: set `SHUKKA_MOCK_FAIL` to a comma list of
`create`, `ready` and `destroy-once`.

## Limitations and unfinished work

- **Few real runs.** The live runs found two CLI quirks that are now
  handled: `create instance` can return `success: false` with a valid
  `new_contract`, and `destroy instance` asks `[y/N]` unless it gets `--yes`.
  Other quirks can exist. Keep `--max-duration` short and watch the Vast
  console for the first runs of a new workload.
- **The watchdog depends on the container and onstart hook.** It uses the `CONTAINER_ID`
  and `CONTAINER_API_KEY` that Vast injects. If the container never starts,
  the hook fails, or required tools cannot be installed, no working watchdog exists.
  A connected client refuses to upload the job without a watchdog and attempts destruction.
  A client killed before container start cannot guarantee cleanup; use `shukka cleanup`
  and the provider console for recovery. Full protection needs a provider-side expiry
  or an independent controller.
- The Nix install runs on every run (about 1–2 min). There is no image with
  Nix built in, and no persistent store or binary cache. To add a CUDA cache,
  use `--nix-config 'extra-substituters = https://cache.nixos-cuda.org'`
  together with its `extra-trusted-public-keys`.
- Large CUDA closures (PyTorch and similar) can take a long time to fetch or
  build on the instance, and billing continues during that time.
- The build sandbox is off in the container (`sandbox = false`), because
  containers usually lack user namespaces.
- The driver library linking expects the NVIDIA container runtime layout
  (`/usr/lib/x86_64-linux-gnu/libcuda.so*`). This layout was correct on two
  live hosts, and a Nix-built CUDA 12.8 binary found `libcuda` through it.
  Build against a CUDA version that the host driver supports, and filter
  with `--min-cuda`: nixpkgs defaults to CUDA 13.x, and CUDA 12.4 is gone.
- With `--init none`, no Nix daemon runs. The installer self-test reports a
  daemon socket error, but `nix` as root uses the store directly and works.
- An upload of a local flake sends the whole directory (except `.git` and
  `result`), untracked files included. A flake in git normally sees only
  tracked files.
- **Job mode is tested on the mock only.** For a `app` job, the instance
  still evaluates the flake (`nix run <flake>#<app>`). Shipping the
  evaluated derivation instead (`nix copy --derivation`) is not done yet.
  Then the instance would build exactly what the client evaluated.
- **shukka does not build or push OCI images.** The flake can build it with `dockerTools`, but that needs a
  Linux builder or CI. Use public images only: registry credentials for a
  private image would reach the host, and hosts get no secrets.
- Only on-demand instances are supported: no interruptible bids, no
  multi-node, no volumes.
- The compute estimate counts the offer price only. Storage and bandwidth are
  extra, and download prices differ 15-fold between hosts. A 30 min Nix run
  that fetched CUDA cost $0.26 against the old $0.03 estimate.
- Artifacts are downloaded only at the end, as one tar stream over ssh. The
  download does not resume.
- The `ssh` host key is accepted on first use (`accept-new`), and host keys
  are remembered in `~/.ssh/known_hosts`. Vast reuses host and port pairs,
  so a reused pair can cause a host key mismatch.
- If a run is killed with SIGKILL, it holds its instance until the
  heartbeat watchdog fires (10 min by default) or you run `shukka cleanup`.
  The local state stays "running" until `shukka cleanup` runs.

## License

MIT. See [LICENSE](LICENSE).
