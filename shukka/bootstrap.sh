#!/usr/bin/env bash
# shukka remote bootstrap. Runs detached in the work directory on the
# instance; its output goes to run.log, its result to exit_code.
#
# Inputs (from env.sh, written by the client next to this file):
#   SHUKKA_FLAKE        flake app ref, e.g. github:me/repo#train or path:$W/flake#app
#   SHUKKA_ARGS_FILE    file with NUL-separated arguments for the app
#   SHUKKA_NIX_CONFIG   extra nix.conf lines
#   SHUKKA_INSTALL_NIX  1 to install Nix if it is missing
#   SHUKKA_WATCHDOG_S   seconds after which the instance tries to destroy itself

set -uo pipefail
W="$(cd "$(dirname "$0")" && pwd)"
cd "$W" || exit 1
# shellcheck disable=SC1091
. ./env.sh

finish() {
  echo "$1" > "$W/exit_code.tmp" && mv "$W/exit_code.tmp" "$W/exit_code"
  exit "$1"
}
trap 'echo "[shukka] bootstrap terminated"; finish 143' TERM INT
log() { echo "[shukka] $*"; }

export SHUKKA_OUT="$W/out"
mkdir -p "$SHUKKA_OUT"

# Vast's onstart hook saves the container env (CONTAINER_ID etc.) here,
# because ssh sessions do not always inherit it.
[ -f /root/.shukka-container-env ] && set -a && . /root/.shukka-container-env && set +a

need_pkgs=()
command -v curl >/dev/null || need_pkgs+=(curl ca-certificates)
command -v xz >/dev/null || need_pkgs+=(xz-utils)
if [ ${#need_pkgs[@]} -gt 0 ] && command -v apt-get >/dev/null && ! command -v nix >/dev/null; then
  log "installing ${need_pkgs[*]}"
  DEBIAN_FRONTEND=noninteractive apt-get update -qq && \
    DEBIAN_FRONTEND=noninteractive apt-get install -y -qq --no-install-recommends "${need_pkgs[@]}" \
    || { log "apt-get failed"; finish 90; }
fi

# Best-effort dead-man switch: if the client vanishes, the instance tries to
# destroy itself through the Vast API with its own restricted key.
if [ -n "${SHUKKA_WATCHDOG_S:-}" ] && [ -n "${CONTAINER_API_KEY:-}" ] && [ -n "${CONTAINER_ID:-}" ]; then
  (
    sleep "$SHUKKA_WATCHDOG_S"
    echo "[shukka] watchdog fired after ${SHUKKA_WATCHDOG_S}s; destroying instance $CONTAINER_ID"
    curl -fsS -X DELETE -H "Authorization: Bearer $CONTAINER_API_KEY" \
      "https://console.vast.ai/api/v0/instances/$CONTAINER_ID/" || true
  ) >> "$W/watchdog.log" 2>&1 &
  log "watchdog armed: ${SHUKKA_WATCHDOG_S}s"
fi

load_nix() {
  for p in /nix/var/nix/profiles/default/etc/profile.d/nix-daemon.sh "$HOME/.nix-profile/etc/profile.d/nix.sh"; do
    # shellcheck disable=SC1090
    [ -e "$p" ] && . "$p"
  done
  command -v nix >/dev/null
}

if ! command -v nix >/dev/null && ! load_nix; then
  if [ "${SHUKKA_INSTALL_NIX:-0}" != 1 ]; then
    log "nix not found and SHUKKA_INSTALL_NIX is not 1"; finish 91
  fi
  log "installing Nix (Determinate installer, no init system)"
  curl --proto '=https' --tlsv1.2 -sSfL https://install.determinate.systems/nix \
    | sh -s -- install linux --init none --no-confirm \
    || { log "Nix install failed"; finish 92; }
  load_nix || { log "nix still not on PATH after install"; finish 92; }
fi
log "$(nix --version)"

# Containers usually lack user namespaces, so the build sandbox is off.
NIX_CONFIG="experimental-features = nix-command flakes
sandbox = false
${SHUKKA_NIX_CONFIG:-}"
export NIX_CONFIG

# Nix-built CUDA programs look for the driver in /run/opengl-driver/lib.
# The NVIDIA container runtime injects it under the distro's lib dir.
for d in /usr/lib/x86_64-linux-gnu /usr/lib64 /usr/local/nvidia/lib64; do
  if compgen -G "$d/libcuda.so*" >/dev/null; then
    mkdir -p /run/opengl-driver/lib
    for f in "$d"/libcuda.so* "$d"/libnvidia-*.so*; do
      [ -e "$f" ] && ln -sf "$f" /run/opengl-driver/lib/
    done
    log "linked NVIDIA driver libraries from $d into /run/opengl-driver/lib"
    break
  fi
done
command -v nvidia-smi >/dev/null && nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader

args=()
if [ -n "${SHUKKA_ARGS_FILE:-}" ] && [ -s "$SHUKKA_ARGS_FILE" ]; then
  while IFS= read -r -d '' a; do args+=("$a"); done < "$SHUKKA_ARGS_FILE"
fi

log "nix run $SHUKKA_FLAKE -- ${args[*]:-}"
nix run "$SHUKKA_FLAKE" -- "${args[@]}" &
child=$!
trap 'log "terminating workload"; kill -TERM $child 2>/dev/null; wait $child; finish 143' TERM INT
wait $child
rc=$?
log "workload exited with $rc"
finish "$rc"
