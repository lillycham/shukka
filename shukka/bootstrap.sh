#!/usr/bin/env bash
# shukka remote bootstrap. Runs detached in the work directory on the
# instance; its output goes to run.log, its result to exit_code.
#
# Inputs (from env.sh, written by the client next to this file):
#   SHUKKA_MODE         nix: install Nix and `nix run` the flake
#                       command: run SHUKKA_COMMAND_FILE as is (OCI images)
#   SHUKKA_ARGS_FILE    file with NUL-separated arguments for the app
#   nix mode:
#     SHUKKA_FLAKE        flake app ref, e.g. github:me/repo#train or path:$W/flake#app
#     SHUKKA_NIX_CONFIG   extra nix.conf lines
#     SHUKKA_INSTALL_NIX  1 to install Nix if it is missing
#   command mode:
#     SHUKKA_COMMAND_FILE file with the NUL-separated command to run
#   SHUKKA_INSTANCE_ID  the provider's instance id

set -uo pipefail
W="$(cd "$(dirname "$0")" && pwd)"
cd "$W" || exit 1
# shellcheck disable=SC1091
. ./env.sh

finish() {
  echo "$1" > "$W/exit_code.tmp" && mv "$W/exit_code.tmp" "$W/exit_code"
  exit "$1"
}
log() { echo "[shukka] $*"; }

# Called by the TERM/INT trap.
# shellcheck disable=SC2329
terminate_bootstrap() {
  log "bootstrap terminated"
  finish 143
}
trap 'terminate_bootstrap' TERM INT

export SHUKKA_OUT="$W/out"
mkdir -p "$SHUKKA_OUT"

# The provider onstart hook arms this before any client preparation.
cat "$W/watchdog.ready" || finish 95

mode=${SHUKKA_MODE:-nix}
install_bootstrap_tools() {
  if [ "$mode" != nix ]; then
    return
  fi
  if command -v nix >/dev/null || command -v xz >/dev/null; then
    return
  fi
  log "installing xz-utils"
  export DEBIAN_FRONTEND=noninteractive
  if ! apt-get update -qq; then
    log "apt-get update failed"
    finish 90
  fi
  if ! apt-get install -y -qq --no-install-recommends xz-utils; then
    log "apt-get install failed"
    finish 90
  fi
}
install_bootstrap_tools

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

read_nul() {
  local f=$1 a
  out_arr=()
  if [ ! -s "$f" ]; then
    return
  fi
  while IFS= read -r -d '' a; do
    out_arr+=("$a")
  done < "$f"
}
read_nul "${SHUKKA_ARGS_FILE:-/dev/null}"
args=("${out_arr[@]}")

case "$mode" in
  nix)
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
    NIX_CONFIG=$'experimental-features = nix-command flakes\nsandbox = false\n'"${SHUKKA_NIX_CONFIG:-}"
    export NIX_CONFIG
    cmd=(nix run "$SHUKKA_FLAKE" --)
    ;;
  command)
    read_nul "$SHUKKA_COMMAND_FILE"
    cmd=("${out_arr[@]}")
    [ ${#cmd[@]} -gt 0 ] || { log "empty command"; finish 93; }
    ;;
  *) log "unknown SHUKKA_MODE $mode"; finish 94 ;;
esac

log "${cmd[*]} ${args[*]:-}"
"${cmd[@]}" "${args[@]}" &
child=$!
# Called by the TERM/INT trap.
# shellcheck disable=SC2329
terminate_workload() {
  log "terminating workload"
  kill -TERM "$child" 2>/dev/null
  wait "$child"
  finish 143
}
trap 'terminate_workload' TERM INT
wait $child
rc=$?
log "workload exited with $rc"
finish "$rc"
