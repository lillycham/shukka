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
#   SHUKKA_WATCHDOG_S   hard cap: seconds after which the instance destroys itself
#   SHUKKA_HEARTBEAT_TIMEOUT_S  destroy if $W/heartbeat is this stale (0 = off)
#   SHUKKA_WATCHDOG_CMD optional command that replaces the Vast self-destroy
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
trap 'echo "[shukka] bootstrap terminated"; finish 143' TERM INT
log() { echo "[shukka] $*"; }

export SHUKKA_OUT="$W/out"
mkdir -p "$SHUKKA_OUT"

# Vast's onstart hook saves the container env (CONTAINER_ID etc.) here,
# because ssh sessions do not always inherit it.
[ -f /root/.shukka-container-env ] && set -a && . /root/.shukka-container-env && set +a

mode=${SHUKKA_MODE:-nix}
need_pkgs=()
command -v curl >/dev/null || need_pkgs+=(curl ca-certificates)
[ "$mode" = nix ] && ! command -v xz >/dev/null && need_pkgs+=(xz-utils)
if [ ${#need_pkgs[@]} -gt 0 ] && command -v apt-get >/dev/null && ! command -v nix >/dev/null; then
  log "installing ${need_pkgs[*]}"
  DEBIAN_FRONTEND=noninteractive apt-get update -qq && \
    DEBIAN_FRONTEND=noninteractive apt-get install -y -qq --no-install-recommends "${need_pkgs[@]}" \
    || { log "apt-get failed"; finish 90; }
fi

# Dead-man switch: the instance destroys itself when the client's heartbeat
# goes stale (SHUKKA_HEARTBEAT_TIMEOUT_S, 0 = off) or at the hard cap
# (SHUKKA_WATCHDOG_S). On Vast it uses the instance's own restricted key;
# SHUKKA_WATCHDOG_CMD replaces that (the mock tests use it).
self_destroy() {
  if [ -n "${SHUKKA_WATCHDOG_CMD:-}" ]; then
    bash -c "$SHUKKA_WATCHDOG_CMD"
  else
    curl -fsS -X DELETE -H "Authorization: Bearer $CONTAINER_API_KEY" \
      "https://console.vast.ai/api/v0/instances/$CONTAINER_ID/"
  fi
}
mtime() { stat -c %Y "$1" 2>/dev/null || stat -f %m "$1"; }

cap=${SHUKKA_WATCHDOG_S:-0}
hb=${SHUKKA_HEARTBEAT_TIMEOUT_S:-0}
can_destroy=0
if [ -n "${SHUKKA_WATCHDOG_CMD:-}" ]; then
  can_destroy=1
elif [ -n "${CONTAINER_API_KEY:-}" ] && [ -n "${CONTAINER_ID:-}" ]; then
  if command -v curl >/dev/null; then can_destroy=1
  else log "WARNING: no curl in the image, so the watchdog is off; only the client can destroy this instance"
  fi
fi
if [ "$can_destroy" = 1 ] && { [ "$cap" -gt 0 ] || [ "$hb" -gt 0 ]; }; then
  touch "$W/heartbeat"
  (
    trap - TERM INT
    echo "$BASHPID" > "$W/watchdog.pid"
    start=$(date +%s)
    poll=15
    if [ "$hb" -gt 0 ] && [ "$hb" -lt 60 ]; then poll=$(( hb / 4 > 0 ? hb / 4 : 1 )); fi
    while sleep "$poll"; do
      now=$(date +%s)
      if [ "$cap" -gt 0 ] && [ $(( now - start )) -ge "$cap" ]; then
        reason="hard cap of ${cap}s reached"; break
      fi
      # mtime has whole-second resolution, so compare strictly.
      if [ "$hb" -gt 0 ] && [ $(( now - $(mtime "$W/heartbeat") )) -gt "$hb" ]; then
        reason="no client heartbeat for ${hb}s"; break
      fi
    done
    echo "[shukka] watchdog: $reason; destroying instance ${SHUKKA_INSTANCE_ID:-${CONTAINER_ID:-?}}"
    self_destroy || echo "[shukka] watchdog: self-destroy failed"
  ) >> "$W/watchdog.log" 2>&1 &
  log "watchdog armed: heartbeat timeout ${hb}s, hard cap ${cap}s"
fi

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

read_nul() { local f=$1 a; out_arr=(); [ -s "$f" ] || return 0; while IFS= read -r -d '' a; do out_arr+=("$a"); done < "$f"; }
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
trap 'log "terminating workload"; kill -TERM $child 2>/dev/null; wait $child; finish 143' TERM INT
wait $child
rc=$?
log "workload exited with $rc"
finish "$rc"
