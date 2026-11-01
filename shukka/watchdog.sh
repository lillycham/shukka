# Runs from the provider's onstart hook, independently of the SSH client.
# The client must verify watchdog.ready before it uploads or runs a job.
set -uo pipefail
umask 077
W=${SHUKKA_WORK:-/workspace/shukka}
mkdir -p "$W" || exit 1
exec >> "$W/watchdog.log" 2>&1
printf '%s\n' "$BASHPID" > "$W/watchdog.pid"
start=$(date +%s)

# Install curl here, rather than waiting for the client bootstrap.
if [ -z "${SHUKKA_WATCHDOG_CMD:-}" ]; then
  if ! command -v curl >/dev/null; then
    export DEBIAN_FRONTEND=noninteractive
    timeout -k 5 120 bash -c '
      apt-get update -qq || exit 1
      apt-get install -y -qq --no-install-recommends curl ca-certificates
    ' || exit 1
  fi
  if [ -z "${CONTAINER_API_KEY:-}" ] || [ -z "${CONTAINER_ID:-}" ]; then
    echo '[shukka] watchdog: missing instance credentials'
    exit 1
  fi
fi

self_destroy() {
  if [ -n "${SHUKKA_WATCHDOG_CMD:-}" ]; then
    timeout -k 5 30 bash -c "$SHUKKA_WATCHDOG_CMD"
    return
  fi
  curl --connect-timeout 10 --max-time 30 -fsS -X DELETE \
    -H "Authorization: Bearer $CONTAINER_API_KEY" \
    "https://console.vast.ai/api/v0/instances/$CONTAINER_ID/"
}

mtime() {
  stat -c %Y "$1" 2>/dev/null || stat -f %m "$1"
}

cap=$SHUKKA_WATCHDOG_S
hb=$SHUKKA_HEARTBEAT_TIMEOUT_S
poll=15
if [ "$cap" -lt 60 ] || { [ "$hb" -gt 0 ] && [ "$hb" -lt 60 ]; }; then
  poll=1
fi
printf '%s\n' "watchdog armed: heartbeat timeout ${hb}s, hard cap ${cap}s" > "$W/watchdog.ready"
cat "$W/watchdog.ready"
while sleep "$poll"; do
  now=$(date +%s)
  if [ $(( now - start )) -ge "$cap" ]; then
    reason="hard cap of ${cap}s reached"
    break
  fi
  # Heartbeats start when SSH connects. Until then the hard cap protects the rental.
  if [ "$hb" -eq 0 ] || [ ! -f "$W/heartbeat" ]; then
    continue
  fi
  if [ $(( now - $(mtime "$W/heartbeat") )) -gt "$hb" ]; then
    reason="no client heartbeat for ${hb}s"
    break
  fi
done

echo "[shukka] watchdog: $reason; destroying instance ${SHUKKA_INSTANCE_ID:-${CONTAINER_ID:-?}}"
until self_destroy; do
  echo '[shukka] watchdog: self-destroy failed; retry in 15s'
  sleep 15
done
