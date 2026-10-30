# Test workload. Writes to $SHUKKA_OUT; behaviour depends on the first arg.
echo "hello from the workload: $*"
mkdir -p "$SHUKKA_OUT/sub"
echo "args: $*" > "$SHUKKA_OUT/result.txt"
echo nested > "$SHUKKA_OUT/sub/nested.txt"
if command -v nvidia-smi >/dev/null; then nvidia-smi -L > "$SHUKKA_OUT/gpus.txt"; fi
case "${1:-}" in
  fail) echo "failing on purpose" >&2; exit 7 ;;
  sleep) echo "sleeping ${2:-30}s"; sleep "${2:-30}"; echo "woke up" ;;
  diebootstrap) echo "killing the bootstrap"; kill -9 "$PPID"; sleep 5 ;;
esac
echo "workload done"
