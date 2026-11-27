# Source me (after config.sh). Small helpers shared by the scripts.
say() { echo "[$(date +%T)] $*"; }
die() { say "ERROR: $*"; exit 1; }

# start_server LOGFILE ENVSTR ARGS...  : start llama-server in the background on $PORT, wait for /health (up to 15 min)
start_server() {
  local log=$1 envs=$2; shift 2
  [ -x "$SERVER_BIN" ] || die "llama-server not found at $SERVER_BIN (run scripts/reproduce.sh or set SERVER_BIN)"
  curl -sf "localhost:$PORT/health" >/dev/null 2>&1 && die "port $PORT is busy"
  mkdir -p "$(dirname "$log")"
  env $envs setsid "$SERVER_BIN" "$@" --port "$PORT" > "$log" 2>&1 < /dev/null &
  SPID=$!
  for _ in $(seq 1 900); do
    curl -sf "localhost:$PORT/health" >/dev/null 2>&1 && return 0
    kill -0 $SPID 2>/dev/null || { say "server exited; last log lines:"; tail -5 "$log"; return 1; }
    sleep 1
  done
  say "server did not become healthy"; return 1
}
stop_server() { [ -n "${SPID:-}" ] || return 0; kill $SPID 2>/dev/null; sleep 2; kill -9 $SPID 2>/dev/null; wait $SPID 2>/dev/null; SPID=""; }

sha256_of() { sha256sum "$1" | cut -d' ' -f1; }
