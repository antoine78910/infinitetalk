#!/usr/bin/env bash
# Machine entrypoint. Start command (set by the MassContent server; rm first so a restarted container clones again):
#   bash -c "rm -rf /opt/infinitetalk && git clone --depth 1 https://github.com/antoine78910/infinitetalk /opt/infinitetalk && bash /opt/infinitetalk/scripts/boot.sh"
# Serves /workspace/logs (and nothing else) on :8189, runs setup-prod.sh, then the worker loop.
set -uo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
LOGS=/workspace/logs
PY=/workspace/venv/bin/python
mkdir -p "$LOGS"
exec > >(tee -a "$LOGS/boot.log") 2>&1

nohup "$PY" -m http.server 8189 --directory "$LOGS" > /dev/null 2>&1 &

bash "$HERE/setup-prod.sh"
rc=$?
if [ "$rc" -ne 0 ]; then
  reason=error
  [ "$rc" -eq 3 ] && reason=comfyui-failed
  echo "setup-prod.sh failed (exit $rc): asking the server to stop this machine ($reason)"
  "$PY" "$HERE/worker.py" --terminate "$reason"
  exit 1
fi
exec "$PY" -u "$HERE/worker.py"
