#!/usr/bin/env bash
set -euo pipefail

# Restricted SSH forced-command wrapper installed at /usr/local/bin/deploy-stock-desk.sh
# Bound to a dedicated ed25519 key in /root/.ssh/authorized_keys with:
#   command="/usr/local/bin/deploy-stock-desk.sh",no-port-forwarding,no-X11-forwarding,no-agent-forwarding,no-pty,no-user-rc
# Accepts ONLY: "deploy <40-hex-commit-sha> <0|1>"

RAW_CMD="${SSH_ORIGINAL_COMMAND:-}"
if [[ ! "${RAW_CMD}" =~ ^deploy[[:space:]]+([0-9a-f]{40})[[:space:]]+([01])$ ]]; then
  echo "[DENIED] Restricted deploy key only accepts: 'deploy <40-hex-sha> <0|1>'" >&2
  exit 1
fi

COMMIT_SHA="${BASH_REMATCH[1]}"
SKIP_VAL="${BASH_REMATCH[2]}"

exec env \
  DESK_COMMIT="${COMMIT_SHA}" \
  SKIP_REFRESH="${SKIP_VAL}" \
  DESK_REQUIRE_ON_BRANCH="1" \
  bash /opt/stock-trading-desk/current/deploy/update_vps.sh
