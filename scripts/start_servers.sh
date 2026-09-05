#!/usr/bin/env bash
# Idempotent: serves the eval explorer + run reports. Safe to run every session start.
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PORT=8871

if ! ss -ltn "sport = :${PORT}" 2>/dev/null | grep -q LISTEN; then
    # Serve the project root so /eval_dashboard/ and /models/<run>/report.html both resolve.
    nohup python3 -m http.server "${PORT}" --directory "${PROJECT_DIR}" \
        >"${PROJECT_DIR}/outputs/eval_server.log" 2>&1 &
    disown
fi

echo "Eval explorer: http://localhost:${PORT}/eval_dashboard/"
echo "Run reports:   http://localhost:${PORT}/models/<run>/report.html"
