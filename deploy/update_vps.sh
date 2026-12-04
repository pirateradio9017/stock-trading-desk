#!/usr/bin/env bash
set -euo pipefail

APP_DIR="/opt/stock-trading-desk"
BRANCH="${DESK_BRANCH:-main}"

if [[ "${EUID}" -ne 0 ]]; then
  echo "[ERROR] 请使用 root 或 sudo 运行此脚本。" >&2
  exit 1
fi

echo "==> 拉取最新代码 (${BRANCH})..."
git -C "${APP_DIR}" fetch origin "${BRANCH}"
git -C "${APP_DIR}" checkout "${BRANCH}"
git -C "${APP_DIR}" reset --hard "origin/${BRANCH}"

echo "==> 同步 Python 依赖..."
"${APP_DIR}/.venv/bin/pip" install --quiet -r "${APP_DIR}/requirements.txt"

if [[ -f "${APP_DIR}/.env" ]]; then
  if grep -qE '^DEEPSEEK_MODEL=deepseek-v4-pro[[:space:]]*$' "${APP_DIR}/.env"; then
    echo "==> 自动切换 .env 为分级路由: DEEPSEEK_MODEL=deepseek-flash + DEEPSEEK_PRO_MODEL=deepseek-v4-pro..."
    sed -i 's/^DEEPSEEK_MODEL=deepseek-v4-pro[[:space:]]*$/DEEPSEEK_MODEL=deepseek-flash/' "${APP_DIR}/.env"
  fi
  grep -qE '^DEEPSEEK_PRO_MODEL=' "${APP_DIR}/.env" || echo 'DEEPSEEK_PRO_MODEL=deepseek-v4-pro' >> "${APP_DIR}/.env"
  grep -qE '^DEEPSEEK_USE_PRO_FOR_REBALANCE=' "${APP_DIR}/.env" || echo 'DEEPSEEK_USE_PRO_FOR_REBALANCE=1' >> "${APP_DIR}/.env"
  grep -qE '^DEEPSEEK_REASONING_EFFORT=' "${APP_DIR}/.env" || echo 'DEEPSEEK_REASONING_EFFORT=low' >> "${APP_DIR}/.env"
  grep -qE '^DEEPSEEK_EVENT_THINKING=' "${APP_DIR}/.env" || echo 'DEEPSEEK_EVENT_THINKING=disabled' >> "${APP_DIR}/.env"
  grep -qE '^DESK_NEWS_EVENT_SEC=' "${APP_DIR}/.env" || echo 'DESK_NEWS_EVENT_SEC=12' >> "${APP_DIR}/.env"
  grep -qE '^DESK_LIVE_EVENT_SEC=' "${APP_DIR}/.env" || echo 'DESK_LIVE_EVENT_SEC=6' >> "${APP_DIR}/.env"
  grep -qE '^DESK_RESEARCH_CHECK_SEC=' "${APP_DIR}/.env" || echo 'DESK_RESEARCH_CHECK_SEC=15' >> "${APP_DIR}/.env"
  # 仅迁移旧默认高频研判间隔，保留用户自定义的特殊值
  sed -i 's/^DESK_RESEARCH_ACTIVE_MIN=20[[:space:]]*$/DESK_RESEARCH_ACTIVE_MIN=45/' "${APP_DIR}/.env"
  sed -i 's/^DESK_RESEARCH_NIGHT_MIN=30[[:space:]]*$/DESK_RESEARCH_NIGHT_MIN=90/' "${APP_DIR}/.env"
  sed -i 's/^DESK_RESEARCH_WEEKDAY_IDLE_MIN=60[[:space:]]*$/DESK_RESEARCH_WEEKDAY_IDLE_MIN=120/' "${APP_DIR}/.env"
  sed -i 's/^DESK_RESEARCH_IDLE_MIN=120[[:space:]]*$/DESK_RESEARCH_IDLE_MIN=360/' "${APP_DIR}/.env"
  sed -i 's/^DESK_RESEARCH_SHOCK_MIN=12[[:space:]]*$/DESK_RESEARCH_SHOCK_MIN=20/' "${APP_DIR}/.env"
fi

echo "==> 更新 systemd 服务并重启..."
cp "${APP_DIR}/deploy/stock-trading-desk.service" /etc/systemd/system/stock-trading-desk.service
systemctl daemon-reload
systemctl restart stock-trading-desk.service

sleep 2
PORT="$(grep -E '^DESK_PORT=' "${APP_DIR}/.env" 2>/dev/null | tail -n 1 | cut -d= -f2- | tr -d '\r\"'\'' ' || true)"
PORT="${PORT:-8787}"

echo "==> 健康检查:"
HEALTH_JSON=""
for _i in {1..15}; do
  if HEALTH_JSON="$(curl -fsS "http://127.0.0.1:${PORT}/api/health" 2>/dev/null)"; then
    break
  fi
  sleep 1
done
if [[ -z "${HEALTH_JSON}" ]]; then
  echo "[ERROR] 服务端口 ${PORT} 在 15 秒内未就绪" >&2
  exit 1
fi
printf '%s\n' "${HEALTH_JSON}" | "${APP_DIR}/.venv/bin/python" -m json.tool

if [[ "${SKIP_REFRESH:-0}" != "1" ]]; then
  ADMIN_TOKEN="$(grep -E '^DESK_ADMIN_TOKEN=' "${APP_DIR}/.env" 2>/dev/null | tail -n 1 | cut -d= -f2- | tr -d '\r\"'\'' ' || true)"
  if [[ -n "${ADMIN_TOKEN}" ]]; then
    echo "==> 触发守护进程后台立即刷新一轮研判 (state/live/news)..."
    if curl -fsS -X POST "http://127.0.0.1:${PORT}/api/admin/run-pipeline" \
      -H "X-Admin-Token: ${ADMIN_TOKEN}" | "${APP_DIR}/.venv/bin/python" -m json.tool; then
      echo "==> 后台研判已启动（约 60-90 秒后刷新线上 state.json，可用 journalctl -u stock-trading-desk -f 查看进度）。"
    else
      echo "[WARN] /api/admin/run-pipeline 触发失败，改用 systemd-run 后台执行一轮 pipeline..."
      systemd-run --no-block --collect --unit="stock-desk-refresh-$(date +%s)" \
        --property="WorkingDirectory=${APP_DIR}" \
        --property="EnvironmentFile=${APP_DIR}/.env" \
        "${APP_DIR}/.venv/bin/python" -m src.pipeline
    fi
  else
    echo "==> 未配置 DESK_ADMIN_TOKEN，使用 systemd-run 后台立即刷新一轮研判 (约 60-90 秒)..."
    systemd-run --no-block --collect --unit="stock-desk-refresh-$(date +%s)" \
      --property="WorkingDirectory=${APP_DIR}" \
      --property="EnvironmentFile=${APP_DIR}/.env" \
      "${APP_DIR}/.venv/bin/python" -m src.pipeline
  fi
fi
