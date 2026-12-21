#!/usr/bin/env bash
set -euo pipefail

# Stock Trading Desk v2.0 — 可复现、原子切换、失败自动回滚的 VPS 更新脚本
# 可选环境变量：
#   DESK_BRANCH=main                跟踪分支
#   DESK_COMMIT=<full_or_short_sha> 锁定精确已验证提交（推荐生产环境指定）
#   DESK_PIP_USE_LOCK=1             默认优先使用 requirements.lock.txt 锁版本安装
#   DESK_KEEP_RELEASES=5            保留最近 N 个历史发布目录供回滚
#   SKIP_REFRESH=0                  设为 1 跳过更新后触发一轮后台研判

APP_DIR="/opt/stock-trading-desk"
RELEASES_DIR="${APP_DIR}/releases"
REPO_CACHE="${APP_DIR}/repo"
CURRENT_LINK="${APP_DIR}/current"
DATA_DIR="${APP_DIR}/data"
SERVICE_USER="stockdesk"
BRANCH="${DESK_BRANCH:-main}"
TARGET_COMMIT="${DESK_COMMIT:-}"
USE_LOCK="${DESK_PIP_USE_LOCK:-1}"
KEEP_RELEASES="${DESK_KEEP_RELEASES:-5}"

if [[ "${EUID}" -ne 0 ]]; then
  echo "[ERROR] 请使用 root 或 sudo 运行此脚本。" >&2
  exit 1
fi

# 宿主机级串行部署锁（与 1.6 GiB RAM 红线对齐，防止交易台/筛选台/CI 并发构建触发 OOM）
DEPLOY_LOCK="/var/lock/stock-vps-serial-deploy.lock"
if command -v flock >/dev/null 2>&1; then
  mkdir -p /var/lock
  exec 9>"${DEPLOY_LOCK}"
  if ! flock -w 240 9; then
    echo "[ERROR] 获取宿主机串行部署锁 ${DEPLOY_LOCK} 超时（240s），为防 1.6 GiB OOM 终止并发部署。" >&2
    exit 1
  fi
fi

ensure_service_user() {
  if ! id -u "${SERVICE_USER}" >/dev/null 2>&1; then
    useradd --system --no-create-home --shell /usr/sbin/nologin "${SERVICE_USER}"
  fi
  mkdir -p "${RELEASES_DIR}" "${DATA_DIR}/snapshots" "${DATA_DIR}/batches"
  chown -R "${SERVICE_USER}:${SERVICE_USER}" "${DATA_DIR}"
  chmod 750 "${DATA_DIR}"
  # 跨台重扫描非 sticky 共享锁目录（root:stockdesk 2770，穿透 PrivateTmp=true 且规避 fs.protected_regular=2）
  install -d -m 2770 -o root -g "${SERVICE_USER}" /run/stock-vps-lock
  if [[ -d /etc/tmpfiles.d ]]; then
    printf 'd /run/stock-vps-lock 2770 root %s -\n' "${SERVICE_USER}" > /etc/tmpfiles.d/stock-vps-lock.conf
  fi
  if [[ -f "${APP_DIR}/.env" ]]; then
    chown "root:${SERVICE_USER}" "${APP_DIR}/.env"
    chmod 640 "${APP_DIR}/.env"
  fi
}

verify_service_health() {
  local port="$1"
  local py_bin="$2"
  local health_json=""
  for _i in $(seq 1 20); do
    if health_json="$(curl -fsS --max-time 4 "http://127.0.0.1:${port}/api/health" 2>/dev/null)"; then
      break
    fi
    sleep 1
  done
  if [[ -z "${health_json}" ]]; then
    echo "[ERROR] /api/health 在 20 秒内未就绪" >&2
    return 1
  fi
  printf '%s\n' "${health_json}" | "${py_bin}" -c '
import json, sys
d = json.load(sys.stdin)
assert d.get("ok") is True, f"health ok != True: {d}"
expected_sha = sys.argv[1]
got_sha = d.get("build_sha")
if expected_sha:
    assert got_sha and got_sha not in ("dev", "local"), f"invalid build_sha: {got_sha}"
    assert got_sha.startswith(expected_sha[:7]) or expected_sha.startswith(got_sha[:7]), (
        f"build_sha mismatch: expected {expected_sha}, got {got_sha}"
    )
if "spa_sha256" in d:
    assert isinstance(d["spa_sha256"], str) and len(d["spa_sha256"]) >= 12, f"invalid spa_sha256: {d}"
print(json.dumps(d, ensure_ascii=False, indent=2))
' "${EXPECTED_SHA:-}" || return 1

  # 若已存在状态文件，进一步验证 /api/state 可读、有有效同步时间与主线
  if [[ -s "${DATA_DIR}/state.json" || -s "${DATA_DIR}/current_batch.json" ]]; then
    local state_json=""
    if ! state_json="$(curl -fsS --max-time 6 "http://127.0.0.1:${port}/api/state" 2>/dev/null)"; then
      echo "[ERROR] /api/state 不可读" >&2
      return 1
    fi
    printf '%s\n' "${state_json}" | "${py_bin}" -c '
import json, sys
s = json.load(sys.stdin)
assert isinstance(s.get("serverSyncedAt"), str) and s["serverSyncedAt"].strip(), "missing serverSyncedAt"
assert isinstance(s.get("mainlines"), list) and len(s["mainlines"]) >= 1, "empty mainlines"
bm = s.get("build_meta") if isinstance(s.get("build_meta"), dict) else {}
bm_sha = str(bm.get("build_sha") or "").strip()
print("[OK] /api/state verified: serverSyncedAt=%s, mainlines=%d, build_sha=%s" % (s["serverSyncedAt"], len(s["mainlines"]), bm_sha or "none"))
if bm_sha == "local":
    print("[WARN] /api/state build_meta.build_sha is legacy \"local\"; will be refreshed by next pipeline run.")
' || return 1
  fi
  return 0
}

ensure_service_user

# 兼容旧版原地部署：若 APP_DIR 本身是 git 仓库且尚无 REPO_CACHE，迁移仓库缓存
if [[ ! -d "${REPO_CACHE}/.git" ]]; then
  if [[ -d "${APP_DIR}/.git" ]]; then
    echo "==> 迁移本地 Git 仓库至只读缓存 ${REPO_CACHE}..."
    git clone --quiet "${APP_DIR}" "${REPO_CACHE}"
    git -C "${REPO_CACHE}" remote set-url origin "$(git -C "${APP_DIR}" remote get-url origin)"
  else
    git clone --quiet --branch "${BRANCH}" "${DESK_REPO_URL:-https://github.com/pirateradio9017/stock-trading-desk.git}" "${REPO_CACHE}"
  fi
fi

echo "==> 拉取远端代码 (${BRANCH})..."
git -C "${REPO_CACHE}" fetch --tags origin "${BRANCH}" --quiet
if [[ -n "${TARGET_COMMIT}" ]]; then
  TARGET_SHA="$(git -C "${REPO_CACHE}" rev-parse --verify "${TARGET_COMMIT}^{commit}")"
  if [[ "${DESK_REQUIRE_ON_BRANCH:-0}" == "1" ]]; then
    if ! git -C "${REPO_CACHE}" merge-base --is-ancestor "${TARGET_SHA}" "origin/${BRANCH}"; then
      echo "[ERROR] 提交 ${TARGET_SHA} 不在 origin/${BRANCH} 历史中，拒绝受限部署。" >&2
      exit 1
    fi
  fi
else
  TARGET_SHA="$(git -C "${REPO_CACHE}" rev-parse --verify "origin/${BRANCH}^{commit}")"
fi
SHORT_SHA="${TARGET_SHA:0:10}"
RELEASE_NAME="$(date -u +%Y%m%dT%H%M%SZ)-${SHORT_SHA}"
RELEASE_DIR="${RELEASES_DIR}/${RELEASE_NAME}"

PREV_RELEASE=""
if [[ -L "${CURRENT_LINK}" ]]; then
  PREV_RELEASE="$(readlink -f "${CURRENT_LINK}" || true)"
fi

echo "==> 构建不可变发布目录 ${RELEASE_DIR} (commit ${SHORT_SHA})..."
mkdir -p "${RELEASE_DIR}"
git -C "${REPO_CACHE}" archive "${TARGET_SHA}" | tar -x -C "${RELEASE_DIR}"
printf '%s\n' "${TARGET_SHA}" > "${RELEASE_DIR}/.release_commit"

echo "==> 创建独立 Python 虚拟环境并安装锁定依赖..."
python3 -m venv "${RELEASE_DIR}/.venv"
"${RELEASE_DIR}/.venv/bin/pip" install --quiet --upgrade pip
if [[ "${USE_LOCK}" == "1" && -f "${RELEASE_DIR}/requirements.lock.txt" ]]; then
  echo "    使用 requirements.lock.txt 锁定依赖版本"
  "${RELEASE_DIR}/.venv/bin/pip" install --quiet -r "${RELEASE_DIR}/requirements.lock.txt"
else
  echo "    使用 requirements.txt 安装依赖"
  "${RELEASE_DIR}/.venv/bin/pip" install --quiet -r "${RELEASE_DIR}/requirements.txt"
fi

# 代码目录仅 root 可写，服务账户 stockdesk 只读
chown -R "root:${SERVICE_USER}" "${RELEASE_DIR}"
chmod -R a+rX,go-w "${RELEASE_DIR}"

if [[ -f "${APP_DIR}/.env" ]]; then
  if grep -qE '^DEEPSEEK_MODEL=deepseek-v4-pro[[:space:]]*$' "${APP_DIR}/.env"; then
    echo "==> 自动切换 .env 为分级路由: DEEPSEEK_MODEL=deepseek-flash + DEEPSEEK_PRO_MODEL=deepseek-v4-pro..."
    sed -i 's/^DEEPSEEK_MODEL=deepseek-v4-pro[[:space:]]*$/DEEPSEEK_MODEL=deepseek-flash/' "${APP_DIR}/.env"
  fi
  grep -qE '^DEEPSEEK_FLASH_THINKING=' "${APP_DIR}/.env" || echo 'DEEPSEEK_FLASH_THINKING=disabled' >> "${APP_DIR}/.env"
  grep -qE '^DEEPSEEK_PRO_MODEL=' "${APP_DIR}/.env" || echo 'DEEPSEEK_PRO_MODEL=deepseek-v4-pro' >> "${APP_DIR}/.env"
  grep -qE '^DEEPSEEK_USE_PRO_FOR_REBALANCE=' "${APP_DIR}/.env" || echo 'DEEPSEEK_USE_PRO_FOR_REBALANCE=0' >> "${APP_DIR}/.env"
  sed -i 's/^DESK_STRONG_MODEL_ON_SHARP_SHIFT=1[[:space:]]*$/DESK_STRONG_MODEL_ON_SHARP_SHIFT=0/' "${APP_DIR}/.env"
  grep -qE '^DESK_STRONG_MODEL_ON_SHARP_SHIFT=' "${APP_DIR}/.env" || echo 'DESK_STRONG_MODEL_ON_SHARP_SHIFT=0' >> "${APP_DIR}/.env"
  sed -i -E 's/^DESK_RESEARCH_ACTIVE_MIN=(60|45)[[:space:]]*$/DESK_RESEARCH_ACTIVE_MIN=15/' "${APP_DIR}/.env"
  grep -qE '^DESK_RESEARCH_ACTIVE_MIN=' "${APP_DIR}/.env" || echo 'DESK_RESEARCH_ACTIVE_MIN=15' >> "${APP_DIR}/.env"
  sed -i -E 's/^DESK_RESEARCH_AFTER_HOURS_MIN=(90|30)[[:space:]]*$/DESK_RESEARCH_AFTER_HOURS_MIN=60/' "${APP_DIR}/.env"
  grep -qE '^DESK_RESEARCH_AFTER_HOURS_MIN=' "${APP_DIR}/.env" || echo 'DESK_RESEARCH_AFTER_HOURS_MIN=60' >> "${APP_DIR}/.env"
  sed -i -E 's/^DESK_RESEARCH_NIGHT_MIN=(90|30)[[:space:]]*$/DESK_RESEARCH_NIGHT_MIN=60/' "${APP_DIR}/.env"
  grep -qE '^DESK_RESEARCH_NIGHT_MIN=' "${APP_DIR}/.env" || echo 'DESK_RESEARCH_NIGHT_MIN=60' >> "${APP_DIR}/.env"
  sed -i -E 's/^DESK_RESEARCH_COOLDOWN_MIN=15[[:space:]]*$/DESK_RESEARCH_COOLDOWN_MIN=8/' "${APP_DIR}/.env"
  grep -qE '^DESK_RESEARCH_COOLDOWN_MIN=' "${APP_DIR}/.env" || echo 'DESK_RESEARCH_COOLDOWN_MIN=8' >> "${APP_DIR}/.env"
  sed -i -E 's/^DESK_LIVE_ACTIVE_SEC=(20|10)[[:space:]]*$/DESK_LIVE_ACTIVE_SEC=6/' "${APP_DIR}/.env"
  grep -qE '^DESK_LIVE_ACTIVE_SEC=' "${APP_DIR}/.env" || echo 'DESK_LIVE_ACTIVE_SEC=6' >> "${APP_DIR}/.env"
  sed -i -E 's/^DESK_LIVE_NIGHT_SEC=20[[:space:]]*$/DESK_LIVE_NIGHT_SEC=12/' "${APP_DIR}/.env"
  grep -qE '^DESK_LIVE_NIGHT_SEC=' "${APP_DIR}/.env" || echo 'DESK_LIVE_NIGHT_SEC=12' >> "${APP_DIR}/.env"
  sed -i -E 's/^DESK_LIVE_PERSIST_SEC=60[[:space:]]*$/DESK_LIVE_PERSIST_SEC=30/' "${APP_DIR}/.env"
  grep -qE '^DESK_LIVE_PERSIST_SEC=' "${APP_DIR}/.env" || echo 'DESK_LIVE_PERSIST_SEC=30' >> "${APP_DIR}/.env"
  sed -i -E 's/^DESK_NEWS_ACTIVE_SEC=60[[:space:]]*$/DESK_NEWS_ACTIVE_SEC=30/' "${APP_DIR}/.env"
  grep -qE '^DESK_NEWS_ACTIVE_SEC=' "${APP_DIR}/.env" || echo 'DESK_NEWS_ACTIVE_SEC=30' >> "${APP_DIR}/.env"
  sed -i -E 's/^DESK_NEWS_NIGHT_SEC=60[[:space:]]*$/DESK_NEWS_NIGHT_SEC=45/' "${APP_DIR}/.env"
  grep -qE '^DESK_NEWS_NIGHT_SEC=' "${APP_DIR}/.env" || echo 'DESK_NEWS_NIGHT_SEC=45' >> "${APP_DIR}/.env"
  sed -i -E 's/^DESK_RESEARCH_EVENT_COOLDOWN_MIN=(6|4)[[:space:]]*$/DESK_RESEARCH_EVENT_COOLDOWN_MIN=3/' "${APP_DIR}/.env"
  grep -qE '^DESK_RESEARCH_EVENT_COOLDOWN_MIN=' "${APP_DIR}/.env" || echo 'DESK_RESEARCH_EVENT_COOLDOWN_MIN=3' >> "${APP_DIR}/.env"
  sed -i -E 's/^DESK_RESEARCH_BREAKING_COOLDOWN_MIN=(10|8)[[:space:]]*$/DESK_RESEARCH_BREAKING_COOLDOWN_MIN=5/' "${APP_DIR}/.env"
  grep -qE '^DESK_RESEARCH_BREAKING_COOLDOWN_MIN=' "${APP_DIR}/.env" || echo 'DESK_RESEARCH_BREAKING_COOLDOWN_MIN=5' >> "${APP_DIR}/.env"
  sed -i -E 's/^DESK_RESEARCH_SHOCK_DELTA_MIN=(8|6)[[:space:]]*$/DESK_RESEARCH_SHOCK_DELTA_MIN=4/' "${APP_DIR}/.env"
  grep -qE '^DESK_RESEARCH_SHOCK_DELTA_MIN=' "${APP_DIR}/.env" || echo 'DESK_RESEARCH_SHOCK_DELTA_MIN=4' >> "${APP_DIR}/.env"
  grep -qE '^DEEPSEEK_REASONING_EFFORT=' "${APP_DIR}/.env" || echo 'DEEPSEEK_REASONING_EFFORT=low' >> "${APP_DIR}/.env"
  grep -qE '^DEEPSEEK_EVENT_THINKING=' "${APP_DIR}/.env" || echo 'DEEPSEEK_EVENT_THINKING=disabled' >> "${APP_DIR}/.env"
  grep -qE '^DESK_GEMINI_MODEL=' "${APP_DIR}/.env" || echo 'DESK_GEMINI_MODEL=gemini-3.5-flash-lite' >> "${APP_DIR}/.env"
  grep -qE '^DESK_GEMINI_REBALANCE_MODEL=' "${APP_DIR}/.env" || echo 'DESK_GEMINI_REBALANCE_MODEL=gemini-3.8-flash' >> "${APP_DIR}/.env"
  grep -qE '^DESK_ENABLE_RED_TEAM_VERIFIER=' "${APP_DIR}/.env" || echo 'DESK_ENABLE_RED_TEAM_VERIFIER=0' >> "${APP_DIR}/.env"
  grep -qE '^DESK_NEWS_EVENT_SEC=' "${APP_DIR}/.env" || echo 'DESK_NEWS_EVENT_SEC=12' >> "${APP_DIR}/.env"
  grep -qE '^DESK_LIVE_EVENT_SEC=' "${APP_DIR}/.env" || echo 'DESK_LIVE_EVENT_SEC=6' >> "${APP_DIR}/.env"
  sed -i -E 's/^DESK_RESEARCH_CHECK_SEC=15[[:space:]]*$/DESK_RESEARCH_CHECK_SEC=10/' "${APP_DIR}/.env"
  grep -qE '^DESK_RESEARCH_CHECK_SEC=' "${APP_DIR}/.env" || echo 'DESK_RESEARCH_CHECK_SEC=10' >> "${APP_DIR}/.env"
  grep -qE '^DESK_RESEARCH_QUIET_MAX_AGE_MIN=' "${APP_DIR}/.env" || echo 'DESK_RESEARCH_QUIET_MAX_AGE_MIN=720' >> "${APP_DIR}/.env"
  sed -i -E 's/^DESK_LLM_HEARTBEAT_ACTIVE_MIN=(25|45)[[:space:]]*$/DESK_LLM_HEARTBEAT_ACTIVE_MIN=75/' "${APP_DIR}/.env"
  grep -qE '^DESK_LLM_HEARTBEAT_ACTIVE_MIN=' "${APP_DIR}/.env" || echo 'DESK_LLM_HEARTBEAT_ACTIVE_MIN=75' >> "${APP_DIR}/.env"
  sed -i -E 's/^DESK_LLM_HEARTBEAT_NIGHT_MIN=(45|90)[[:space:]]*$/DESK_LLM_HEARTBEAT_NIGHT_MIN=180/' "${APP_DIR}/.env"
  grep -qE '^DESK_LLM_HEARTBEAT_NIGHT_MIN=' "${APP_DIR}/.env" || echo 'DESK_LLM_HEARTBEAT_NIGHT_MIN=180' >> "${APP_DIR}/.env"
  chown "root:${SERVICE_USER}" "${APP_DIR}/.env"
  chmod 640 "${APP_DIR}/.env"
  ORIGIN_SEC_VAL="$(grep -E '^DESK_ORIGIN_SECRET=' "${APP_DIR}/.env" 2>/dev/null | tail -n 1 | cut -d= -f2- | tr -d '\r\"'\'' ' || true)"
  if [[ -z "${ORIGIN_SEC_VAL}" ]]; then
    echo "[WARN] ${APP_DIR}/.env 中 DESK_ORIGIN_SECRET 为空！Caddy 公网源站可被直连绕过 Cloudflare Worker。" >&2
    echo "       请参考 vps-ops-runbook.md 同步配置 DESK_ORIGIN_SECRET 与 DESK_REQUIRE_ORIGIN_SECRET=1。" >&2
  fi
fi

# 保持 state.json 对同组（stockdesk，含 stockscout）只读可读，避免跨台桥接权限中断
if [[ -f "${DATA_DIR}/state.json" ]]; then
  chown "${SERVICE_USER}:${SERVICE_USER}" "${DATA_DIR}/state.json"
  chmod 644 "${DATA_DIR}/state.json"
fi

PORT="$(grep -E '^DESK_PORT=' "${APP_DIR}/.env" 2>/dev/null | tail -n 1 | cut -d= -f2- | tr -d '\r\"'\'' ' || true)"
PORT="${PORT:-8787}"

echo "==> 原子切换 current -> ${RELEASE_DIR} 并重启 systemd 服务..."
ln -sfn "${RELEASE_DIR}" "${CURRENT_LINK}.next"
mv -Tf "${CURRENT_LINK}.next" "${CURRENT_LINK}"
cp "${CURRENT_LINK}/deploy/stock-trading-desk.service" /etc/systemd/system/stock-trading-desk.service
systemctl daemon-reload
systemctl restart stock-trading-desk.service

echo "==> 执行健康与状态可读性检查..."
EXPECTED_SHA="${SHORT_SHA}"
if ! verify_service_health "${PORT}" "${CURRENT_LINK}/.venv/bin/python"; then
  echo "[ERROR] 新版本 ${RELEASE_NAME} 健康检查失败！" >&2
  if [[ -n "${PREV_RELEASE}" && -d "${PREV_RELEASE}" ]]; then
    echo "==> 自动回滚至上一版本 ${PREV_RELEASE}..." >&2
    ln -sfn "${PREV_RELEASE}" "${CURRENT_LINK}.rollback"
    mv -Tf "${CURRENT_LINK}.rollback" "${CURRENT_LINK}"
    if [[ -f "${CURRENT_LINK}/deploy/stock-trading-desk.service" ]]; then
      cp "${CURRENT_LINK}/deploy/stock-trading-desk.service" /etc/systemd/system/stock-trading-desk.service
      systemctl daemon-reload
    fi
    systemctl restart stock-trading-desk.service
    verify_service_health "${PORT}" "${CURRENT_LINK}/.venv/bin/python" || true
  fi
  exit 1
fi

# 清理超出保留数量的旧 release（永不删除当前版本）
if [[ "${KEEP_RELEASES}" -gt 0 ]]; then
  mapfile -t ALL_RELEASES < <(ls -1dt "${RELEASES_DIR}"/* 2>/dev/null || true)
  kept=0
  for r in "${ALL_RELEASES[@]}"; do
    if [[ "${r}" == "${RELEASE_DIR}" ]]; then
      kept=$((kept + 1))
      continue
    fi
    if [[ "${kept}" -lt "${KEEP_RELEASES}" ]]; then
      kept=$((kept + 1))
      continue
    fi
    rm -rf "${r}"
  done
fi

if [[ "${SKIP_REFRESH:-0}" != "1" ]]; then
  ADMIN_TOKEN="$(grep -E '^DESK_ADMIN_TOKEN=' "${APP_DIR}/.env" 2>/dev/null | tail -n 1 | cut -d= -f2- | tr -d '\r\"'\'' ' || true)"
  if [[ -n "${ADMIN_TOKEN}" ]]; then
    echo "==> 触发守护进程后台立即刷新一轮研判 (state/live/news)..."
    if curl -fsS -X POST "http://127.0.0.1:${PORT}/api/admin/run-pipeline" \
      -H "X-Admin-Token: ${ADMIN_TOKEN}" | "${CURRENT_LINK}/.venv/bin/python" -m json.tool; then
      echo "==> 后台研判已启动（由常驻守护进程统一持有写入锁）。"
    else
      echo "[WARN] /api/admin/run-pipeline 触发失败，以最小权限用户 ${SERVICE_USER} 启动后台 pipeline..."
      systemd-run --no-block --collect --unit="stock-desk-refresh-$(date +%s)" \
        --property="User=${SERVICE_USER}" \
        --property="Group=${SERVICE_USER}" \
        --property="WorkingDirectory=${CURRENT_LINK}" \
        --property="EnvironmentFile=${APP_DIR}/.env" \
        "${CURRENT_LINK}/.venv/bin/python" -m src.pipeline
    fi
  else
    echo "==> 未配置 DESK_ADMIN_TOKEN，以最小权限用户 ${SERVICE_USER} 后台刷新一轮研判..."
    systemd-run --no-block --collect --unit="stock-desk-refresh-$(date +%s)" \
      --property="User=${SERVICE_USER}" \
      --property="Group=${SERVICE_USER}" \
      --property="WorkingDirectory=${CURRENT_LINK}" \
      --property="EnvironmentFile=${APP_DIR}/.env" \
      "${CURRENT_LINK}/.venv/bin/python" -m src.pipeline
  fi
fi

echo "==> 发布成功: ${RELEASE_NAME} (commit ${TARGET_SHA})"
