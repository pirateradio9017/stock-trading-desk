"""Executable contract tests enforcing frontend <-> Cloudflare Worker asset parity.

Replaces prose reminder: '前端修改后执行 python scripts/deploy_worker.py --sync-only 同步 Worker 的 HTML 包装'.
"""

from __future__ import annotations

import json
from pathlib import Path

from scripts.deploy_worker import CALENDAR_JSON, FRONTEND_HTML, WORKER_CALENDAR_JS, WORKER_SPA_JS

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_worker_spa_html_in_sync_with_frontend() -> None:
    assert FRONTEND_HTML.is_file(), f"Missing {FRONTEND_HTML}"
    assert WORKER_SPA_JS.is_file(), f"Missing {WORKER_SPA_JS}; run: python scripts/deploy_worker.py --sync-only"
    html = FRONTEND_HTML.read_text(encoding="utf-8")
    expected = f"const INDEX_HTML = {json.dumps(html, ensure_ascii=False)};\nexport default INDEX_HTML;\n"
    actual = WORKER_SPA_JS.read_text(encoding="utf-8")
    assert actual == expected, (
        "worker/src/spa_html.js is out of sync with frontend/index.html. "
        "Run: python scripts/deploy_worker.py --sync-only"
    )


def test_worker_calendar_data_in_sync_with_canonical_json() -> None:
    assert CALENDAR_JSON.is_file(), f"Missing {CALENDAR_JSON}"
    assert WORKER_CALENDAR_JS.is_file(), f"Missing {WORKER_CALENDAR_JS}"
    cal = json.loads(CALENDAR_JSON.read_text(encoding="utf-8"))
    expected = (
        "// Auto-generated from src/us_market_calendar.json by scripts/deploy_worker.py\n"
        f"const US_MARKET_CALENDAR = {json.dumps(cal, ensure_ascii=False, indent=2)};\n"
        "export default US_MARKET_CALENDAR;\n"
    )
    actual = WORKER_CALENDAR_JS.read_text(encoding="utf-8")
    assert actual == expected, (
        "worker/src/calendar_data.js is out of sync with src/us_market_calendar.json. "
        "Run: python scripts/deploy_worker.py --sync-only"
    )
