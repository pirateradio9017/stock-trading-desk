# 美股交易链条观察 · Stock Trading Desk (v2.0)

个人实盘投研观察台（只研不交易）。规则与契约由 `tests/`、`src/models/schemas.py` 与 `.github/workflows/ci.yml` 强制校验。

## 常用命令
```powershell
.\.venv\Scripts\python.exe -m pytest tests -q
node tests/worker_regressions.cjs
.\.venv\Scripts\python.exe scripts/deploy_worker.py --sync-only
```
