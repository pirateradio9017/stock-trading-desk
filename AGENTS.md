# AGENTS.md

- VPS RAM is ~1.6 GiB: deploy/refresh serially with stock-scout-desk; atomic release: `ssh -n vps-desk "DESK_COMMIT=<sha> SKIP_REFRESH=0 bash /opt/stock-trading-desk/current/deploy/update_vps.sh"`.
- URL syntax validation is not body fact verification; research TODOs are not official macro economic events; never fabricate missing market data.
