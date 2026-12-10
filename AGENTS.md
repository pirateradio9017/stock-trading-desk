# AGENTS.md

- 1.6 GiB VPS coexists with `stock-scout-desk`: deploy serially via `flock` lock and restricted-command SSH key.
- Never commit `.env`, private keys, or `.agents/` runtime files; never fabricate missing market data.
- Ask human confirmation before editing `deploy/update_vps.sh` or `deploy/stock-trading-desk.service`.
