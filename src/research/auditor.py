"""Six-dimension self-audit and anti-hallucination guardrail for StateResponse."""

from __future__ import annotations

from datetime import date, datetime, timedelta, timezone
import math
import re
from dataclasses import dataclass, field
from typing import Any
from urllib.parse import urlparse

from src.config import (
    CORR_LABELS,
    ROTATION_THEMES,
    SYMBOL_NAME_MAP,
    SYMBOL_SPEC_MAP,
    TZ_ET,
    get_next_us_market_milestone,
    get_us_trade_date,
    is_us_trading_day,
    is_us_weekend_closed,
)
from src.ingestion import IngestionBundle, classify_quote_freshness
from src.models.schemas import (
    AnalyticsData,
    CalendarEvent,
    CandidateItem,
    CitationAudit,
    HistoryEntry,
    MacroDimItem,
    MainlineItem,
    ResearchEvidence,
    StateResponse,
    WatchGate,
)
from src.research.analyst import (
    find_primary_matched_company,
    is_macro_relevant_to_mainline,
    is_negative_evidence_headline,
    sanitize_assumed_holding_phrasing as _sanitize_assumed_holding_phrasing,
)
from src.research.setups import (
    DEMOTE_SECTOR_CAP_REASON,
    EARNINGS_BLINDBOX_CAP_REASON,
    build_demoted_sector_symbol_map,
    collect_pe_jump_anomalies,
    extract_earnings_blindbox_map,
    has_independent_catalyst_exemption,
    is_bound_mainline_setup,
    sanitize_earnings_blindbox_copy,
    sanitize_pe_jump_anomaly_text,
    sanitize_peer_median_misattribution,
)
from src.research.state_machine import sanitize_candidate_tier_label
from src.research.quant_signals import (
    compute_atr_ruler,
    compute_symbol_quant_profile,
    evaluate_quant_guard,
    resolve_tactical_ruler,
    sync_directional_ruler_text,
)

_GOOGLE_DATE_RE = re.compile(r"Date\s*\(", re.IGNORECASE)
_PLACEHOLDER_RE = re.compile(r"\b(TODO|TBD|FIXME|LOREM\s+IPSUM)\b", re.IGNORECASE)
_CHAIN_SPLIT_RE = re.compile(r"\s*(?:\||->|→)\s*")
_COUNTER_TREND_STRONG_RE = r"(?:逆市扛|逆势扛|逆市领跑|逆势领跑|逆市走强|逆势走强|逆市抗跌|逆势抗跌|逆市|逆势|抗跌|领涨|强承接)"
_MA_BUYOUT_CAND_RE = re.compile(
    r"并购标的|被收购方|换股并购|并购套利|收购套利|并购折价|洽购|收购.{0,18}(?:引爆|暴涨|溢价)",
    re.IGNORECASE,
)


def _split_chain_steps(chain: str) -> list[str]:
    """Split mainline causal chain into steps without tearing inline 'A → B' phrases when '|' is used."""
    raw = (chain or "").strip()
    if not raw:
        return []
    if "|" in raw:
        return [p.strip() for p in raw.split("|") if p.strip()]
    return [p.strip() for p in _CHAIN_SPLIT_RE.split(raw) if p.strip()]


def _normalize_stocks_separators(stocks: str) -> str:
    """Normalize top-level stock separators (' · ', '、', ';') outside parentheses into canonical ', '."""
    raw = (stocks or "").strip()
    if not raw:
        return ""
    depth = 0
    buf: list[str] = []
    parts: list[str] = []
    for ch in raw:
        if ch in ("(", "（"):
            depth += 1
        elif ch in (")", "）") and depth > 0:
            depth -= 1
        if ch in (",", "，", "、", "·", ";", "；", "|") and depth == 0:
            part = "".join(buf).strip()
            if part:
                parts.append(part)
            buf = []
        else:
            buf.append(ch)
    tail = "".join(buf).strip()
    if tail:
        parts.append(tail)
    if len(parts) >= 2 and all(":" in p for p in parts):
        return ", ".join(parts)
    return raw


def _extract_syms_any_sep(stocks: str) -> list[str]:
    """Extract ticker symbols from stocks string across all outer separators."""
    norm = _normalize_stocks_separators(stocks)
    out: list[str] = []
    depth = 0
    buf: list[str] = []
    parts: list[str] = []
    for ch in norm:
        if ch in ("(", "（"):
            depth += 1
        elif ch in (")", "）") and depth > 0:
            depth -= 1
        if ch == "," and depth == 0:
            parts.append("".join(buf).strip())
            buf = []
        else:
            buf.append(ch)
    if buf:
        parts.append("".join(buf).strip())
    for p in parts:
        if ":" in p:
            sym = p.split(":", 1)[0].strip().upper()
            if sym and re.fullmatch(r"[A-Z0-9^.=_-]{1,12}", sym):
                out.append(sym)
    return out


def _build_allowed_story_symbols(bundle: IngestionBundle) -> set[str]:
    """Build deterministic allowlist for mainline/candidate stock pairs to block hallucinated or random mover tickers."""
    allowed: set[str] = set(SYMBOL_SPEC_MAP.keys())
    for members in ROTATION_THEMES.values():
        for sym in members:
            allowed.add(sym.upper())

    sec_syms = {
        str(getattr(f, "sym", None) or getattr(f, "symbol", None) or "").strip().upper()
        for f in (getattr(bundle.primary, "sec_filings", None) or ())
        if (getattr(f, "sym", None) or getattr(f, "symbol", None))
    }
    news_blob = "\n".join(
        f"{item.title or ''} {item.summary or ''}" for item in (bundle.news.response.items or [])
    )
    for sym, series in bundle.market.series_map.items():
        sym_u = sym.strip().upper()
        if not sym_u or sym_u in allowed:
            continue
        q = bundle.market.get_quote(sym_u)
        if q is None or q.price is None or not math.isfinite(q.price) or q.price <= 0:
            continue
        if series.spec.category != "equity_catalyst":
            allowed.add(sym_u)
            continue
        if sym_u in sec_syms or re.search(rf"(?<![A-Za-z0-9]){re.escape(sym_u)}(?![A-Za-z0-9])", news_blob):
            allowed.add(sym_u)
    return allowed


def _split_top_level_stock_pairs(norm_stocks: str) -> list[str]:
    depth = 0
    buf: list[str] = []
    parts: list[str] = []
    for ch in norm_stocks:
        if ch in ("(", "（"):
            depth += 1
        elif ch in (")", "）") and depth > 0:
            depth -= 1
        if ch == "," and depth == 0:
            part = "".join(buf).strip()
            if part:
                parts.append(part)
            buf = []
        else:
            buf.append(ch)
    tail = "".join(buf).strip()
    if tail:
        parts.append(tail)
    return parts


_SYM_TO_ROTATION_THEME: dict[str, str] = {
    sym.upper(): theme_name
    for theme_name, members in ROTATION_THEMES.items()
    for sym in members
}
_ISOLATED_THEME_KEYWORDS: dict[str, tuple[str, ...]] = {
    "光模块与高速互联": ("光模块", "光通信", "高速互联", "光互联", "CPO"),
}
_BROAD_OR_CROSS_MARKET_REF_SYMS: frozenset[str] = frozenset(
    {
        "SPY", "QQQ", "SOXX", "SMH", "GLD", "TLT", "XLE", "XLU", "XLF", "XLP",
        "ITB", "XHB", "XBI", "IBB", "GDX", "KBE", "XOP", "BTC-USD",
    }
)
_FOREIGN_TEXT_CONTRAST_RE = re.compile(r"相较|相比|对比|而非|拖累|跑赢|强于|弱于|落后于|反观")
_CROSS_MARKET_UPSTREAM_REF_SYMS: frozenset[str] = frozenset({"TSM", "ASML"})


def _mainline_domain_excluded_syms(anchor_sym: str, title: str) -> set[str]:
    """Return tickers from isolated rotation themes that must not bleed into an unrelated mainline's stocks."""
    anc_u = (anchor_sym or "").strip().upper()
    title_s = (title or "").strip()
    anc_theme = _SYM_TO_ROTATION_THEME.get(anc_u)
    excluded: set[str] = set()
    for iso_theme, kws in _ISOLATED_THEME_KEYWORDS.items():
        if anc_theme == iso_theme or any(k in title_s for k in kws):
            continue
        for sym in ROTATION_THEMES.get(iso_theme, ()):
            s_u = sym.upper()
            if s_u != anc_u:
                excluded.add(s_u)
    return excluded


def _sanitize_stocks_pairs(
    raw_stocks: str,
    *,
    anchor_sym: str | None,
    allowed_syms: set[str],
    bundle: IngestionBundle,
    fallback_pair: str = "QQQ:纳指100 ETF, SPY:标普500 ETF",
    domain_exclude_syms: set[str] | None = None,
) -> tuple[str, list[str], bool]:
    """Filter unauthorized/hallucinated/cross-domain tickers out of `SYM:Role` strings and backfill peers if <2 pairs remain."""
    norm = _normalize_stocks_separators(raw_stocks)
    excluded = {s.upper() for s in (domain_exclude_syms or ())}
    kept: list[str] = []
    kept_syms: set[str] = set()
    dropped: list[str] = []
    for part in _split_top_level_stock_pairs(norm):
        if ":" not in part:
            continue
        sym_u = part.split(":", 1)[0].strip().upper()
        if not sym_u or sym_u in kept_syms:
            continue
        if sym_u not in allowed_syms or sym_u in excluded:
            dropped.append(sym_u)
            continue
        kept_syms.add(sym_u)
        kept.append(part)

    changed = bool(dropped) or (norm != (raw_stocks or "").strip())
    if len(kept) < 2:
        anc_u = (anchor_sym or "").strip().upper()
        if anc_u and anc_u in allowed_syms and anc_u not in excluded and anc_u not in kept_syms:
            q_anc = bundle.market.get_quote(anc_u)
            anc_name = (q_anc.name if q_anc and q_anc.name else SYMBOL_NAME_MAP.get(anc_u, anc_u))
            kept.insert(0, f"{anc_u}:{anc_name}")
            kept_syms.add(anc_u)
            changed = True
        if len(kept) < 2 and anc_u:
            for members in ROTATION_THEMES.values():
                if anc_u in members:
                    for peer in members:
                        p_u = peer.upper()
                        if p_u not in kept_syms and p_u in allowed_syms and p_u not in excluded:
                            q_p = bundle.market.get_quote(p_u)
                            p_name = (q_p.name if q_p and q_p.name else SYMBOL_NAME_MAP.get(p_u, p_u))
                            kept.append(f"{p_u}:{p_name}")
                            kept_syms.add(p_u)
                            changed = True
                            if len(kept) >= 2:
                                break
                    if len(kept) >= 2:
                        break
        if len(kept) < 2:
            for fb_chunk in fallback_pair.split(","):
                fb_clean = fb_chunk.strip()
                fb_sym = fb_clean.split(":", 1)[0].strip().upper()
                if fb_sym and fb_sym not in kept_syms and fb_sym not in excluded:
                    kept.append(fb_clean)
                    kept_syms.add(fb_sym)
                    changed = True
                    if len(kept) >= 2:
                        break
    return ", ".join(kept), dropped, changed


def _sym_text_aliases(sym: str) -> tuple[str, ...]:
    s_u = sym.upper()
    aliases: list[str] = [s_u]
    cn = SYMBOL_NAME_MAP.get(s_u, "")
    if cn:
        aliases.append(cn)
        for suffix in ("科技", "集团", "控股", "半导体", "网络", "公司"):
            if cn.endswith(suffix) and len(cn) - len(suffix) >= 2:
                aliases.append(cn[: -len(suffix)])
    return tuple(dict.fromkeys(a for a in aliases if a))


def _text_mentions_any_sym(text: str, syms: set[str]) -> bool:
    for sym in syms:
        for tok in _sym_text_aliases(sym):
            if tok.isascii():
                if re.search(rf"(?<![A-Za-z0-9]){re.escape(tok)}(?![A-Za-z0-9])", text, re.IGNORECASE):
                    return True
            elif tok in text:
                return True
    return False


def _scrub_foreign_tickers_in_segment(
    text: str,
    foreign_syms: set[str],
    own_syms: set[str],
    *,
    allow_contrast_clause: bool = False,
) -> str:
    if not text or not foreign_syms or not _text_mentions_any_sym(text, foreign_syms):
        return text

    out = text
    # Pass 1: strip slash/enumeration attachments (e.g. 'AMD/MRVL' -> 'AMD', 'MRVL/AMD' -> 'AMD')
    for sym in sorted(foreign_syms):
        for tok in _sym_text_aliases(sym):
            esc = re.escape(tok)
            if tok.isascii():
                tok_pat = rf"(?<![A-Za-z0-9]){esc}(?![A-Za-z0-9])"
            else:
                tok_pat = esc
            paren_opt = r"(?:\([^)]{0,24}\)|（[^）]{0,24}）)?"
            out = re.sub(rf"(?:[/、]|与|和|及)\s*{tok_pat}{paren_opt}", "", out, flags=re.IGNORECASE)
            out = re.sub(rf"{tok_pat}{paren_opt}\s*(?:[/、]|与|和|及)", "", out, flags=re.IGNORECASE)
            # Pass 2: strip leading foreign catalyst clause joined by '叠加' (e.g. 'MRVL派息稳治理叠加AMD...')
            out = re.sub(
                rf"(?:^|(?<=[，；。]))[^，；。|]*?{tok_pat}[^，；。|]*?叠加\s*",
                "",
                out,
                flags=re.IGNORECASE,
            )

    # Pass 3: drop standalone clauses that mention foreign_syms without mentioning any own_sym
    if _text_mentions_any_sym(out, foreign_syms):
        parts = re.split(r"([，；。])", out)
        rebuilt: list[str] = []
        i = 0
        while i < len(parts):
            seg = parts[i]
            delim = parts[i + 1] if i + 1 < len(parts) else ""
            i += 2
            s_strip = seg.strip()
            if not s_strip:
                continue
            has_foreign = _text_mentions_any_sym(s_strip, foreign_syms)
            has_own = _text_mentions_any_sym(s_strip, own_syms)
            if has_foreign and not has_own:
                if allow_contrast_clause and _FOREIGN_TEXT_CONTRAST_RE.search(s_strip):
                    rebuilt.append(s_strip + delim)
                continue
            rebuilt.append(s_strip + delim)
        out = "".join(rebuilt)

    out = re.sub(r"[，；、]{2,}", "，", out)
    out = re.sub(r"^[，；、/\s]+", "", out)
    out = re.sub(r"[，；、/\s]+$", "", out)
    return out.strip()


def _scrub_cross_mainline_leaked_tickers(
    mainlines: list[MainlineItem],
) -> tuple[list[MainlineItem], list[str]]:
    """Remove foreign tickers owned by other domain mainlines from action/chain/watch/reasoning text."""
    repairs: list[str] = []
    if not mainlines:
        return mainlines, repairs

    own_sets: list[set[str]] = []
    for m in mainlines:
        syms = {s.upper() for s in _extract_syms_any_sep(m.stocks)}
        if m.anchor_sym:
            syms.add(m.anchor_sym.strip().upper())
        own_sets.append(syms)

    cleaned_list: list[MainlineItem] = []
    for idx, m in enumerate(mainlines):
        own = own_sets[idx]
        anc_u = (m.anchor_sym or "").strip().upper()
        anc_theme = _SYM_TO_ROTATION_THEME.get(anc_u)
        foreign: set[str] = set()
        # Any ticker actively owned by ANOTHER mainline AND belonging to a different rotation theme
        for j, other_syms in enumerate(own_sets):
            if j == idx:
                continue
            for sym in other_syms:
                if sym in own or sym in _BROAD_OR_CROSS_MARKET_REF_SYMS:
                    continue
                spec = SYMBOL_SPEC_MAP.get(sym)
                if spec is not None and not spec.category.startswith("equity_"):
                    continue
                sym_theme = _SYM_TO_ROTATION_THEME.get(sym)
                if sym_theme and sym_theme != anc_theme:
                    foreign.add(sym)
        # Also block isolated-theme tickers (e.g., MRVL/COHR/LITE) from leaking into unrelated mainlines
        foreign.update(_mainline_domain_excluded_syms(anc_u, m.title) - own)

        if not foreign:
            cleaned_list.append(m)
            continue

        upd: dict[str, Any] = {}
        for f_name, allow_contrast, fallback_txt in (
            ("action", False, f"紧盯 {anc_u} 关键位，按信号纪律执行"),
            ("watch_points", False, f"重点观察 {anc_u} 加速位与证伪位得失及成交配合。"),
            ("plain", True, m.plain),
            ("summary", True, m.summary),
        ):
            orig = str(getattr(m, f_name, "") or "")
            scrubbed = _scrub_foreign_tickers_in_segment(
                orig, foreign, own, allow_contrast_clause=allow_contrast
            )
            if scrubbed != orig:
                upd[f_name] = scrubbed or fallback_txt
                repairs.append(f"{m.id}.{f_name}: 清除跨主线串台标的({','.join(sorted(foreign))})")

        # Chain: scrub step 0/2/3 with full foreign set; keep upstream TSM/ASML cross-market proof in step 1
        orig_chain = str(m.chain or "")
        steps = _split_chain_steps(orig_chain)
        if steps:
            new_steps: list[str] = []
            chain_changed = False
            for s_idx, step in enumerate(steps):
                step_foreign = (
                    foreign - _CROSS_MARKET_UPSTREAM_REF_SYMS
                    if s_idx == 1
                    else foreign
                )
                s_clean = _scrub_foreign_tickers_in_segment(
                    step, step_foreign, own, allow_contrast_clause=(s_idx == 1)
                )
                if s_clean != step:
                    chain_changed = True
                new_steps.append(s_clean or step)
            if chain_changed:
                upd["chain"] = " | ".join(new_steps)
                repairs.append(f"{m.id}.chain: 清除跨主线串台标的({','.join(sorted(foreign))})")

        if m.reasoning is not None:
            r_upd: dict[str, Any] = {}
            for rf in ("hypothesis", "confirmation", "invalidation", "uncertainty"):
                rv = str(getattr(m.reasoning, rf, "") or "")
                if not rv:
                    continue
                rc = _scrub_foreign_tickers_in_segment(
                    rv, foreign, own, allow_contrast_clause=(rf in ("hypothesis", "uncertainty"))
                )
                if rc != rv and rc:
                    r_upd[rf] = rc
            if r_upd:
                upd["reasoning"] = m.reasoning.model_copy(update=r_upd)
                repairs.append(f"{m.id}.reasoning: 清除跨主线串台标的({','.join(sorted(foreign))})")

        cleaned_list.append(m.model_copy(update=upd) if upd else m)

    return cleaned_list, repairs


def _audit_mainline_price_and_bbi_facts(
    m: MainlineItem,
    bundle: IngestionBundle,
    updates: dict[str, Any],
    idx: int,
) -> list[str]:
    """Verify & auto-repair 1D direction, BBI position, and aggressive tone contradictions on a mainline."""
    local_repairs: list[str] = []
    market = bundle.market
    members = list(dict.fromkeys([m.anchor_sym.upper(), *_extract_syms_any_sep(updates.get("stocks", m.stocks))]))

    # 1) Measure BBI truth & session-aware returns (regular chg + extended ahChg) for all mainline members
    bbi_truth: dict[str, tuple[bool, float | None]] = {}
    chg_truth: dict[str, float] = {}
    ext_chg_truth: dict[str, float] = {}
    live_sess = str(getattr(market.live, "marketSession", "") or "")
    is_ext_active = live_sess in {"NIGHT_SESSION", "PRE_MARKET", "AFTER_HOURS"}
    for sym in members:
        q = market.get_quote(sym)
        if q and q.chg is not None and math.isfinite(q.chg):
            chg_truth[sym] = float(q.chg)
        if is_ext_active and q and q.ahChg is not None and math.isfinite(q.ahChg):
            ext_chg_truth[sym] = float(q.ahChg)
        if sym == m.anchor_sym.upper() and m.technicals and m.technicals.above_bbi is not None:
            bbi_truth[sym] = (bool(m.technicals.above_bbi), m.technicals.bbi)
        else:
            ser = market.series_map.get(sym)
            if ser is not None and len(ser.closes) >= 24:
                prof = compute_symbol_quant_profile(ser, now_utc=market.fetched_at_utc)
                if prof.above_bbi is not None:
                    bbi_truth[sym] = (bool(prof.above_bbi), prof.bbi)

    # 2) Repair BBI上方/下方 inversions across narrative fields
    for field_name in ("plain", "chain", "summary", "watch_points"):
        txt = str(updates.get(field_name, getattr(m, field_name, "")) or "")
        if not txt or "BBI" not in txt.upper():
            continue
        new_txt = txt
        for sym, (is_above, bbi_val) in bbi_truth.items():
            wrong_dir = "下方" if is_above else "上方"
            right_dir = "上方" if is_above else "下方"
            bbi_hint = f"(实测BBI ${bbi_val:.2f}{right_dir})" if bbi_val is not None else f"(实测BBI{right_dir})"
            pat = re.compile(
                rf"((?<![A-Za-z0-9]){re.escape(sym)}(?![A-Za-z0-9])[^|。；;\n]{{0,36}}?BBI\s*){wrong_dir}",
                flags=re.IGNORECASE,
            )
            if pat.search(new_txt):
                new_txt = pat.sub(rf"\g<1>{right_dir}", new_txt)
                local_repairs.append(f"M{idx}.{field_name}: 修正 {sym} BBI 位置误判（{wrong_dir} -> {right_dir} {bbi_hint}）")
        if new_txt != txt:
            updates[field_name] = new_txt

    # 3) Repair false counter-trend strength claims ('逆市扛/抗跌/领涨') with full extended-session awareness
    # (NIGHT_SESSION, PRE_MARKET, and AFTER_HOURS), evaluated per match rather than first-match global sub.
    eff_chg_map: dict[str, float] = {
        sym: (ext_chg_truth[sym] if (is_ext_active and sym in ext_chg_truth) else chg_truth[sym])
        for sym in members
        if sym in chg_truth or sym in ext_chg_truth
    }
    ext_lbl = (
        "夜盘"
        if live_sess == "NIGHT_SESSION"
        else ("盘前" if live_sess == "PRE_MARKET" else ("盘后" if live_sess == "AFTER_HOURS" else "当日"))
    )
    candidate_weak_syms = {
        sym
        for sym in members
        if (chg_truth.get(sym, 0.0) <= -2.0) or (ext_chg_truth.get(sym, 0.0) <= -2.0)
    }
    if candidate_weak_syms:
        ext_kw_re = re.compile(r"夜盘|盘前|盘后|23H|扩展盘")
        for field_name in ("plain", "chain"):
            txt = str(updates.get(field_name, getattr(m, field_name, "")) or "")
            if not txt:
                continue
            new_txt = txt
            for sym in sorted(candidate_weak_syms):
                reg_c = chg_truth.get(sym)
                ext_c = ext_chg_truth.get(sym)
                pair_re = re.compile(
                    rf"((?<![A-Za-z0-9])[A-Z]{{1,5}}(?![A-Za-z0-9]))\s*(?:和|与|及|、)\s*{re.escape(sym)}(?![A-Za-z0-9])\s*({_COUNTER_TREND_STRONG_RE})"
                )

                def _pair_repl(match: re.Match[str], _sym: str = sym, _reg: float | None = reg_c, _ext: float | None = ext_c) -> str:
                    ctx_win = match.string[max(0, match.start() - 10) : min(len(match.string), match.end() + 10)]
                    mentions_ext = bool(ext_kw_re.search(ctx_win))
                    if mentions_ext and _ext is not None:
                        if _ext > -2.0:
                            return match.group(0)
                        ref_c, ref_tag = _ext, ext_lbl
                    else:
                        if _reg is None or _reg > -2.0:
                            return match.group(0)
                        ref_c, ref_tag = _reg, "当日"
                    local_repairs.append(
                        f"M{idx}.{field_name}: 拦截对{ref_tag}下跌股 {_sym}({ref_c:+.2f}%) 的「逆市/抗跌」误判"
                    )
                    return f"{match.group(1)}{match.group(2)}（{_sym}{ref_tag}{ref_c:+.2f}%未抗跌）"

                paired_txt = pair_re.sub(_pair_repl, new_txt)
                if paired_txt != new_txt:
                    new_txt = paired_txt
                    continue

                solo_re = re.compile(
                    rf"(?<![A-Za-z0-9]){re.escape(sym)}(?![A-Za-z0-9])(?![^，,。；;|]{{0,12}}(?:5日|5D|20日|20D|盘初))([^，,。；;|]{{0,14}}?)({_COUNTER_TREND_STRONG_RE})"
                )

                def _solo_repl(match: re.Match[str], _sym: str = sym, _reg: float | None = reg_c, _ext: float | None = ext_c) -> str:
                    mid_clause = match.group(1) or ""
                    ctx_win = match.string[max(0, match.start() - 8) : min(len(match.string), match.end() + 8)]
                    mentions_ext = bool(ext_kw_re.search(mid_clause) or ext_kw_re.search(ctx_win))
                    # Never corrupt an accurate extended-hours rebound claim (e.g. 'AVGO夜盘逆势翻红') using yesterday's regular loss
                    if mentions_ext and _ext is not None:
                        if _ext > -2.0:
                            return match.group(0)
                        chg_use, tag_use = _ext, ext_lbl
                    else:
                        if _reg is None or _reg > -2.0:
                            return match.group(0)
                        chg_use, tag_use = _reg, "当日"
                    local_repairs.append(
                        f"M{idx}.{field_name}: 拦截对{tag_use}下跌股 {_sym}({chg_use:+.2f}%) 的「逆市/抗跌」误判"
                    )
                    return f"{_sym}{tag_use}回落({chg_use:+.2f}%)"

                new_txt = solo_re.sub(_solo_repl, new_txt)
            if new_txt != txt:
                updates[field_name] = new_txt

    # 4) Prevent aggressive 'sage' (核心主攻) tone when mainline basket or anchor is sharply selling off regular OR extended
    cur_tone = updates.get("action_tone", m.action_tone)
    cur_action = str(updates.get("action", m.action) or "")
    anc_u = m.anchor_sym.upper()
    reg_anc = chg_truth.get(anc_u)
    eff_anc = eff_chg_map.get(anc_u)
    anchor_chg = min(v for v in (reg_anc, eff_anc) if v is not None) if (reg_anc is not None or eff_anc is not None) else None
    reg_avg = (sum(chg_truth.values()) / len(chg_truth)) if chg_truth else None
    eff_avg = (sum(eff_chg_map.values()) / len(eff_chg_map)) if eff_chg_map else None
    basket_avg_1d = min(v for v in (reg_avg, eff_avg) if v is not None) if (reg_avg is not None or eff_avg is not None) else None
    reg_down_cnt = sum(1 for v in chg_truth.values() if v <= -0.5)
    eff_down_cnt = sum(1 for v in eff_chg_map.values() if v <= -0.5)
    majority_down = (
        (len(chg_truth) >= 3 and (reg_down_cnt * 3 >= len(chg_truth) * 2))
        or (len(eff_chg_map) >= 3 and (eff_down_cnt * 3 >= len(eff_chg_map) * 2))
    )
    severe_selloff = bool(
        (anchor_chg is not None and anchor_chg <= -3.5)
        or (basket_avg_1d is not None and basket_avg_1d <= -2.5)
        or (anchor_chg is not None and anchor_chg <= -2.5 and majority_down)
    )
    if cur_tone == "sage" and severe_selloff:
        updates["action_tone"] = "ochre"
        if re.search(r"(?:核心|重仓|全线|积极|防守).{0,2}主攻|积极进攻", cur_action):
            updates["action"] = re.sub(r"(?:核心|重仓|全线|积极|防守).{0,2}主攻|积极进攻", "高位回撤防守", cur_action)
        else:
            updates["action"] = f"高位回撤防守 · {cur_action}" if cur_action else "高位回撤防守 · 严禁急跌追多"
        local_repairs.append(
            f"M{idx}({m.anchor_sym}): 当日显著回撤(锚点={anchor_chg if anchor_chg is not None else 'N/A'}%/篮子均={basket_avg_1d if basket_avg_1d is not None else 'N/A'}%)，降级 action_tone sage -> ochre"
        )

    # 4b) Catch stale macro-rate title contradictions (e.g. '利率缓和' while 10Y yield >= 4.5% and rising over 5D)
    q_tnx = market.get_quote("^TNX")
    if (
        q_tnx is not None
        and q_tnx.price is not None
        and q_tnx.price >= 4.5
        and q_tnx.r5 is not None
        and q_tnx.r5 >= 1.0
    ):
        cur_title = str(updates.get("title", m.title) or "")
        if re.search(r"利率缓和|利率下行|降息共振", cur_title):
            updates["title"] = re.sub(r"利率缓和|利率下行|降息共振", "高利率博弈", cur_title)
            local_repairs.append(
                f"M{idx}.title: 10Y美债实测 {q_tnx.price:.2f}%(5D {q_tnx.r5:+.2f}%)，修正过时标题「利率缓和/下行」"
            )

    # 5) Keep inline '→' inside '|'-delimited chain from being misread as bullet separators by legacy splitters
    chain_now = str(updates.get("chain", m.chain) or "")
    if "|" in chain_now and "→" in chain_now:
        updates["chain"] = chain_now.replace(" → ", " 切向 ").replace("→", "切向")
        local_repairs.append(f"M{idx}.chain: 规范化步骤内箭头避免前端误断行")

    return local_repairs

_TRUSTED_SOURCE_DOMAINS: tuple[str, ...] = (
    "sec.gov",
    "fred.stlouisfed.org",
    "cboe.com",
    "federalreserve.gov",
    "bls.gov",
    "bea.gov",
    "census.gov",
    "philadelphiafed.org",
    "ismworld.org",
    "finance.yahoo.com",
    "wallstreetcn.com",
    "cnbc.com",
    "marketwatch.com",
    "investing.com",
    "seekingalpha.com",
    "finviz.com",
    "news.google.com",
    "nasdaq.com",
    "nyse.com",
    "reuters.com",
    "bloomberg.com",
)

_REQUIRED_MACRO_IDS: tuple[str, ...] = (
    "rate",
    "credit",
    "sentiment",
    "compute",
    "semi_demand",
)


@dataclass
class AuditCheck:
    """Result for one of the 6 self-audit dimensions."""

    dim: str
    passed: bool
    detail: str
    repaired: bool = False


@dataclass
class AuditReport:
    """Aggregated 6-dimension self-audit report."""

    passed: bool
    checks: list[AuditCheck] = field(default_factory=list)
    repairs: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    summary: str = ""


def _is_valid_http_url(url: str) -> bool:
    s = (url or "").strip()
    if not s or any(ch.isspace() for ch in s):
        return False
    parsed = urlparse(s)
    return parsed.scheme in ("http", "https") and bool(parsed.netloc) and bool(parsed.hostname)


def _is_trusted_url(url: str, verified_urls: set[str]) -> bool:
    if not _is_valid_http_url(url):
        return False
    if url in verified_urls:
        return True
    return False  # A reputable hostname does not verify an invented document path.


def _is_generic_quote_url(url: str) -> bool:
    """Return True if URL is a generic market quote, valuation profile, or EDGAR directory page."""
    s = (url or "").strip()
    if not _is_valid_http_url(s):
        return False
    parsed = urlparse(s)
    host = (parsed.hostname or "").lower()
    path = (parsed.path or "").lower()
    if host == "finance.yahoo.com" and path.startswith("/quote/"):
        return True
    if host in ("www.nasdaq.com", "nasdaq.com") and path.startswith("/market-activity/"):
        return True
    if host in ("www.sec.gov", "sec.gov") and (
        path.startswith("/edgar/searchedgar/") or path.startswith("/edgar/browse/")
    ):
        return True
    return False


def _extract_mainline_members(m: MainlineItem) -> set[str]:
    members: set[str] = set()
    if m.anchor_sym:
        members.add(m.anchor_sym.strip().upper())
    cleaned = re.sub(r"(?<=\d),(?=\d{3}\b)", "", m.stocks or "")
    depth = 0
    buf: list[str] = []
    parts: list[str] = []
    for ch in cleaned:
        if ch in ("(", "（"):
            depth += 1
        elif ch in (")", "）") and depth > 0:
            depth -= 1
        if ch == "," and depth == 0:
            parts.append("".join(buf))
            buf = []
        else:
            buf.append(ch)
    if buf:
        parts.append("".join(buf))
    for part in parts:
        if ":" in part:
            sym = part.split(":", 1)[0].strip().upper()
            if sym:
                members.add(sym)
    return members


_PCT_TOKEN_RE = re.compile(r"(?<![A-Za-z0-9.])([+-]?\d+(?:\.\d+)?)\s*%")
_MONEY_USD_RE = re.compile(
    r"(?:\$\s*(\d+(?:\.\d+)?)\s*(billion|million|trillion|[bmt])\b|(\d+(?:\.\d+)?)\s*(亿美元|万美元|兆美元|万亿美元))",
    re.IGNORECASE,
)
_ISO_DATE_TOKEN_RE = re.compile(r"\b(20\d{2}-\d{2}-\d{2})\b")
_MARKET_RETURN_PREFIX_RE = re.compile(r"(?:5日|20日|近\d+日|5D|20D|R5|R20|回撤|止损|仓位|风险|折价|溢价|涨跌)\s*[:：]?\s*$", re.IGNORECASE)


def _extract_pct_claims(text: str, *, skip_market_return_context: bool = False) -> list[float]:
    vals: list[float] = []
    for m in _PCT_TOKEN_RE.finditer(text or ""):
        if skip_market_return_context:
            prefix = (text or "")[max(0, m.start() - 12) : m.start()]
            if _MARKET_RETURN_PREFIX_RE.search(prefix):
                continue
        try:
            vals.append(abs(float(m.group(1))))
        except ValueError:
            continue
    return vals


def _extract_money_millions(text: str) -> list[tuple[float, str]]:
    """Extract dollar figures normalized to USD millions along with original display token."""
    out: list[tuple[float, str]] = []
    unit_scale = {
        "m": 1.0,
        "million": 1.0,
        "b": 1000.0,
        "billion": 1000.0,
        "t": 1_000_000.0,
        "trillion": 1_000_000.0,
        "万美元": 0.01,
        "亿美元": 100.0,
        "兆美元": 1_000_000.0,
        "万亿美元": 1_000_000.0,
    }
    for m in _MONEY_USD_RE.finditer(text or ""):
        if m.group(1) and m.group(2):
            num = float(m.group(1))
            scale = unit_scale.get(m.group(2).lower(), 1.0)
            out.append((num * scale, m.group(0).strip()))
        elif m.group(3) and m.group(4):
            num = float(m.group(3))
            scale = unit_scale.get(m.group(4), 1.0)
            out.append((num * scale, m.group(0).strip()))
    return out


def _verify_claim_numbers_and_dates(
    claim_text: str,
    source_text: str,
    source_event_date: str | None,
    *,
    strict_missing_source_nums: bool = False,
) -> tuple[bool | None, list[str]]:
    """Verify extractable numeric values & event dates in a claim against the matched source document (M1).

    Returns (numeric_verified, discrepancies):
    - `True` when quantitative claims match numbers present in source_text.
    - `False` when any asserted percentage, dollar figure, or event date contradicts source_text/event_date.
    - `None` when no comparable numeric assertions exist in the claim.
    """
    discrepancies: list[str] = []
    matched_any = False

    claim_pcts = _extract_pct_claims(claim_text, skip_market_return_context=True)
    source_pcts = _extract_pct_claims(source_text, skip_market_return_context=False)
    if claim_pcts and (source_pcts or strict_missing_source_nums):
        for cp in claim_pcts:
            if any(abs(cp - sp) <= max(0.5, 0.06 * max(cp, sp)) for sp in source_pcts):
                matched_any = True
            else:
                src_hint = ", ".join(f"{s:g}%" for s in source_pcts[:3]) if source_pcts else "原文无此百分比"
                discrepancies.append(f"主张百分比 {cp:g}% 与来源({src_hint})不符")

    claim_money = _extract_money_millions(claim_text)
    source_money = _extract_money_millions(source_text)
    if claim_money and (source_money or strict_missing_source_nums):
        for cm_val, cm_tok in claim_money:
            if any(abs(cm_val - sm_val) <= max(1.0, 0.06 * max(cm_val, sm_val)) for sm_val, _ in source_money):
                matched_any = True
            else:
                src_hint = ", ".join(tok for _, tok in source_money[:3]) if source_money else "原文无此金额"
                discrepancies.append(f"主张金额 {cm_tok} 与来源({src_hint})不符")

    if source_event_date:
        try:
            src_day = date.fromisoformat(source_event_date[:10])
            for dm in _ISO_DATE_TOKEN_RE.finditer(claim_text or ""):
                try:
                    c_day = date.fromisoformat(dm.group(1))
                except ValueError:
                    continue
                if abs((c_day - src_day).days) > 4:
                    discrepancies.append(f"主张日期 {dm.group(1)} 与来源事件日期 {src_day.isoformat()} 不符")
        except ValueError:
            pass

    if discrepancies:
        return False, discrepancies
    if matched_any:
        return True, []
    return None, []


def _build_current_source_index(bundle: IngestionBundle) -> dict[str, dict[str, Any]]:
    """Index every URL fetched in the current cycle along with content, symbol & event_date for claim verification."""
    index: dict[str, dict[str, Any]] = {}
    for f in bundle.primary.sec_filings:
        if _is_valid_http_url(f.url):
            index[f.url] = {
                "kind": "sec_filing",
                "sym": f.sym.upper(),
                "form": f.form,
                "event_date": str(getattr(f, "filing_date", "") or getattr(f, "filed_date", "") or "")[:10] or None,
                "title": f"{f.sym} {f.form}",
                "excerpt": (f.excerpt or "").strip(),
                "text": f"{f.sym} {f.form} {f.items or ''} {f.excerpt or ''}",
                "tag": "SEC",
            }
    for e in bundle.primary.edgar_stream:
        u = str(e.get("link") or "").strip()
        if _is_valid_http_url(u) and u not in index:
            title = str(e.get("title") or "")
            summary = str(e.get("summary") or "")
            raw_ev_d = str(e.get("published") or e.get("filed_date") or "")[:10]
            index[u] = {
                "kind": "edgar_stream",
                "sym": str(e.get("sym") or "").upper(),
                "event_date": raw_ev_d if _ISO_DATE_TOKEN_RE.match(raw_ev_d) else None,
                "title": title,
                "summary": summary,
                "excerpt": summary.strip(),
                "text": f"{title} {summary}",
                "tag": "SEC",
            }
    for n in bundle.news.research_items:
        if _is_valid_http_url(n.link) and n.link not in index:
            ev_d = n.pub_dt_utc.date().isoformat() if getattr(n, "pub_dt_utc", None) is not None else None
            index[n.link] = {
                "kind": "news",
                "sym": "",
                "event_date": ev_d,
                "title": n.title,
                "summary": n.summary,
                "excerpt": n.summary,
                "text": f"{n.title} {n.summary}",
                "tag": n.tag,
                "source": n.source,
            }
    for m_proxy in bundle.primary.macro_proxies:
        if _is_valid_http_url(m_proxy.source_url) and m_proxy.source_url not in index:
            index[m_proxy.source_url] = {
                "kind": "macro_proxy",
                "sym": "",
                "event_date": str(m_proxy.m1_date or "")[:10] or None,
                "title": m_proxy.title,
                "excerpt": m_proxy.feature,
                "text": f"{m_proxy.title} {m_proxy.feature} {m_proxy.plain}",
                "tag": m_proxy.chain_id,
            }
    for c in bundle.primary.calendar_events:
        if _is_valid_http_url(c.source_url) and c.source_url not in index:
            index[c.source_url] = {
                "kind": "calendar",
                "sym": "",
                "event_date": str(c.day or "")[:10] or None,
                "title": c.title,
                "excerpt": c.desc,
                "text": f"{c.title} {c.desc}",
                "tag": c.tag,
            }
    for sym, valuation in bundle.market.valuations.items():
        if valuation.forward_pe is not None and _is_valid_http_url(valuation.source_url) and valuation.source_url not in index:
            index[valuation.source_url] = {
                "kind": "valuation",
                "sym": sym.upper(),
                "event_date": None,
                "title": f"{sym} Forward P/E",
                "excerpt": "",
                "text": sym,
                "tag": "valuation",
            }
    for sym, fund in bundle.primary.sec_fundamentals.items():
        u = str(fund.get("source_url") or "").strip()
        if _is_valid_http_url(u) and u not in index:
            index[u] = {
                "kind": "sec_fundamental",
                "sym": sym.upper(),
                "event_date": str(fund.get("filed_date") or "")[:10] or None,
                "title": f"{sym} SEC XBRL",
                "excerpt": "",
                "text": sym,
                "tag": "sec_fundamental",
            }
    return index


def _collect_verified_urls(bundle: IngestionBundle) -> set[str]:
    return set(_build_current_source_index(bundle).keys())


def _fallback_url_for_anchor(anchor_sym: str, bundle: IngestionBundle) -> str:
    sym_u = anchor_sym.upper()
    for f in bundle.primary.sec_filings:
        if f.sym.upper() == sym_u and _is_valid_http_url(f.url):
            return f.url
    for n in bundle.news.research_items:
        if find_primary_matched_company(n.title, n.summary, {sym_u}, preferred_anchor=sym_u) and _is_valid_http_url(n.link):
            return n.link
    return f"https://finance.yahoo.com/quote/{anchor_sym}"


_ROUTINE_DIVIDEND_RE = re.compile(
    r"(?:quarterly\s+(?:cash\s+)?dividend|declared\s+(?:the\s+payment\s+of\s+)?(?:its\s+|a\s+)?(?:regular\s+)?quarterly\s+dividend|现金股息披露|季度股息)",
    re.IGNORECASE,
)
_MATERIAL_DIVIDEND_RE = re.compile(
    r"(?:special\s+dividend|extraordinary\s+dividend|increase(?:d|s)?\s+(?:its\s+)?(?:quarterly\s+)?dividend|"
    r"raise(?:d|s)?\s+(?:its\s+)?dividend|suspend(?:ed|s)?\s+(?:its\s+)?dividend|eliminat(?:ed|es)\s+(?:its\s+)?dividend|"
    r"cut(?:s)?\s+(?:its\s+)?dividend|特别股息|大幅增派|暂停派息)",
    re.IGNORECASE,
)
_ROUTINE_DIRECTOR_502_RE = re.compile(
    r"(?:\b5\.02\b|appointed\s+.{0,60}board\s+of\s+directors|elected\s+.{0,60}board\s+of\s+directors|"
    r"retir(?:e|ed|ing)\s+from\s+the\s+board|董事任职|董事会成员变动)",
    re.IGNORECASE,
)
_MATERIAL_EXEC_OR_EVENT_RE = re.compile(
    r"(?:\b(?:1\.01|2\.01|2\.02|2\.05|2\.06|7\.01)\b|chief\s+executive|\bceo\b|chief\s+financial|\bcfo\b|"
    r"merger|acquisition|buyout|guidance|outlook|earnings|revenue|restructur|辞职|业绩|指引|并购|收购)",
    re.IGNORECASE,
)
_ET_SEGMENT_TIME_RE = re.compile(r"(?:(\d{1,2})[-/月](\d{1,2})日?\s*)?(\d{1,2}):(\d{2})\s*ET\b", re.IGNORECASE)


def _is_routine_or_stale_sec_filing(
    rec: dict[str, Any],
    *,
    now_et_date: date | None = None,
) -> tuple[bool, str]:
    """Downgrade >14d stale 8-K or routine dividend/board-seat 8-K filings to market_reference_only."""
    form_u = str(rec.get("form") or "").strip().upper()
    if not form_u.startswith("8-K"):
        return False, ""
    ev_date_str = str(rec.get("event_date") or "").strip()[:10]
    if now_et_date is not None and ev_date_str:
        try:
            filed_d = date.fromisoformat(ev_date_str)
            age_days = (now_et_date - filed_d).days
            if age_days > 14:
                return (
                    True,
                    f"SEC {rec.get('sym', '')} {form_u} 申报日期({ev_date_str})距今已超 {age_days} 天（>14天），仅作历史参考，不构成当期催化实证。",
                )
        except ValueError:
            pass
    text_blob = f"{rec.get('title') or ''} {rec.get('text') or ''} {rec.get('excerpt') or ''}"
    if _ROUTINE_DIVIDEND_RE.search(text_blob) and not _MATERIAL_DIVIDEND_RE.search(text_blob):
        return (
            True,
            f"SEC {rec.get('sym', '')} {form_u} 属常规季度现金股息例行披露，不构成产业或业绩增量催化实证。",
        )
    if _ROUTINE_DIRECTOR_502_RE.search(text_blob) and not _MATERIAL_EXEC_OR_EVENT_RE.search(text_blob):
        return (
            True,
            f"SEC {rec.get('sym', '')} {form_u} 属例行董事/治理人事披露（Item 5.02），不构成公司业绩或产业催化实证。",
        )
    return False, ""


def _evaluate_mainline_citation(
    m: MainlineItem,
    source_index: dict[str, dict[str, Any]],
    prior_verified_urls: set[str],
    *,
    was_unmatched_before_repair: bool = False,
    now_et_date: date | None = None,
) -> CitationAudit:
    """Classify a mainline citation across URL syntax, source traceability, and claim support."""
    url = (m.source_url or "").strip()
    if not _is_valid_http_url(url):
        return CitationAudit(
            url_syntax_valid=False,
            source_traceability="unmatched",
            claim_support="unverified_relevance",
            note="URL 语法非法，未通过任何层级验证。",
        )

    members = _extract_mainline_members(m)
    claim_context = f"{m.title} {m.chain} {m.plain} {m.summary}"

    if _is_generic_quote_url(url):
        return CitationAudit(
            url_syntax_valid=True,
            source_traceability="generic_quote_page",
            claim_support="market_reference_only",
            note=(
                "原引用未命中本轮采集已回退至通用行情入口，仅作行情查阅，不能证明公司催化论点。"
                if was_unmatched_before_repair
                else "通用行情/估值或 EDGAR 检索入口：仅可追溯公开页面，不构成当前公司催化论点已获证实。"
            ),
        )

    rec = source_index.get(url)
    if rec is not None:
        kind = rec["kind"]
        ev_date = rec.get("event_date")
        if kind == "sec_filing":
            if rec["sym"] in members and rec["excerpt"]:
                is_routine_stale, routine_note = _is_routine_or_stale_sec_filing(rec, now_et_date=now_et_date)
                if is_routine_stale:
                    return CitationAudit(
                        url_syntax_valid=True,
                        source_traceability="current_cycle_verified",
                        claim_support="market_reference_only",
                        matched_symbol=rec["sym"],
                        matched_event_date=ev_date,
                        note=routine_note,
                    )
                num_ok, num_errs = _verify_claim_numbers_and_dates(claim_context, rec["text"], ev_date)
                if num_ok is False:
                    return CitationAudit(
                        url_syntax_valid=True,
                        source_traceability="current_cycle_verified",
                        claim_support="unverified_relevance",
                        matched_symbol=rec["sym"],
                        matched_event_date=ev_date,
                        numeric_verified=False,
                        numeric_discrepancies=num_errs,
                        note=f"本轮 SEC {rec['sym']} {rec['form']} 同文档数值/日期核验冲突：{'；'.join(num_errs)}",
                    )
                return CitationAudit(
                    url_syntax_valid=True,
                    source_traceability="current_cycle_verified",
                    claim_support="company_catalyst_supported",
                    matched_symbol=rec["sym"],
                    matched_event_date=ev_date,
                    numeric_verified=num_ok,
                    note=f"本轮 SEC {rec['sym']} {rec['form']} 一手申报含正文摘录，直接对应本主线核心标的。",
                )
            if rec["sym"] in members:
                return CitationAudit(
                    url_syntax_valid=True,
                    source_traceability="current_cycle_verified",
                    claim_support="unverified_relevance",
                    matched_symbol=rec["sym"],
                    matched_event_date=ev_date,
                    note=f"本轮 SEC {rec['sym']} {rec['form']} 仅采集索引未取正文，尚不足以单独证实论点。",
                )
            return CitationAudit(
                url_syntax_valid=True,
                source_traceability="current_cycle_verified",
                claim_support="unverified_relevance",
                matched_symbol=rec["sym"],
                matched_event_date=ev_date,
                note=f"本轮 SEC 公告主体为 {rec['sym']}，与本主线锚定标的未直接匹配，关联性待核验。",
            )

        if kind in ("news", "edgar_stream"):
            matched_sym = find_primary_matched_company(
                rec.get("title", ""),
                rec.get("summary") or rec.get("excerpt") or rec.get("text", ""),
                members,
                preferred_anchor=m.anchor_sym,
            )
            if matched_sym:
                if m.action_tone != "terra" and is_negative_evidence_headline(rec.get("title", "")):
                    return CitationAudit(
                        url_syntax_valid=True,
                        source_traceability="current_cycle_verified",
                        claim_support="unverified_relevance",
                        matched_symbol=matched_sym,
                        matched_event_date=ev_date,
                        note="新闻标题命中辟谣/负向极性词（如否认/取消/下调/遭调查等），禁作看多主线正向催化证实。",
                    )
                num_ok, num_errs = _verify_claim_numbers_and_dates(claim_context, rec["text"], ev_date)
                if num_ok is False:
                    return CitationAudit(
                        url_syntax_valid=True,
                        source_traceability="current_cycle_verified",
                        claim_support="unverified_relevance",
                        matched_symbol=matched_sym,
                        matched_event_date=ev_date,
                        numeric_verified=False,
                        numeric_discrepancies=num_errs,
                        note=f"来源同文档数值/日期核验冲突：{'；'.join(num_errs)}，不可标记为已证实。",
                    )
                return CitationAudit(
                    url_syntax_valid=True,
                    source_traceability="current_cycle_verified",
                    claim_support="company_catalyst_supported",
                    matched_symbol=matched_sym,
                    matched_event_date=ev_date,
                    numeric_verified=num_ok,
                    note="本轮采集正文提及主线核心标的，具备主题对应关系（媒体快讯仍建议复核一手原文）。",
                )
            if is_macro_relevant_to_mainline(rec["text"], rec.get("tag", ""), claim_context):
                return CitationAudit(
                    url_syntax_valid=True,
                    source_traceability="current_cycle_verified",
                    claim_support="macro_inferred",
                    matched_event_date=ev_date,
                    inference_link=f"跨行业宏观/市场线索（{rec['title'][:60]}）→ 经利率/风险偏好/行业景气传导 → 映射至 {m.anchor_sym} 主线",
                    note="跨行业宏观证据已保留并标明推断环节，不构成单公司催化直接证实。",
                )
            return CitationAudit(
                url_syntax_valid=True,
                source_traceability="current_cycle_verified",
                claim_support="unverified_relevance",
                matched_event_date=ev_date,
                note="来源在本轮采集中可追溯，但正文未提及锚定标的且缺乏与本主线论点的明确传导关系，不能标记为已证实。",
            )

        if kind in ("macro_proxy", "calendar"):
            return CitationAudit(
                url_syntax_valid=True,
                source_traceability="current_cycle_verified",
                claim_support="macro_inferred",
                matched_event_date=ev_date,
                inference_link=f"宏观指标/官方日程（{rec['title'][:60]}）→ 估值分母或周期预期传导 → 映射至 {m.anchor_sym} 主线",
                note="宏观或官方日程线索：需经传导推断环节，不构成单公司微观催化直接证实。",
            )

        return CitationAudit(
            url_syntax_valid=True,
            source_traceability="current_cycle_verified",
            claim_support="market_reference_only",
            matched_symbol=rec.get("sym") or None,
            matched_event_date=ev_date,
            note="财务/估值快照参考，不构成当期公司事件催化证实。",
        )

    if url in prior_verified_urls:
        return CitationAudit(
            url_syntax_valid=True,
            source_traceability="prior_cycle_carried",
            claim_support="unverified_relevance",
            note="上轮延续链接：本轮未重新采集校验，不可凭 URL 合法获得当前公司催化已证实标记。",
        )

    return CitationAudit(
        url_syntax_valid=True,
        source_traceability="unmatched",
        claim_support="unverified_relevance",
        note="链接语法合法但未命中本轮或上轮已采集信源，不可视为已证实。",
    )


def _audit_evidence_items(
    m: MainlineItem,
    source_index: dict[str, dict[str, Any]],
    prior_verified_urls: set[str],
    *,
    now_et_date: date | None = None,
) -> list[ResearchEvidence]:
    """Audit each reasoning.evidence entry against the 3-tier verification model."""
    if not m.reasoning or not m.reasoning.evidence:
        return []
    members = _extract_mainline_members(m)
    claim_context = f"{m.title} {m.chain} {m.plain} {m.summary}"
    audited: list[ResearchEvidence] = []
    for ev in m.reasoning.evidence:
        url = (ev.source_url or "").strip()
        syntax_ok = _is_valid_http_url(url)
        if not syntax_ok:
            audited.append(ev.model_copy(update={
                "url_valid": False,
                "source_traceable": "unmatched",
                "claim_support": "unverified_relevance",
                "inference_note": "链接语法非法，关联性不可验证。",
            }))
            continue
        if _is_generic_quote_url(url):
            is_cross_mapping = ev.kind == "market" and "映射" in ev.text
            audited.append(ev.model_copy(update={
                "url_valid": True,
                "source_traceable": "generic_quote_page",
                "claim_support": "macro_inferred" if is_cross_mapping else "market_reference_only",
                "inference_note": (
                    ev.inference_note
                    or f"跨市场行情映射：需经产业链传导推断至 {m.anchor_sym}，不构成单公司公告证实。"
                ) if is_cross_mapping else ev.inference_note,
            }))
            continue
        rec = source_index.get(url)
        if rec is not None:
            ev_date = rec.get("event_date")
            matched_sym: str | None = rec.get("sym") or None
            num_ok: bool | None = None
            if rec["kind"] == "sec_filing":
                if rec["sym"] in members and rec["excerpt"]:
                    is_routine_stale, routine_note = _is_routine_or_stale_sec_filing(rec, now_et_date=now_et_date)
                    if is_routine_stale:
                        support = "market_reference_only"
                        note = routine_note
                    else:
                        num_ok, num_errs = _verify_claim_numbers_and_dates(
                            f"{ev.text} {ev.as_of or ''}", rec["text"], ev_date, strict_missing_source_nums=True
                        )
                        if num_ok is False:
                            support = "unverified_relevance"
                            note = f"同文档数值/日期核验冲突：{'；'.join(num_errs)}"
                        else:
                            support = "company_catalyst_supported"
                            note = None
                elif rec["sym"] in members:
                    support = "unverified_relevance"
                    note = "SEC 申报仅索引无正文，催化影响待核验。"
                else:
                    support = "unverified_relevance"
                    note = f"SEC 公告主体 {rec['sym']} 与主线标的未直接匹配。"
            elif rec["kind"] in ("news", "edgar_stream"):
                matched_news_sym = find_primary_matched_company(
                    rec.get("title", ""),
                    rec.get("summary") or rec.get("excerpt") or rec.get("text", ""),
                    members,
                    preferred_anchor=m.anchor_sym,
                )
                if matched_news_sym:
                    matched_sym = matched_news_sym
                    if m.action_tone != "terra" and is_negative_evidence_headline(rec.get("title", "")):
                        support = "unverified_relevance"
                        note = "新闻标题命中辟谣/负向极性词，禁作看多主线正向催化证实。"
                    else:
                        num_ok, num_errs = _verify_claim_numbers_and_dates(
                            f"{ev.text} {ev.as_of or ''}", rec["text"], ev_date, strict_missing_source_nums=bool(rec.get("excerpt"))
                        )
                        if num_ok is False:
                            support = "unverified_relevance"
                            note = f"同文档数值/日期核验冲突：{'；'.join(num_errs)}"
                        else:
                            support = "company_catalyst_supported"
                            note = None
                elif is_macro_relevant_to_mainline(f"{rec['text']} {ev.text}", rec.get("tag", ""), claim_context):
                    support = "macro_inferred"
                    note = ev.inference_note or f"跨行业宏观线索：需经宏观传导推断环节关联至 {m.anchor_sym}。"
                else:
                    support = "unverified_relevance"
                    note = f"正文未直接提及 {m.anchor_sym} 或同链条标的且缺少明确传导关系，关联性待核验。"
            elif rec["kind"] in ("macro_proxy", "calendar"):
                support = "macro_inferred"
                note = ev.inference_note or f"跨行业宏观/日程线索：需经传导推断环节关联至 {m.anchor_sym}。"
            else:
                support = "market_reference_only"
                note = ev.inference_note
            audited.append(ev.model_copy(update={
                "url_valid": True,
                "source_traceable": "current_cycle",
                "claim_support": support,
                "matched_symbol": matched_sym,
                "matched_event_date": ev_date,
                "numeric_verified": num_ok,
                "inference_note": note,
            }))
        elif url in prior_verified_urls:
            audited.append(ev.model_copy(update={
                "url_valid": True,
                "source_traceable": "prior_cycle",
                "claim_support": "unverified_relevance",
                "inference_note": "上轮延续证据链接，本轮未重新核验正文。",
            }))
        else:
            audited.append(ev.model_copy(update={
                "url_valid": True,
                "source_traceable": "unmatched",
                "claim_support": "unverified_relevance",
                "inference_note": "未命中本轮或上轮采集信源，不可标记为已证实。",
            }))
    return audited


def _scan_forbidden_tokens(obj: Any, path: str = "$") -> list[str]:
    issues: list[str] = []
    if isinstance(obj, str):
        if _GOOGLE_DATE_RE.search(obj):
            issues.append(f"{path}: Google Date(...) literal")
        if _PLACEHOLDER_RE.search(obj):
            issues.append(f"{path}: placeholder token")
    elif isinstance(obj, float):
        if not math.isfinite(obj):
            issues.append(f"{path}: non-finite float")
    elif isinstance(obj, dict):
        for k, v in obj.items():
            issues.extend(_scan_forbidden_tokens(v, f"{path}.{k}"))
    elif isinstance(obj, list):
        for idx, item in enumerate(obj):
            issues.extend(_scan_forbidden_tokens(item, f"{path}[{idx}]"))
    return issues


_INTERNAL_ENUM_DISPLAY_MAP: tuple[tuple[str, str], ...] = (
    ("STOP_BREACHED_INVALIDATED", "跌破防守位失效"),
    ("BELOW_BUY_ZONE_ABOVE_STOP", "低于买区待承接"),
    ("ABOVE_ENTRY_ZONE_WAIT", "高于买区等回踩"),
    ("CASH_PARK_ACTIVE", "现金压舱"),
    ("IN_ENTRY_ZONE", "处于参考买区"),
    ("STOP_BREACHED", "跌破防守位"),
    ("VETO_AVOID", "风控否决回避"),
    ("NIGHT_SESSION", "23H夜盘"),
    ("AFTER_HOURS", "美股盘后"),
    ("PRE_MARKET", "美股盘前"),
    ("OFF_HOURS", "休市复盘"),
    ("amber_elevated", "波动偏高警戒"),
    ("amber_inverted", "波动倒挂警戒"),
    ("red_crisis", "危机防守"),
)
_INTERNAL_ENUM_RE = re.compile(
    r"(?<![A-Za-z0-9_])(" + "|".join(re.escape(k) for k, _ in _INTERNAL_ENUM_DISPLAY_MAP) + r")(?![A-Za-z0-9_])"
)
_INTERNAL_ENUM_LOOKUP: dict[str, str] = dict(_INTERNAL_ENUM_DISPLAY_MAP)


def _sanitize_internal_enums(text: str) -> str:
    """Replace leaked machine-only internal enum tokens in user-facing meta copy with Chinese labels."""
    if not text:
        return text
    return _INTERNAL_ENUM_RE.sub(lambda m: _INTERNAL_ENUM_LOOKUP.get(m.group(1), m.group(1)), text)


def _sanitize_text(text: str, default: str) -> str:
    s = (text or "").strip()
    if not s:
        return default
    s = _GOOGLE_DATE_RE.sub("", s)
    s = _PLACEHOLDER_RE.sub("待跟踪", s)
    return s.strip() or default


_INTRADAY_STALE_PHRASE_SUBS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"今晚美股开盘后?"), "当前美股盘中至收盘"),
    (re.compile(r"今晚开盘看"), "盘中至收盘看"),
    (re.compile(r"待今晚开盘"), "待盘中承接与收盘"),
    (re.compile(r"美股尚未开盘|美股未开盘"), "美股盘中交易进行中"),
    (re.compile(r"今晚半日市开盘"), "盘中至提前收市"),
)


def _sanitize_intraday_phrasing(text: str) -> str:
    out = text
    for pat, repl in _INTRADAY_STALE_PHRASE_SUBS:
        out = pat.sub(repl, out)
    return out


_WEEKEND_ACTIVE_PHRASE_SUBS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"今天要盯的是"), "下个开市窗口要盯的是"),
    (re.compile(r"今日要盯的是"), "下个开市窗口要盯的是"),
    (re.compile(r"今[天日]盘前"), "下个交易日盘前"),
    (re.compile(r"今晚美股开盘"), "下个交易日美股开盘"),
    (re.compile(r"今晚开盘"), "下个交易日开盘"),
    (re.compile(r"今[天日]美股开盘"), "下个交易日美股开盘"),
    (re.compile(r"今[天日]开盘"), "下个交易日开盘"),
)

_GATE_DATE_RE = re.compile(
    r"^(?:(20\d{2})[-/年]\s*)?(\d{1,2})[-/月]\s*(\d{1,2})日?(?:\s+(\d{1,2}:\d{2})(?:\s*(ET|EST|EDT|UTC\+8))?)?[\s：:·\-]*(.*)$",
    re.IGNORECASE,
)
_EQUITY_SESSION_WORD_RE = re.compile(r"盘前|开盘|常规盘|盘中|盘后|收盘|期货|期指|夜盘|23H")
_ALWAYS_EXEMPT_GATE_RE = re.compile(r"BTC|比特币|休市")


_UNVERIFIED_CAUSAL_CLAIM_RE = re.compile(r"(拉翻|拖垮|倒逼|血洗|直接导致|强行带崩)")


def _match_official_calendar_url(ev: CalendarEvent) -> tuple[str | None, str]:
    """Match an event to its specific official agency schedule URL; never misassign FOMC to unrelated events."""
    blob = f"{ev.title} {ev.tag} {ev.desc}".lower()
    if any(k in blob for k in ("philly fed", "philadelphia fed", "费城联储")):
        return (
            "https://www.philadelphiafed.org/surveys-and-data/regional-economic-analysis/manufacturing-business-outlook-survey",
            "匹配费城联储制造业指数官方页面",
        )
    if any(k in blob for k in ("retail sales", "零售销售", "census")):
        return "https://www.census.gov/retail/index.html", "匹配美国普查局 Census 零售销售官方页面"
    if any(k in blob for k in ("fomc", "美联储", "fed ", "利率决议", "powell", "鲍威尔", "褐皮书", "点阵图")):
        return "https://www.federalreserve.gov/monetarypolicy/fomccalendars.htm", "匹配美联储 FOMC 官方日程"
    if any(k in blob for k in ("cpi", "ppi", "非农", "就业", "失业", "jolts", "payroll", "bls")):
        return "https://www.bls.gov/schedule/news_release/", "匹配美国劳工统计局 BLS 官方日程"
    if any(k in blob for k in ("pce", "gdp", "个人消费", "bea")):
        return "https://www.bea.gov/news/schedule", "匹配美国经济分析局 BEA 官方日程"
    if any(k in blob for k in ("财报", "季报", "earnings", "10-q", "10-k", "8-k", "sec")):
        return "https://www.sec.gov/edgar/searchedgar/companysearch", "匹配 SEC EDGAR 官方公告入口"
    if any(k in blob for k in ("nyse", "休市", "提前收市", "交易所", "纳斯达克", "nasdaq")):
        return "https://www.nyse.com/markets/hours-calendars", "匹配 NYSE 官方交易日历"
    return None, ""


_AUDIT_ML_BUCKET_PCT_RE = re.compile(r"(?<![A-Z0-9])(M[1-5])\s*[（(]\s*(\d+(?:\.\d+)?)\s*%\s*[）)]")
_AUDIT_INDEP_BUCKET_PCT_RE = re.compile(r"独立\s*[（(]\s*(\d+(?:\.\d+)?)\s*%\s*[）)]")


def resolve_effective_watch_gate_price(q: Any, market_session: str, now: datetime) -> float | None:
    """Check the anchor against the quote event time, never the later publication time."""
    if q is None or any(getattr(q, flag, False) for flag in ("stale", "isStale", "tradingHalted")):
        return None
    session = market_session.upper().replace("OVERNIGHT", "NIGHT_SESSION")
    extended = session in {"NIGHT_SESSION", "PRE_MARKET", "AFTER_HOURS"}
    if extended:
        if str(getattr(q, "ahSession", "")).upper().replace("OVERNIGHT", "NIGHT_SESSION") != session:
            return None
        price = getattr(q, "ahPrice", None)
        stamp = getattr(q, "ahTsUtc", None)
        if not stamp:
            trade_day = get_us_trade_date(now)
            if getattr(q, "ahTradeDate", None) != trade_day.isoformat():
                return None
            stamp = getattr(q, "fetchedAtUtc", None)
    elif session in {"REGULAR", "INTRADAY"}:
        price = getattr(q, "price", None)
        stamp = getattr(q, "tsUtc", None) or getattr(q, "fetchedAtUtc", None)
    else:
        return None
    if not stamp or isinstance(price, bool) or not isinstance(price, (float, int)):
        return None
    try:
        dt = datetime.fromisoformat(str(stamp).replace("Z", "+00:00"))
    except ValueError:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    if not -30 <= (now - dt).total_seconds() <= (18 if extended else 1800):
        return None
    return float(price) if math.isfinite(price) and price > 0 else None


def _resync_stance_after_auditor_setup_repair(setups: list[Any]) -> str:
    """Rebuild conserved meta.stance bucket summary when auditor safety nets mutate setup allocations."""
    ml_alloc: dict[str, int] = {f"M{i}": 0 for i in range(1, 6)}
    indep_alloc = 0
    holdings: list[str] = []
    for s in setups:
        pct = int(round(float(getattr(s, "position_pct", 0.0) or 0.0)))
        if pct <= 0:
            continue
        sym = str(getattr(s, "symbol", "") or "").strip().upper()
        ml_id = str(getattr(s, "mainline", "") or "").strip().upper()
        if ml_id in ml_alloc:
            ml_alloc[ml_id] += pct
        else:
            indep_alloc += pct
        if sym:
            holdings.append(f"{sym} {pct}%")
    total_alloc = sum(ml_alloc.values()) + indep_alloc
    if total_alloc <= 0:
        return "当前配置 0%（全仓现金机动观望，严守风控与财报盲盒纪律）"
    buckets = [f"{mid}({pct}%)" for mid, pct in ml_alloc.items() if pct > 0]
    if indep_alloc > 0:
        buckets.append(f"独立({indep_alloc}%)")
    detail = f"：{' / '.join(holdings)}" if holdings else ""
    return f"当前配置 {total_alloc}%（{' + '.join(buckets)}{detail}），其余现金机动并严守止损与盲盒纪律。"


def audit_stance_allocation_conservation(stance: str, setups: list[Any]) -> tuple[bool, list[str]]:
    """Verify meta.stance mainline + independent bucket percentages conserve total setup allocation."""
    ml_alloc: dict[str, int] = {f"M{i}": 0 for i in range(1, 6)}
    indep_alloc = 0
    for s in setups:
        pct = int(round(float(getattr(s, "position_pct", 0.0) or 0.0)))
        if pct <= 0:
            continue
        ml_id = str(getattr(s, "mainline", "") or "").strip().upper()
        if ml_id in ml_alloc:
            ml_alloc[ml_id] += pct
        else:
            indep_alloc += pct
    total_alloc = sum(ml_alloc.values()) + indep_alloc

    text = str(stance or "")
    reported_mls: dict[str, int] = {}
    errors: list[str] = []
    for m_bkt in _AUDIT_ML_BUCKET_PCT_RE.finditer(text):
        mid = m_bkt.group(1).upper()
        val = int(round(float(m_bkt.group(2))))
        if mid in reported_mls and reported_mls[mid] != val:
            errors.append(f"meta.stance 主线 {mid} 重复出现且数值冲突({reported_mls[mid]}% vs {val}%)")
        reported_mls[mid] = val
    reported_indep: int | None = None
    for m_ind in _AUDIT_INDEP_BUCKET_PCT_RE.finditer(text):
        val = int(round(float(m_ind.group(1))))
        if reported_indep is not None and reported_indep != val:
            errors.append(f"meta.stance 独立仓位重复出现且数值冲突({reported_indep}% vs {val}%)")
        reported_indep = val

    if total_alloc == 0:
        bad_mls = [f"{mid}({v}%)" for mid, v in sorted(reported_mls.items()) if v > 0]
        if bad_mls:
            errors.append(f"总配置仓位为0%但meta.stance含非零主线: {'/'.join(bad_mls)}")
        if (reported_indep or 0) > 0:
            errors.append(f"总配置仓位为0%但meta.stance含非零独立仓位({reported_indep}%)")
        return len(errors) == 0, errors

    for mid in ("M1", "M2", "M3", "M4", "M5"):
        actual = ml_alloc[mid]
        rep = reported_mls.get(mid)
        if actual > 0:
            if rep is None:
                errors.append(f"meta.stance 缺席持仓主线 {mid}({actual}%)")
            elif rep != actual:
                errors.append(f"meta.stance 主线 {mid} 数值不符(文案{rep}% != 实配{actual}%)")
        elif (rep or 0) > 0:
            errors.append(f"meta.stance 误报零仓主线 {mid}({rep}%)")

    if indep_alloc > 0:
        if reported_indep is None:
            errors.append(f"meta.stance 缺席独立仓位({indep_alloc}%)")
        elif reported_indep != indep_alloc:
            errors.append(f"meta.stance 独立仓位不符(文案{reported_indep}% != 实配{indep_alloc}%)")
    elif (reported_indep or 0) > 0:
        errors.append(f"meta.stance 误报零仓独立仓位({reported_indep}%)")

    reported_sum = sum(reported_mls.values()) + (reported_indep or 0)
    if reported_sum != total_alloc:
        errors.append(f"meta.stance 分主线+独立仓位之和({reported_sum}%) != 总配置仓位({total_alloc}%)")

    return len(errors) == 0, errors


def _soften_unsupported_causal_headline(text: str) -> tuple[str, bool]:
    """Replace strong unverified causal verbs (e.g. '拉翻') with associative wording when lacking direct proof."""
    if not text or not _UNVERIFIED_CAUSAL_CLAIM_RE.search(text):
        return text, False
    updated = _UNVERIFIED_CAUSAL_CLAIM_RE.sub("同期联动影响", text)
    if "因果待证" not in updated:
        updated = f"{updated}（跨市场因果待证）"
    return updated, updated != text


def _sanitize_weekend_phrasing(text: str) -> str:
    out = text
    for pat, repl in _WEEKEND_ACTIVE_PHRASE_SUBS:
        out = pat.sub(repl, out)
    return out


def _sort_same_day_next_gate_segments(next_gate: str) -> tuple[str, bool]:
    """Chronologically sort out-of-order ET timestamps within arrow-separated next_gate segments."""
    raw = (next_gate or "").strip()
    if not raw or ("→" not in raw and "->" not in raw):
        return raw, False
    sep = " → " if "→" in raw else " -> "
    parts = [p.strip() for p in re.split(r"\s*(?:→|->)\s*", raw) if p.strip()]
    if len(parts) < 2:
        return raw, False

    parsed: list[tuple[int, tuple[int, int, int] | None, str]] = []
    date_keys: set[tuple[int, int]] = set()
    for idx, seg in enumerate(parts):
        m = _ET_SEGMENT_TIME_RE.search(seg)
        if not m:
            parsed.append((idx, None, seg))
            continue
        mo_s, dy_s, hh_s, mm_s = m.groups()
        hh, mm = int(hh_s), int(mm_s)
        if not (0 <= hh <= 23 and 0 <= mm <= 59):
            parsed.append((idx, None, seg))
            continue
        if mo_s and dy_s:
            d_key = (int(mo_s), int(dy_s))
            date_keys.add(d_key)
            parsed.append((idx, (d_key[0], d_key[1], hh * 60 + mm), seg))
        else:
            parsed.append((idx, (0, 0, hh * 60 + mm), seg))

    # Only sort timed runs that share the same day (or all omit explicit date) so cross-day milestones stay intact
    timed_indices = [i for i, (_, ts, _) in enumerate(parsed) if ts is not None]
    if len(timed_indices) < 2:
        return raw, False
    # If mixing explicit dates and undated segments, assume undated shares the single explicit date if unique
    if len(date_keys) == 1:
        uniq_mo, uniq_dy = next(iter(date_keys))
        parsed = [
            (i, (uniq_mo, uniq_dy, ts[2]) if (ts is not None and ts[0] == 0) else ts, seg)
            for i, ts, seg in parsed
        ]
    elif len(date_keys) > 1:
        return raw, False

    sorted_timed = sorted(
        [parsed[i] for i in timed_indices],
        key=lambda item: (item[1] or (99, 99, 9999), item[0]),
    )
    rebuilt = list(parts)
    for slot_idx, (_, _, seg) in zip(timed_indices, sorted_timed):
        rebuilt[slot_idx] = seg
    new_gate = sep.join(rebuilt)
    return (new_gate, new_gate != raw)


def _sanitize_candidate_linked_to(
    cand: CandidateItem,
    mainlines: list[MainlineItem],
) -> tuple[str, bool]:
    """Repair mismatched candidate.linked_to pointing to an unrelated or zombie mainline (e.g. dumping into M5)."""
    raw_link = (cand.linked_to or "").strip()
    m_ref = re.match(r"^(M[1-5])\b", raw_link, re.IGNORECASE)
    if not m_ref:
        return raw_link or "独立观察", (not raw_link)
    target_id = m_ref.group(1).upper()
    target_ml = next((ml for ml in mainlines if ml.id.upper() == target_id), None)
    if target_ml is None:
        return "独立观察", True

    cand_syms = set(_extract_syms_any_sep(cand.stocks))
    ml_syms = {target_ml.anchor_sym.strip().upper(), *_extract_syms_any_sep(target_ml.stocks)}
    if cand_syms & ml_syms:
        return raw_link, False

    # Check domain token overlap (CJK 2-grams or English words >= 3 chars)
    def _domain_toks(txt: str) -> set[str]:
        toks = {w.lower() for w in re.findall(r"[A-Za-z]{3,}", txt or "")}
        stop = {"观察", "主线", "板块", "主题", "修复", "领跑", "独立", "避险", "定价", "二次", "出清", "超跌"}
        for seq in re.findall(r"[\u4e00-\u9fff]{2,}", txt or ""):
            for i in range(len(seq) - 1):
                bg = seq[i : i + 2]
                if bg not in stop:
                    toks.add(bg)
        return toks

    c_toks = _domain_toks(f"{cand.name} {cand.stocks}")
    m_toks = _domain_toks(f"{target_ml.title} {target_ml.chain}")
    if len(c_toks & m_toks) >= 2 and target_ml.score >= 45:
        return raw_link, False
    return "独立观察", True


def _sanitize_closed_day_next_gate(next_gate: str, now_utc: datetime) -> tuple[str, bool]:
    """Intercept and repair any next_gate segment claiming a market open/session on a weekend/NYSE holiday."""
    raw = (next_gate or "").strip()
    if not raw:
        return raw, False
    now_et = now_utc.astimezone(TZ_ET)
    sep = " → " if "→" in raw else (" -> " if "->" in raw else "；")
    parts = [p.strip() for p in re.split(r"\s*(?:→|->|；|;|\r?\n)\s*", raw) if p.strip()]
    changed = False
    repaired_parts: list[str] = []
    milestone = get_next_us_market_milestone(now_utc)
    for part in parts:
        m = _GATE_DATE_RE.match(part)
        if m:
            yr_s, mo_s, dy_s, hm_s, tz_s, rest = m.groups()
            yr = int(yr_s) if yr_s else now_et.year
            mo, dy = int(mo_s), int(dy_s)
            if not yr_s:
                if mo == 1 and now_et.month == 12:
                    yr += 1
                elif mo == 12 and now_et.month == 1:
                    yr -= 1
            try:
                cand_d = date(yr, mo, dy)
            except ValueError:
                cand_d = None
            tz_u = (tz_s or "").upper()
            # Inspect the gate headline BEFORE colon so analytical detail mentioning "纳指期货" never exempts a fake "盘前开启"!
            head_title = re.split(r"[：:]", rest, maxsplit=1)[0].strip()
            if cand_d is not None and not is_us_trading_day(cand_d) and tz_u in ("", "ET", "EST", "EDT"):
                claims_market_session = bool(_EQUITY_SESSION_WORD_RE.search(head_title))
                always_exempt = bool(_ALWAYS_EXEMPT_GATE_RE.search(head_title))
                hm_hour = int(hm_s.split(":")[0]) if hm_s else None
                # Valid reopen windows on non-trading days: Sun >=21:00 ET 23H night (ahead of Mon trading day) or Sun >=18:00 ET CME futures
                is_valid_sun_night = (
                    cand_d.weekday() == 6
                    and hm_hour is not None
                    and hm_hour >= 21
                    and is_us_trading_day(cand_d + timedelta(days=1))
                    and bool(re.search(r"夜盘|23H|23/5", head_title))
                )
                is_valid_sun_fut = (
                    cand_d.weekday() == 6
                    and hm_hour is not None
                    and hm_hour >= 18
                    and bool(re.search(r"期货|期指", head_title))
                    and not bool(re.search(r"盘前|常规盘", head_title))
                )
                if claims_market_session and not always_exempt and not is_valid_sun_night and not is_valid_sun_fut:
                    detail_m = re.search(r"[：:]\s*(.+)$", rest)
                    detail_suffix = f"：{detail_m.group(1).strip()}" if detail_m else ""
                    repaired_parts.append(f"{milestone['primary_gate_str']}{detail_suffix}")
                    changed = True
                    continue
        repaired_parts.append(part)
    return (sep.join(repaired_parts), True) if changed else (raw, False)


_UNVERIFIED_URL_PREFIX = "【原引用未匹配本轮采集，以下论述待核验；链接仅作查阅入口】"


_VETO_OFFENSIVE_PHRASE_RE = re.compile(
    r"防守位不破.{0,12}(?:维持进攻|进攻|看多|多头)|"
    r"不破.{0,10}维持进攻|"
    r"重点进攻盯盘|作为进攻(?:锚点|焦点|主攻)|"
    r"维持进攻(?:节奏|姿态)?|进攻盯盘|核心进攻盯盘",
    re.IGNORECASE,
)
_VETO_NEGATION_GUARD_RE = re.compile(r"非进攻|禁进攻|不做进攻|不作为进攻|仅作情绪风向标|风控回避")


def _audit_meta_veto_offensive_consistency(
    text: str,
    setups: list[Any],
    watch_gates: list[WatchGate],
    mainlines: list[MainlineItem],
) -> tuple[str, list[str]]:
    """Block portraying VETO_AVOID setups outside watch_gates as offensive watch anchors in meta narratives."""
    if not text or not text.strip() or not setups:
        return text, []

    watch_gate_syms = {
        str(getattr(g, "symbol", "") or "").strip().upper()
        for g in (watch_gates or [])
        if getattr(g, "symbol", None)
    }
    veto_syms: list[str] = []
    for s in setups:
        sym = str(getattr(s, "symbol", "") or "").strip().upper()
        if not sym or sym in watch_gate_syms:
            continue
        is_veto = (
            getattr(s, "category", None) == "avoid"
            or getattr(s, "execution_status", None) == "VETO_AVOID"
            or getattr(s, "conviction_tier", None) == "D"
        )
        if is_veto and sym not in veto_syms:
            veto_syms.append(sym)
    if not veto_syms:
        return text, []

    # Build canonical watch_gates / M1-M5 aligned offensive anchor summary
    aligned_bits: list[str] = []
    for ml in (mainlines or [])[:5]:
        anc = str(getattr(ml, "anchor_sym", "") or "").strip().upper()
        if not anc or anc in veto_syms:
            continue
        if watch_gate_syms and anc not in watch_gate_syms:
            continue
        if ml.flip is not None and ml.accel is not None:
            aligned_bits.append(f"{anc}(守${float(ml.flip):.2f}/破${float(ml.accel):.2f})")
        else:
            aligned_bits.append(anc)
        if len(aligned_bits) >= 2:
            break
    if not aligned_bits and watch_gate_syms:
        aligned_bits = sorted(watch_gate_syms)[:2]
    aligned_anchor_txt = " / ".join(aligned_bits) if aligned_bits else "M1–M5 有效主线锚点"

    # Split preserving delimiters so unaffected clauses stay verbatim
    clauses: list[tuple[str, str]] = []
    buf: list[str] = []
    for ch in text:
        if ch in "，,。；;！？!\n":
            clauses.append(("".join(buf), ch))
            buf = []
        else:
            buf.append(ch)
    if buf:
        clauses.append(("".join(buf), ""))

    rebuilt: list[str] = []
    hit_syms: list[str] = []
    changed = False
    for raw_clause, delim in clauses:
        clause = raw_clause.strip()
        if not clause or _VETO_NEGATION_GUARD_RE.search(clause) or not _VETO_OFFENSIVE_PHRASE_RE.search(clause):
            rebuilt.append(raw_clause + delim)
            continue
        matched_vetos = [
            sym
            for sym in veto_syms
            if _text_mentions_any_sym(clause, {sym})
        ]
        if not matched_vetos:
            rebuilt.append(raw_clause + delim)
            continue
        changed = True
        for sym in matched_vetos:
            if sym not in hit_syms:
                hit_syms.append(sym)
        veto_str = "/".join(matched_vetos)
        lead_ws = raw_clause[: len(raw_clause) - len(raw_clause.lstrip())]
        replacement = f"{veto_str} 处于风控回避状态仅作情绪风向标观察，进攻防守锚点对齐 {aligned_anchor_txt}"
        rebuilt.append(lead_ws + replacement + delim)

    return ("".join(rebuilt) if changed else text), hit_syms


def audit_and_repair_state(
    state: StateResponse,
    bundle: IngestionBundle,
    *,
    engine_mode: str = "gemini",
    model_used: str = "",
    prev_state: StateResponse | None = None,
) -> tuple[StateResponse, AuditReport]:
    """Run 6-dimension self-audit on StateResponse, auto-repairing recoverable defects."""
    checks: list[AuditCheck] = []
    repairs: list[str] = []
    warnings: list[str] = []

    current_source_index = _build_current_source_index(bundle)
    verified_urls = set(current_source_index.keys())
    prior_verified_urls: set[str] = set()
    prev_by_anchor: dict[str, MainlineItem] = {}
    if prev_state is not None:
        for pm in prev_state.mainlines:
            prev_by_anchor[pm.anchor_sym.upper()] = pm
            if _is_valid_http_url(pm.source_url) and not _is_generic_quote_url(pm.source_url):
                prior_verified_urls.add(pm.source_url)
            if pm.reasoning and pm.reasoning.evidence:
                for pev in pm.reasoning.evidence:
                    if _is_valid_http_url(pev.source_url) and not _is_generic_quote_url(pev.source_url):
                        prior_verified_urls.add(pev.source_url)
    accepted_urls = verified_urls | prior_verified_urls

    # --- Dimension 1: Data Freshness & Coverage ---
    live_total = bundle.market.live.count
    live_ok = sum(1 for q in bundle.market.live.quotes if q.price is not None)
    coverage_ratio = (live_ok / live_total) if live_total > 0 else 0.0
    pending_macro = sum(1 for m in state.macro if "DATA_PENDING" in m.state)
    dim1_ok = live_total >= 27 and coverage_ratio >= 0.80
    if not dim1_ok:
        warnings.append(f"行情覆盖偏低：{live_ok}/{live_total}")
    if pending_macro > 0:
        warnings.append(f"{pending_macro} 项宏观维度存在 DATA_PENDING")
    checks.append(
        AuditCheck(
            dim="数据新鲜度与覆盖",
            passed=dim1_ok,
            detail=f"行情 {live_ok}/{live_total} ({coverage_ratio:.0%})，SEC {len(bundle.primary.sec_filings)} 条，新闻 {bundle.news.response.count} 条",
        )
    )

    # --- Dimension 3 & 4 & 5 Repairs on Mainlines ---
    repaired_mainlines: list[MainlineItem] = []
    chain_repaired = False
    ruler_repaired = False
    url_repaired = False
    allowed_story_syms = _build_allowed_story_symbols(bundle)
    aud_pe_anomalies = collect_pe_jump_anomalies(bundle.market)

    for idx, m in enumerate(state.mainlines[:5], start=1):
        updates: dict[str, Any] = {}
        if m.id != f"M{idx}":
            updates["id"] = f"M{idx}"

        # Chain >= 3 steps
        steps = _split_chain_steps(m.chain)
        if len(steps) < 3:
            updates["chain"] = f"{m.title}催化 | 核心标的 {m.anchor_sym} 量价验证 | 跨资产风险偏好传导"
            chain_repaired = True
            repairs.append(f"M{idx}: 补全因果链至3步")

        # Normalize stocks separators, drop hallucinated/unverified/cross-domain tickers, and require >= 2 SYM:Name pairs
        cleaned_stocks, dropped_syms, stocks_changed = _sanitize_stocks_pairs(
            m.stocks,
            anchor_sym=m.anchor_sym,
            allowed_syms=allowed_story_syms,
            bundle=bundle,
            domain_exclude_syms=_mainline_domain_excluded_syms(m.anchor_sym, m.title),
        )
        if stocks_changed and cleaned_stocks != m.stocks:
            updates["stocks"] = cleaned_stocks
            chain_repaired = True
            if dropped_syms:
                repairs.append(f"M{idx}: 剔除未授权/幽灵标的 {', '.join(dropped_syms)}")
            else:
                repairs.append(f"M{idx}: 规范化并补齐 stocks 至少2组 SYM:Name")

        # Spark length == 11
        spark = m.spark
        if len(spark) != 11 or not all(math.isfinite(x) for x in spark):
            live_sp = bundle.market.symbol_sparks.get(m.anchor_sym)
            if live_sp and len(live_sp) == 11:
                updates["spark"] = [round(float(x), 2) for x in live_sp]
            else:
                updates["spark"] = [100.0] * 11
            chain_repaired = True
            repairs.append(f"M{idx}: 修正 spark 长度至11点")

        # Directional price ruler sanity against live quote (anchored / stale_unverified / historical_unverified / unverifiable)
        q = bundle.market.get_quote(m.anchor_sym)
        prev_m = prev_by_anchor.get(m.anchor_sym.upper())
        raw_accel = float(m.accel) if (m.accel is not None and math.isfinite(m.accel)) else None
        raw_flip = float(m.flip) if (m.flip is not None and math.isfinite(m.flip)) else None
        q_has_price = bool(q and q.price is not None and math.isfinite(q.price) and q.price > 0)
        q_is_fresh, _, q_fresh_reason = classify_quote_freshness(
            q,
            now_utc=bundle.market.fetched_at_utc,
            market_session=bundle.market.live.marketSession,
        )
        if q_has_price and q_is_fresh and q is not None:
            price = float(q.price)
            anchor_series = bundle.market.series_map.get(m.anchor_sym)
            anchor_prof = (
                compute_symbol_quant_profile(anchor_series, now_utc=bundle.market.fetched_at_utc)
                if anchor_series
                else None
            )
            rep_accel, rep_flip, was_repaired = resolve_tactical_ruler(
                price,
                raw_accel,
                raw_flip,
                r5=q.r5,
                series=anchor_series,
                quant_profile=anchor_prof,
            )
            if was_repaired and rep_accel is not None and rep_flip is not None:
                updates["accel"] = rep_accel
                updates["flip"] = rep_flip
                for txt_field in ("action", "chain", "watch_points", "plain", "summary"):
                    cur_txt = str(updates.get(txt_field, getattr(m, txt_field, "")) or "")
                    if cur_txt:
                        new_txt = sync_directional_ruler_text(cur_txt, raw_accel, raw_flip, rep_accel, rep_flip, quant_profile=anchor_prof)
                        if new_txt != cur_txt:
                            updates[txt_field] = new_txt
                if m.reasoning is not None:
                    rsn_upd: dict[str, str] = {}
                    for rf_name in ("hypothesis", "confirmation", "invalidation", "uncertainty"):
                        rv = getattr(m.reasoning, rf_name, "")
                        if isinstance(rv, str) and rv:
                            nv = sync_directional_ruler_text(rv, raw_accel, raw_flip, rep_accel, rep_flip, quant_profile=anchor_prof)
                            if nv != rv:
                                rsn_upd[rf_name] = nv
                    if rsn_upd:
                        updates["reasoning"] = m.reasoning.model_copy(update=rsn_upd)
                ruler_repaired = True
                repairs.append(
                    f"M{idx}({m.anchor_sym}): 纠偏战术标尺 ({raw_accel}/{raw_flip} -> {updates['accel']}/{updates['flip']} @现价 {price:.2f})"
                )
            updates["ruler_status"] = "anchored"
            updates["ruler_as_of"] = q.tsUtc
            updates["ruler_source"] = f"{q.source} 实测现价 {price:.2f}"
        elif q_has_price and not q_is_fresh and q is not None:
            # Stale quote: NEVER certify as anchored to live price (H3), and guard against split/cross-ticker scale mismatch
            price_stale = float(q.price)
            scale_lo, scale_hi = price_stale * 0.50, price_stale * 1.50
            if (
                raw_accel is not None
                and raw_flip is not None
                and raw_accel > 0
                and raw_flip > 0
                and raw_accel > raw_flip
                and scale_lo <= raw_flip < raw_accel <= scale_hi
            ):
                updates["accel"] = round(raw_accel, 2)
                updates["flip"] = round(raw_flip, 2)
                updates["ruler_status"] = "stale_unverified"
                updates["ruler_as_of"] = q.tsUtc
                updates["ruler_source"] = f"过时报价未核验（{q_fresh_reason}）"
            elif (
                prev_m is not None
                and prev_m.accel is not None
                and prev_m.flip is not None
                and prev_m.accel > 0
                and prev_m.flip > 0
                and prev_m.accel > prev_m.flip
                and scale_lo <= float(prev_m.flip) < float(prev_m.accel) <= scale_hi
            ):
                updates["accel"] = round(float(prev_m.accel), 2)
                updates["flip"] = round(float(prev_m.flip), 2)
                updates["ruler_status"] = "stale_unverified"
                updates["ruler_as_of"] = q.tsUtc
                updates["ruler_source"] = f"过时报价未核验（{q_fresh_reason}）"
            else:
                fb_a, fb_f = compute_atr_ruler(price_stale, atr14=None, r5=q.r5)
                if fb_a is not None and fb_f is not None:
                    rep_a_stale = round(float(fb_a), 2)
                    rep_f_stale = round(float(fb_f), 2)
                    updates["accel"] = rep_a_stale
                    updates["flip"] = rep_f_stale
                    updates["ruler_status"] = "stale_unverified"
                    updates["ruler_as_of"] = q.tsUtc
                    updates["ruler_source"] = f"过时报价未核验（{q_fresh_reason}）"
                    for txt_field in ("action", "chain", "watch_points", "plain", "summary"):
                        cur_txt = str(updates.get(txt_field, getattr(m, txt_field, "")) or "")
                        if cur_txt:
                            new_txt = sync_directional_ruler_text(cur_txt, raw_accel, raw_flip, rep_a_stale, rep_f_stale)
                            if new_txt != cur_txt:
                                updates[txt_field] = new_txt
                    ruler_repaired = True
                    repairs.append(
                        f"M{idx}({m.anchor_sym}): 过时报价标尺跨量级失真 ({raw_accel}/{raw_flip} -> {rep_a_stale}/{rep_f_stale} @过时价 {price_stale:.2f})"
                    )
                else:
                    updates["accel"] = None
                    updates["flip"] = None
                    updates["ruler_status"] = "unverifiable"
                    updates["ruler_as_of"] = None
                    updates["ruler_source"] = f"报价过时且无有效历史标尺（{q_fresh_reason}）"
                    ruler_repaired = True
            warnings.append(f"M{idx}({m.anchor_sym}): 报价已过时（{q_fresh_reason}），不得标为本轮实测现价")
        else:
            # Missing current live quote: NEVER fabricate 105/95 placeholders or claim anchored to current price.
            hist_accel: float | None = None
            hist_flip: float | None = None
            hist_as_of: str | None = None
            hist_source = ""
            if (
                prev_m is not None
                and prev_m.accel is not None
                and prev_m.flip is not None
                and prev_m.accel > 0
                and prev_m.flip > 0
                and prev_m.accel != prev_m.flip
            ):
                hist_accel = round(float(prev_m.accel), 2)
                hist_flip = round(float(prev_m.flip), 2)
                hist_as_of = prev_m.ruler_as_of or (prev_state.serverSyncedAt if prev_state else None) or prev_m.first_seen
                hist_source = prev_m.ruler_source or f"上期主线快照({prev_m.first_seen})"
            elif (
                raw_accel is not None
                and raw_flip is not None
                and raw_accel > 0
                and raw_flip > 0
                and raw_accel != raw_flip
            ):
                hist_accel = round(raw_accel, 2)
                hist_flip = round(raw_flip, 2)
                hist_as_of = m.ruler_as_of or m.first_seen
                hist_source = m.ruler_source or f"历史标尺({m.first_seen})"

            if hist_accel is not None and hist_flip is not None:
                updates["accel"] = hist_accel
                updates["flip"] = hist_flip
                updates["ruler_status"] = "historical_unverified"
                updates["ruler_as_of"] = hist_as_of
                updates["ruler_source"] = hist_source
                warnings.append(
                    f"M{idx}({m.anchor_sym}): 缺失本轮现价，沿用历史标尺 {hist_accel}/{hist_flip}"
                    f"（原始时间 {hist_as_of} / 来源 {hist_source}，未按本轮现价验证）"
                )
            else:
                updates["accel"] = None
                updates["flip"] = None
                updates["ruler_status"] = "unverifiable"
                updates["ruler_as_of"] = None
                updates["ruler_source"] = "本轮缺失现价且无有效历史标尺"
                ruler_repaired = True
                repairs.append(f"M{idx}({m.anchor_sym}): 缺失现价且无有效旧标尺，显式标为价位不可验证")
                warnings.append(f"M{idx}({m.anchor_sym}): 缺失本轮现价且无有效历史标尺，价位不可验证")

        # Source URL 3-tier verification (syntax valid -> source traceable -> claim support)
        was_unmatched = not _is_trusted_url(m.source_url, accepted_urls)
        if was_unmatched:
            updates["source_url"] = _fallback_url_for_anchor(m.anchor_sym, bundle)
            if not m.summary.startswith(_UNVERIFIED_URL_PREFIX):
                updates["summary"] = _UNVERIFIED_URL_PREFIX + m.summary
            url_repaired = True
            repairs.append(f"M{idx}: 替换非白名单/无效信源 URL")

        candidate_for_cite = m.model_copy(update=updates) if updates else m
        now_et_date = bundle.fetched_at_utc.astimezone(TZ_ET).date()
        citation_audit = _evaluate_mainline_citation(
            candidate_for_cite,
            current_source_index,
            prior_verified_urls,
            was_unmatched_before_repair=was_unmatched,
            now_et_date=now_et_date,
        )
        if candidate_for_cite.reasoning is not None and candidate_for_cite.reasoning.evidence:
            audited_ev = _audit_evidence_items(
                candidate_for_cite,
                current_source_index,
                prior_verified_urls,
                now_et_date=now_et_date,
            )
            updates["reasoning"] = candidate_for_cite.reasoning.model_copy(update={"evidence": audited_ev})
            can_promote_from_ev = citation_audit.claim_support in (
                "market_reference_only",
                "macro_inferred",
                "unverified_relevance",
            )
            if can_promote_from_ev:
                eligible_evs = [
                    ev
                    for ev in audited_ev
                    if ev.url_valid
                    and ev.source_traceable == "current_cycle"
                    and ev.claim_support == "company_catalyst_supported"
                    and ev.numeric_verified is not False
                    and ev.source_url in current_source_index
                ]
                # Prefer primary SEC filings (kind == "filing") over secondary media wires
                eligible_evs.sort(key=lambda ev: (0 if ev.kind == "filing" else 1))
                for best_ev in eligible_evs:
                    promoted_cand = candidate_for_cite.model_copy(update={"source_url": best_ev.source_url})
                    promoted_audit = _evaluate_mainline_citation(
                        promoted_cand,
                        current_source_index,
                        prior_verified_urls,
                        was_unmatched_before_repair=False,
                        now_et_date=now_et_date,
                    )
                    if (
                        promoted_audit.claim_support == "company_catalyst_supported"
                        and promoted_audit.numeric_verified is not False
                    ):
                        updates["source_url"] = best_ev.source_url
                        if was_unmatched and isinstance(updates.get("summary"), str) and updates["summary"].startswith(_UNVERIFIED_URL_PREFIX):
                            updates["summary"] = updates["summary"][len(_UNVERIFIED_URL_PREFIX):]
                        citation_audit = promoted_audit
                        repairs.append(
                            f"M{idx}: 联动晋升主线信源至本轮已核验催化证据 ({best_ev.matched_symbol or m.anchor_sym})"
                        )
                        break

        # If bullish mainline primary URL hit negative/debunking polarity and was NOT promoted to positive evidence,
        # fall back to the anchor's generic market quote page rather than keeping debunking news as primary proof.
        cur_src_url = updates.get("source_url", candidate_for_cite.source_url)
        cur_src_rec = current_source_index.get(cur_src_url)
        if (
            m.action_tone != "terra"
            and citation_audit.claim_support == "unverified_relevance"
            and cur_src_rec is not None
            and cur_src_rec.get("kind") in ("news", "edgar_stream")
            and is_negative_evidence_headline(cur_src_rec.get("title", ""))
        ):
            anchor_fb = (m.anchor_sym or "").strip().upper() or "SPY"
            quote_anchor_url = f"https://finance.yahoo.com/quote/{anchor_fb}"
            updates["source_url"] = quote_anchor_url
            citation_audit = _evaluate_mainline_citation(
                candidate_for_cite.model_copy(update={"source_url": quote_anchor_url}),
                current_source_index,
                prior_verified_urls,
                was_unmatched_before_repair=False,
                now_et_date=now_et_date,
            )
            repairs.append(f"M{idx}: 主线原信源标题命中辟谣/负向极性词且无正向替代催化，已回退至行情锚 {anchor_fb}")
        updates["citation_audit"] = citation_audit

        # Text hygiene
        for field_name, fallback_txt in (
            ("plain", f"{m.title}处于关键观察区间，以 {m.anchor_sym} 价位锚点验证方向。"),
            ("summary", f"围绕 {m.anchor_sym} 与关联板块跟踪资金流向及基本面催化。"),
            ("watch_points", f"重点观察 {m.anchor_sym} 加速位与证伪位得失及成交配合。"),
        ):
            val = updates.get(field_name, getattr(m, field_name))
            cleaned = _sanitize_text(val, fallback_txt)
            if cleaned != val:
                updates[field_name] = cleaned

        for f_name in ("status", "action", "plain", "summary", "watch_points", "chain"):
            val = updates.get(f_name, getattr(m, f_name, ""))
            if val:
                fixed = _sanitize_assumed_holding_phrasing(val)
                if fixed != val:
                    updates[f_name] = fixed
                    repairs.append(f"M{idx}.{f_name}: 将假定实盘持仓措辞修正为模型参考跟踪口径")

        for f_name in ("chain", "summary", "plain"):
            val = updates.get(f_name, getattr(m, f_name, ""))
            if val:
                fixed = sanitize_peer_median_misattribution(val)
                if fixed != val:
                    updates[f_name] = fixed
                    repairs.append(f"M{idx}.{f_name}: 规范化自身历史快照中位口径（禁止误称同业中位）")

        if bundle.market.live.marketSession == "INTRADAY":
            for f_name in ("chain", "watch_points"):
                val = updates.get(f_name, getattr(m, f_name, ""))
                if val:
                    fixed = _sanitize_intraday_phrasing(val)
                    if fixed != val:
                        updates[f_name] = fixed
                        repairs.append(f"M{idx}.{f_name}: 修正盘中时段仍残留的「今晚开盘/未开盘」措辞")

        fact_repairs = _audit_mainline_price_and_bbi_facts(m, bundle, updates, idx)
        if fact_repairs:
            repairs.extend(fact_repairs)

        if aud_pe_anomalies:
            ml_ctx_syms = {
                str(m.anchor_sym or "").strip().upper(),
                *_extract_syms_any_sep(updates.get("stocks", m.stocks)),
            }
            for f_name in ("chain", "plain", "summary", "status", "watch_points"):
                cur_val = str(updates.get(f_name, getattr(m, f_name, "")) or "")
                if not cur_val:
                    continue
                sanitized_val, hit_syms = sanitize_pe_jump_anomaly_text(
                    cur_val,
                    aud_pe_anomalies,
                    context_symbols=ml_ctx_syms,
                )
                if sanitized_val != cur_val:
                    updates[f_name] = sanitized_val
                    repairs.append(
                        f"M{idx}.{f_name}: 拦截远期PE单次异常跳变({','.join(hit_syms)})脏估值/深折表述，已替换为中性口径跳变待核提示"
                    )
            cur_reasoning = updates.get("reasoning", m.reasoning)
            if cur_reasoning is not None:
                r_upd: dict[str, Any] = {}
                r_hits: list[str] = []
                for rf in ("hypothesis", "confirmation", "invalidation", "uncertainty"):
                    r_val = getattr(cur_reasoning, rf, None)
                    if r_val:
                        r_clean, rh = sanitize_pe_jump_anomaly_text(
                            r_val,
                            aud_pe_anomalies,
                            context_symbols=ml_ctx_syms,
                        )
                        if r_clean != r_val:
                            r_upd[rf] = r_clean
                            r_hits.extend(rh)
                if cur_reasoning.evidence:
                    new_evs = []
                    ev_changed = False
                    for ev in cur_reasoning.evidence:
                        ev_upd: dict[str, Any] = {}
                        if ev.text:
                            ev_txt, eh = sanitize_pe_jump_anomaly_text(
                                ev.text,
                                aud_pe_anomalies,
                                context_symbols=ml_ctx_syms,
                            )
                            if ev_txt != ev.text:
                                ev_upd["text"] = ev_txt
                                r_hits.extend(eh)
                                ev_changed = True
                        if ev.inference_note:
                            ev_note, enh = sanitize_pe_jump_anomaly_text(
                                ev.inference_note,
                                aud_pe_anomalies,
                                context_symbols=ml_ctx_syms,
                            )
                            if ev_note != ev.inference_note:
                                ev_upd["inference_note"] = ev_note
                                r_hits.extend(enh)
                                ev_changed = True
                        new_evs.append(ev.model_copy(update=ev_upd) if ev_upd else ev)
                    if ev_changed:
                        r_upd["evidence"] = new_evs
                if r_upd:
                    updates["reasoning"] = cur_reasoning.model_copy(update=r_upd)
                    uniq_r_hits = sorted(set(r_hits))
                    repairs.append(
                        f"M{idx}.reasoning: 拦截远期PE单次异常跳变({','.join(uniq_r_hits)})脏估值/深折表述，已替换为中性口径跳变待核提示"
                    )

        repaired_mainlines.append(m.model_copy(update=updates) if updates else m)

    repaired_mainlines, leak_repairs = _scrub_cross_mainline_leaked_tickers(repaired_mainlines)
    if leak_repairs:
        repairs.extend(leak_repairs)

    # Keep non-locked tail mainlines (M4, M5) strictly descending after audit deductions/caps
    m4_m5_id_remap: dict[str, str] = {}
    if len(repaired_mainlines) >= 5 and int(repaired_mainlines[3].score) < int(repaired_mainlines[4].score):
        old_m4, old_m5 = repaired_mainlines[3], repaired_mainlines[4]
        repaired_mainlines[3] = old_m5.model_copy(update={"id": "M4"})
        repaired_mainlines[4] = old_m4.model_copy(update={"id": "M5"})
        m4_m5_id_remap = {"M4": "M5", "M5": "M4"}
        repairs.append(
            f"M4/M5分数顺序校准: 原M5({old_m5.anchor_sym} {old_m5.score}分)高于原M4({old_m4.anchor_sym} {old_m4.score}分)，已交换并同步重编ID与绑定映射"
        )

    # --- Candidate consistency, quote-binding & epistemic lint ---
    from src.research.analyst import reconcile_candidate_with_theme_comparison
    from src.research.rotation import ranked_baskets

    theme_rows_for_cand: list[Any] = (
        list(state.theme_comparison)
        if state.theme_comparison
        else ranked_baskets(bundle.market)
    )
    repaired_candidates: list[CandidateItem] = []
    quant_repaired = False
    cand_as_of_iso = bundle.fetched_at_utc.astimezone(TZ_ET).date().isoformat()
    for idx, c in enumerate(state.candidates[:6], start=1):
        updates: dict[str, Any] = {}
        if c.id != f"C{idx}":
            updates["id"] = f"C{idx}"
        if not c.stocks.strip() or ":" not in c.stocks:
            updates["stocks"] = "QQQ:纳指100 ETF, SPY:标普500 ETF"
            quant_repaired = True
            repairs.append(f"C{idx}: 补齐候选股票对")
        if not c.history_log.strip():
            updates["history_log"] = f"{c.first_seen} 纳入候补跟踪"
            quant_repaired = True
        if not math.isfinite(c.r5) or not math.isfinite(c.r20):
            updates["r5"] = 0.0
            updates["r20"] = 0.0
            quant_repaired = True
        # Ensure candidate as_of is explicitly populated with current batch quote date
        if not c.as_of:
            updates["as_of"] = cand_as_of_iso
        # Epistemic lint: strip unverified M&A deal-price certainty & unobservable capital-extraction claims
        plain_txt = str(c.plain or "")
        if re.search(r"产业资本给的报价|并购封顶价|确定收购对价", plain_txt):
            cleaned_plain = re.sub(r"产业资本给的报价", "盘后事件波动成交价（并购条款尚未敲定）", plain_txt)
            cleaned_plain = re.sub(r"并购封顶价", "事件博弈高点（未获协议对价确认）", cleaned_plain)
            cleaned_plain = re.sub(r"确定收购对价", "未证实传闻价格", cleaned_plain)
            updates["plain"] = cleaned_plain
            repairs.append(f"C{idx}.plain: 拦截未证实并购对价断言并降级为事件观察口径")
        elif re.search(r"从\s*[A-Za-z0-9\u4e00-\u9fa5]{1,12}\s*(?:[\d.]+倍)?\s*抽血(?:后)?\s*往", plain_txt):
            updates["plain"] = re.sub(
                r"资金从\s*([A-Za-z0-9\u4e00-\u9fa5]{1,12})\s*(?:[\d.]+倍)?\s*抽血(?:后)?\s*往\s*([A-Za-z0-9\u4e00-\u9fa5]{1,12})\s*挪",
                r"\1 回调期间 \2 相对抗跌",
                plain_txt,
            )
            repairs.append(f"C{idx}.plain: 将不可观测资金抽血断言改写为客观相对强弱")
        for f_name in ("plain", "rule"):
            c_val = str(updates.get(f_name, getattr(c, f_name, "")) or "")
            if c_val:
                c_fixed = _sanitize_assumed_holding_phrasing(c_val)
                if c_fixed != c_val:
                    updates[f_name] = c_fixed
                    repairs.append(f"C{idx}.{f_name}: 将假定实盘持仓措辞修正为模型参考跟踪口径")
        # Normalize candidate stocks separators & scrub hallucinated/unverified tickers before quote calibration
        cleaned_c_stocks, dropped_c_syms, c_stocks_changed = _sanitize_stocks_pairs(
            updates.get("stocks", c.stocks),
            anchor_sym=None,
            allowed_syms=allowed_story_syms,
            bundle=bundle,
        )
        if c_stocks_changed and cleaned_c_stocks != updates.get("stocks", c.stocks):
            updates["stocks"] = cleaned_c_stocks
            quant_repaired = True
            if dropped_c_syms:
                repairs.append(f"C{idx}: 剔除候选未授权/幽灵标的 {', '.join(dropped_c_syms)}")
            else:
                repairs.append(f"C{idx}: 规范化并补齐候选股票对")

        # Hard M&A buyout cap guard: buyout/merger-arb targets NEVER hold 'upgrade' or '事件主攻'
        cand_blob = f"{c.name} {updates.get('stocks', c.stocks)} {updates.get('plain', c.plain)}"
        if _MA_BUYOUT_CAND_RE.search(cand_blob):
            if c.tier == "upgrade" or re.search(r"晋升|主攻", str(c.tier_label or "")):
                updates["tier"] = "watch"
                updates["tier_label"] = "并购套利观察"
                updates["tone"] = "ochre"
                repairs.append(f"C{idx}({c.name[:16]}): 并购/洽购封顶标的禁止晋升主攻，已降级为并购套利观察(watch)")

        # Bind candidate quote consistency against latest bundle.market quote (both intraday regular & extended sessions)
        stocks_txt = str(updates.get("stocks") or c.stocks or "")
        is_intraday = bundle.market.live.marketSession == "INTRADAY"
        for sym_c in _extract_syms_any_sep(stocks_txt):
            q_live = bundle.market.get_quote(sym_c)
            if q_live is None:
                continue
            ref_px = (
                float(q_live.price)
                if (is_intraday and q_live.price is not None and q_live.price > 0)
                else (
                    float(q_live.ahPrice)
                    if (q_live.ahPrice is not None and q_live.ahPrice > 0)
                    else (float(q_live.price) if (q_live.price is not None and q_live.price > 0) else None)
                )
            )
            if ref_px is None or ref_px <= 0:
                continue
            m_px = re.search(rf"{re.escape(sym_c)}[^,]*?\$([0-9]+(?:\.[0-9]+)?)", stocks_txt)
            if m_px:
                claimed_px = float(m_px.group(1))
                if abs(claimed_px - ref_px) / max(ref_px, 0.01) > 0.025:
                    repairs.append(
                        f"C{idx}: 候选 {sym_c} 文案报价 ${claimed_px:.2f} 与最新实测报价 ${ref_px:.2f} 冲突，已校准"
                    )
                    stocks_txt = re.sub(
                        rf"({re.escape(sym_c)}[^,]*?\$)([0-9]+(?:\.[0-9]+)?)",
                        rf"\g<1>{ref_px:.2f}",
                        stocks_txt,
                        count=1,
                    )
                    updates["stocks"] = stocks_txt
        cand_for_link = c.model_copy(update=updates) if updates else c
        if m4_m5_id_remap and cand_for_link.linked_to:
            remapped_lt = re.sub(
                r"(?<![A-Za-z0-9_])(M[45])(?![A-Za-z0-9_])",
                lambda mo: m4_m5_id_remap.get(mo.group(1), mo.group(1)),
                str(cand_for_link.linked_to),
            )
            if remapped_lt != cand_for_link.linked_to:
                updates["linked_to"] = remapped_lt
                cand_for_link = c.model_copy(update=updates)
        fixed_linked_to, linked_changed = _sanitize_candidate_linked_to(
            cand_for_link,
            repaired_mainlines,
        )
        if linked_changed and fixed_linked_to != c.linked_to:
            updates["linked_to"] = fixed_linked_to
            repairs.append(f"C{idx}({c.name[:16]}): 纠正错挂关联主线 '{c.linked_to}' -> '{fixed_linked_to}'")
        cand_for_theme = c.model_copy(update=updates) if updates else c
        was_prev_upg: bool | None = None
        if prev_state is not None:
            from src.research.state_machine import _match_candidate

            matched_prev_cand = _match_candidate(cand_for_theme, list(prev_state.candidates or []))
            was_prev_upg = bool(matched_prev_cand is not None and matched_prev_cand.tier == "upgrade")
        theme_updates, theme_notes = reconcile_candidate_with_theme_comparison(
            cand_for_theme,
            theme_rows_for_cand,
            was_prev_upgrade=was_prev_upg,
        )
        if theme_updates:
            updates.update(theme_updates)
            quant_repaired = True
            for tn in theme_notes:
                repairs.append(f"C{idx}({c.name[:16]}): {tn}")
        eff_c_tier = str(updates.get("tier", c.tier))
        eff_c_label = str(updates.get("tier_label", c.tier_label) or "")
        safe_c_label = sanitize_candidate_tier_label(eff_c_label, c.name, eff_c_tier)
        if safe_c_label != eff_c_label:
            updates["tier_label"] = safe_c_label
            repairs.append(f"C{idx}({c.name[:16]}): 拦截复读板块名的 tier_label '{eff_c_label}' -> '{safe_c_label}'")
        repaired_candidates.append(c.model_copy(update=updates) if updates else c)

    # --- Macro URL & non-empty field check ---
    repaired_macro: list[MacroDimItem] = []
    proxy_by_id = {p.chain_id: p for p in bundle.primary.macro_proxies}
    for chain_id in _REQUIRED_MACRO_IDS:
        existing = next((x for x in state.macro if x.chain_id == chain_id), None)
        proxy = proxy_by_id.get(chain_id)
        item = existing or proxy
        if item is None:
            continue
        updates = {}
        if not _is_trusted_url(item.source_url, verified_urls):
            updates["source_url"] = (
                proxy.source_url if proxy and _is_valid_http_url(proxy.source_url) else "https://fred.stlouisfed.org/"
            )
            url_repaired = True
            repairs.append(f"macro.{chain_id}: 修正 source_url")
        for f_name in ("feature", "concern", "plain", "m1_label", "m1_val", "m1_date", "m1_sub", "m2_label", "m2_val", "m2_date", "m2_sub"):
            val = getattr(item, f_name, "")
            if not str(val).strip():
                fallback_val = getattr(proxy, f_name, "DATA_PENDING") if proxy else "DATA_PENDING"
                updates[f_name] = fallback_val or "DATA_PENDING"
        repaired_macro.append(item.model_copy(update=updates) if updates else item)

    # --- Calendar URL check (preserve unverified URLs with audit note; never force unrelated events to FOMC) ---
    repaired_calendar: list[CalendarEvent] = []
    for idx, ev in enumerate(state.calendar):
        ev_blob_low = f"{ev.title} {ev.desc}".lower()
        exact_agency_override = any(
            k in ev_blob_low for k in ("retail sales", "零售销售", "philly fed", "philadelphia fed", "费城联储")
        )
        matched_url, match_reason = _match_official_calendar_url(ev)
        if exact_agency_override and matched_url and ev.source_url.rstrip("/") != matched_url.rstrip("/"):
            repaired_calendar.append(
                ev.model_copy(
                    update={
                        "source_url": matched_url,
                        "url_audit_status": "matched_official",
                        "url_audit_note": f"校准为官方发布机构页面（{match_reason}）",
                    }
                )
            )
            url_repaired = True
            repairs.append(f"calendar[{idx}]: 按发布机构校准官方链接 ({match_reason})")
        elif _is_trusted_url(ev.source_url, verified_urls):
            repaired_calendar.append(
                ev.model_copy(
                    update={
                        "url_audit_status": "verified",
                        "url_audit_note": ev.url_audit_note or "白名单/本轮采集来源已核验",
                    }
                )
            )
        else:
            if matched_url:
                repaired_calendar.append(
                    ev.model_copy(
                        update={
                            "source_url": matched_url,
                            "url_audit_status": "matched_official",
                            "url_audit_note": f"原引用未在白名单核验，按事件类型{match_reason}",
                        }
                    )
                )
                url_repaired = True
                repairs.append(f"calendar[{idx}]: 按事件类型匹配官方日程 ({match_reason})")
            elif _is_valid_http_url(ev.source_url):
                repaired_calendar.append(
                    ev.model_copy(
                        update={
                            "url_audit_status": "unverified_preserved",
                            "url_audit_note": "来源未在白名单核验且无精确官方日程映射，保留原引用供人工复核",
                        }
                    )
                )
                warnings.append(f"calendar[{idx}]({ev.title[:16]}): 引用链接未在白名单核验，已保留原地址")
            else:
                repaired_calendar.append(
                    ev.model_copy(
                        update={
                            "source_url": "",
                            "url_audit_status": "invalid_cleared",
                            "url_audit_note": "原引用链接缺失或格式非法，已置空避免错配官方来源",
                        }
                    )
                )
                url_repaired = True
                repairs.append(f"calendar[{idx}]: 清理非法日历链接（未错配 FOMC）")
    if not repaired_calendar and bundle.primary.calendar_events:
        repaired_calendar = list(bundle.primary.calendar_events)

    # --- History lesson non-empty check ---
    repaired_history: list[HistoryEntry] = []
    for h in state.history[:20]:
        if not h.lesson.strip():
            repaired_history.append(
                h.model_copy(update={"lesson": "严格按时段防抖与量化证据推进主线复盘。"})
            )
        else:
            repaired_history.append(h)

    # --- Analytics matrix symmetry & length check ---
    analytics = state.analytics
    corr_ok = (
        len(analytics.corrLabels) == 6
        and len(analytics.corrMatrix) == 6
        and all(len(row) == 6 for row in analytics.corrMatrix)
        and all(abs(analytics.corrMatrix[i][i] - 1.0) <= 1e-3 for i in range(6))
        and all(abs(analytics.corrMatrix[i][j] - analytics.corrMatrix[j][i]) <= 1e-6 for i in range(6) for j in range(6))
        and analytics.corrMatrix == bundle.market.corr_matrix
    )
    if not corr_ok:
        analytics = AnalyticsData(
            sparkLabels=list(bundle.market.spark_labels),
            rotationAssets=list(bundle.market.rotation_assets),
            corrLabels=list(bundle.market.corr_labels or CORR_LABELS),
            corrMatrix=[list(r) for r in bundle.market.corr_matrix],
            corrSamples=[list(r) for r in bundle.market.corr_samples],
            linkageTrend=bundle.market.linkage_trend,
        )
        quant_repaired = True
        repairs.append("analytics: 从实测行情快照恢复 6x6 相关矩阵与轮动数据")
    elif not analytics.corrSamples and bundle.market.corr_samples:
        analytics = analytics.model_copy(
            update={"corrSamples": [list(r) for r in bundle.market.corr_samples]}
        )

    # Assemble repaired candidate state for final schema scan
    meta_updates: dict[str, Any] = {}
    for f_name, fallback_txt in (
        ("regime", "震荡分化"),
        ("stance", "谨慎观察，控制仓位"),
        ("vix_note", "关注 VIX 波动率变化"),
        ("tnx_note", "关注 10Y 美债收益率趋势"),
        ("btc_note", "关注比特币流动性风向"),
    ):
        val = getattr(state.meta, f_name, "")
        cleaned = _sanitize_text(val, fallback_txt)
        if cleaned != val:
            meta_updates[f_name] = cleaned

    for f_name in ("headline", "plain_guide", "market_brief", "stance"):
        val = meta_updates.get(f_name, getattr(state.meta, f_name, ""))
        if val:
            fixed = _sanitize_assumed_holding_phrasing(val)
            if fixed != val:
                meta_updates[f_name] = fixed
                repairs.append(f"meta.{f_name}: 将假定实盘持仓措辞修正为模型参考跟踪口径")

    if bundle.market.live.marketSession == "INTRADAY":
        for f_name in ("headline", "plain_guide", "next_gate", "market_brief"):
            val = meta_updates.get(f_name, getattr(state.meta, f_name, ""))
            if val:
                fixed = _sanitize_intraday_phrasing(val)
                if fixed != val:
                    meta_updates[f_name] = fixed
                    repairs.append(f"meta.{f_name}: 修正盘中时段仍残留的「今晚开盘/未开盘」措辞")

    # Always guard meta.next_gate against claiming equity open/pre-market on a weekend or NYSE holiday,
    # and chronologically sort out-of-order same-day ET timestamps (e.g. 09:30 ET -> 09:00 ET).
    cur_gate = meta_updates.get("next_gate", getattr(state.meta, "next_gate", ""))
    if cur_gate:
        fixed_gate, gate_changed = _sanitize_closed_day_next_gate(cur_gate, bundle.fetched_at_utc)
        if gate_changed:
            meta_updates["next_gate"] = fixed_gate
            repairs.append("meta.next_gate: 拦截休市日（周末/美股节假日）误标的盘前/开盘节点并校准为真实下个开市时间")
        sorted_gate, order_changed = _sort_same_day_next_gate_segments(meta_updates.get("next_gate", cur_gate))
        if order_changed:
            meta_updates["next_gate"] = sorted_gate
            repairs.append("meta.next_gate: 校准同日 ET 时间轴顺序（升序排列）")

    if is_us_weekend_closed(bundle.fetched_at_utc) or bundle.market.live.marketSession == "HOLIDAY":
        for f_name in ("headline", "plain_guide", "next_gate", "market_brief"):
            val = meta_updates.get(f_name, getattr(state.meta, f_name, ""))
            if val:
                fixed = _sanitize_weekend_phrasing(val)
                if fixed != val:
                    meta_updates[f_name] = fixed
                    repairs.append(f"meta.{f_name}: 修正周末/节假日休市期间仍残留的「今日开盘/今天要盯」措辞")

    # Scrub any leaked machine-only internal enum tokens from user-facing meta narratives (Cross-desk read-only contract)
    for f_name in ("plain_guide", "headline", "stance", "regime", "badge", "next_gate", "market_brief"):
        val = meta_updates.get(f_name, getattr(state.meta, f_name, ""))
        if val:
            scrubbed = _sanitize_internal_enums(val)
            if scrubbed != val:
                meta_updates[f_name] = scrubbed
                repairs.append(f"meta.{f_name}: 清洗泄露的内部机器枚举标记为中文展示口径")

    if aud_pe_anomalies:
        for f_name in ("headline", "plain_guide", "market_brief", "stance", "regime", "self_review"):
            val = str(meta_updates.get(f_name, getattr(state.meta, f_name, "")) or "")
            if not val:
                continue
            sanitized_meta, hit_syms = sanitize_pe_jump_anomaly_text(val, aud_pe_anomalies)
            if sanitized_meta != val:
                meta_updates[f_name] = sanitized_meta
                repairs.append(
                    f"meta.{f_name}: 拦截远期PE单次异常跳变({','.join(hit_syms)})脏估值/深折表述，已替换为中性口径跳变待核提示"
                )

    eff_updated_at = meta_updates.get("updated_at", state.meta.updated_at)
    if state.meta.updatedAt != eff_updated_at:
        meta_updates["updatedAt"] = eff_updated_at

    if ruler_repaired or state.meta.watch_gates:
        synced_gates: list[WatchGate] = []
        seen_gates: set[tuple[str, str]] = set()
        aud_sess = str(getattr(bundle.market.live, "marketSession", "") or "").strip().upper()
        for ml in repaired_mainlines[:5]:
            if ml.ruler_status != "anchored" or ml.flip is None or ml.accel is None:
                continue
            sym = (ml.anchor_sym or "").strip().upper()
            if not sym:
                continue
            q_g = bundle.market.get_quote(sym)
            px_g = resolve_effective_watch_gate_price(q_g, aud_sess, bundle.market.fetched_at_utc)
            if px_g is not None and not (0 < ml.flip <= px_g < ml.accel):
                continue
            if not (0 < ml.flip < ml.accel):
                continue
            if (sym, "hold_above") not in seen_gates:
                synced_gates.append(WatchGate(symbol=sym, op="hold_above", level=round(float(ml.flip), 4)))
                seen_gates.add((sym, "hold_above"))
            if (sym, "break_above") not in seen_gates:
                synced_gates.append(WatchGate(symbol=sym, op="break_above", level=round(float(ml.accel), 4)))
                seen_gates.add((sym, "break_above"))
            if len(synced_gates) >= 10:
                break
        if synced_gates != list(state.meta.watch_gates):
            meta_updates["watch_gates"] = synced_gates[:10]

    eff_watch_gates = list(meta_updates.get("watch_gates", state.meta.watch_gates))
    for f_name in ("plain_guide", "headline"):
        cur_txt = str(meta_updates.get(f_name, getattr(state.meta, f_name, "")) or "")
        if cur_txt and state.setups:
            fixed_txt, veto_hits = _audit_meta_veto_offensive_consistency(
                cur_txt,
                state.setups,
                eff_watch_gates,
                repaired_mainlines,
            )
            if fixed_txt != cur_txt:
                meta_updates[f_name] = fixed_txt
                repairs.append(
                    f"meta.{f_name}: 拦截首屏盯盘将 VETO_AVOID 标的({','.join(veto_hits)})描述为进攻锚点，已对齐 watch_gates"
                )

    combined_calendar = list(repaired_calendar) + [
        ev for ev in (bundle.primary.calendar_events or []) if ev not in repaired_calendar
    ]
    aud_blindbox_map = extract_earnings_blindbox_map(bundle.market, combined_calendar)
    aud_demoted_map = build_demoted_sector_symbol_map(
        repaired_candidates,
        getattr(bundle.market, "series_map", None) or {},
    )

    repaired_setups = []
    for st in state.setups:
        st_upd: dict[str, Any] = {}
        if m4_m5_id_remap:
            old_st_ml = str(getattr(st, "mainline", "") or "").strip().upper()
            if old_st_ml in m4_m5_id_remap:
                st_upd["mainline"] = m4_m5_id_remap[old_st_ml]
        val_note = str(getattr(st.valuation, "note", "") or "")
        is_own_hist = ("同一公司" in val_note) or ("历史快照中位数" in val_note) or ("自身" in val_note and "中位" in val_note)
        if is_own_hist:
            for sf in ("valuation_tag", "summary", "catalyst_note"):
                sval = str(getattr(st, sf, "") or "")
                if sval:
                    sfixed = sanitize_peer_median_misattribution(sval)
                    if sfixed != sval:
                        st_upd[sf] = sfixed
                        repairs.append(f"setup.{st.symbol}.{sf}: 规范化自身历史快照中位口径（禁止误称同业中位）")
        for sf in ("summary", "action_plan", "catalyst_note"):
            sval = str(st_upd.get(sf, getattr(st, sf, "")) or "")
            if sval:
                sfixed = _sanitize_assumed_holding_phrasing(sval)
                if sfixed != sval:
                    st_upd[sf] = sfixed
                    repairs.append(f"setup.{st.symbol}.{sf}: 将假定实盘持仓措辞修正为模型参考跟踪口径")

        # Deterministic T-0 / T-1 earnings blindbox safety net in auditor
        sym_u = str(st.symbol or "").strip().upper()
        eb_info = aud_blindbox_map.get(sym_u)
        if eb_info is not None and st.category != "avoid" and st.conviction_tier != "D":
            eb_win, eb_day, eb_sess = eb_info
            eb_changed = False
            cur_score = st_upd.get("conviction_score", st.conviction_score)
            if cur_score is not None and int(cur_score) > 58:
                st_upd["conviction_score"] = 58
                eb_changed = True
            cur_tier = st_upd.get("conviction_tier", st.conviction_tier)
            if cur_tier in ("A", "B"):
                st_upd["conviction_tier"] = "C"
                st_upd["conviction_label"] = "C级 · 等待确认信号"
                eb_changed = True
            cur_pos = float(st_upd.get("position_pct", st.position_pct) or 0.0)
            if cur_pos > 0.0:
                st_upd["position_pct"] = 0.0
                st_upd["position_label"] = "0% 财报盲盒禁开新仓"
                st_upd["position_tone"] = "ochre"
                eb_changed = True
            if st.risk_guide is not None and st.risk_guide.eligible:
                st_upd["risk_guide"] = st.risk_guide.model_copy(
                    update={
                        "eligible": False,
                        "risk_cap_notional_pct": 0.0,
                        "allocated_notional_pct": 0.0,
                        "suggested_notional_pct": 0.0,
                        "implied_risk_pct": 0.0,
                    }
                )
                eb_changed = True
            cur_caps = list(st_upd.get("cap_reasons", st.cap_reasons) or [])
            if EARNINGS_BLINDBOX_CAP_REASON not in cur_caps:
                cur_caps.append(EARNINGS_BLINDBOX_CAP_REASON)
                st_upd["cap_reasons"] = cur_caps
                if st.pillars is not None:
                    st_upd["pillars"] = st.pillars.model_copy(update={"cap_reasons": list(cur_caps)})
                eb_changed = True
            for sf in ("summary", "action_plan", "catalyst_note"):
                sval = str(st_upd.get(sf, getattr(st, sf, "")) or "")
                sfixed = sanitize_earnings_blindbox_copy(sval, window_tag=eb_win, earnings_day=eb_day, session_str=eb_sess)
                if sfixed != sval:
                    st_upd[sf] = sfixed
                    eb_changed = True
            if eb_changed:
                repairs.append(f"setup.{sym_u}: 审计兜底触发 {eb_win} 财报盲盒风控门控(≤58/0%仓位/清洗赌财报文案)")

        # Deterministic demoted-sector peer conflict safety net in auditor (standalone UNBOUND symbols only;
        # active M1-M5 BOUND mainline stocks are deterministically exempted from cross-pool candidate demote cap).
        if (
            not is_bound_mainline_setup(st.mainline, st.mainline_binding_status)
            and sym_u in aud_demoted_map
            and st.category != "avoid"
            and st.conviction_tier != "D"
        ):
            exempt_txt = f"{st_upd.get('catalyst_note', st.catalyst_note)} {st_upd.get('summary', st.summary)}"
            if not has_independent_catalyst_exemption(exempt_txt, in_earnings_blindbox=(eb_info is not None)):
                dem_changed = False
                cur_exec = st_upd.get("execution_status", st.execution_status)
                if cur_exec == "IN_ENTRY_ZONE":
                    st_upd["execution_status"] = "ABOVE_ENTRY_ZONE_WAIT"
                    dem_changed = True
                cur_score = st_upd.get("conviction_score", st.conviction_score)
                if cur_score is not None and int(cur_score) > 65:
                    st_upd["conviction_score"] = 65
                    if st_upd.get("conviction_tier", st.conviction_tier) == "A":
                        st_upd["conviction_tier"] = "B"
                        st_upd["conviction_label"] = "B级 · 右侧试错观察"
                    dem_changed = True
                cur_caps = list(st_upd.get("cap_reasons", st.cap_reasons) or [])
                if DEMOTE_SECTOR_CAP_REASON not in cur_caps:
                    cur_caps.append(DEMOTE_SECTOR_CAP_REASON)
                    st_upd["cap_reasons"] = cur_caps
                    if st.pillars is not None:
                        st_upd["pillars"] = st.pillars.model_copy(update={"cap_reasons": list(cur_caps)})
                    dem_changed = True
                if dem_changed:
                    repairs.append(f"setup.{sym_u}: 所属板块({aud_demoted_map[sym_u]})列降级席，审计兜底防补跌封顶(≤65)")

        repaired_setups.append(st.model_copy(update=st_upd) if st_upd else st)

    auditor_mutated_alloc_buckets = len(repaired_setups) == len(state.setups) and any(
        int(round(float(orig.position_pct or 0.0))) != int(round(float(rep.position_pct or 0.0)))
        or str(orig.mainline or "").strip().upper() != str(rep.mainline or "").strip().upper()
        for orig, rep in zip(state.setups, repaired_setups)
    )
    if auditor_mutated_alloc_buckets:
        cur_stance_txt = str(meta_updates.get("stance", state.meta.stance) or "")
        ok_pre, _ = audit_stance_allocation_conservation(cur_stance_txt, repaired_setups)
        if not ok_pre:
            meta_updates["stance"] = _resync_stance_after_auditor_setup_repair(repaired_setups)
            repairs.append("meta.stance: 审计风控改写个股仓位后自动重同步主线/独立仓位守恒汇总")

    repaired_state = state.model_copy(
        update={
            "meta": state.meta.model_copy(update=meta_updates) if meta_updates else state.meta,
            "mainlines": repaired_mainlines,
            "candidates": repaired_candidates,
            "macro": repaired_macro,
            "calendar": repaired_calendar,
            "history": repaired_history,
            "analytics": analytics,
            "setups": repaired_setups,
        }
    )

    # --- Dimension 2: Schema Cleanliness & Forbidden Tokens ---
    dumped = repaired_state.model_dump(mode="json")
    forbidden = _scan_forbidden_tokens(dumped)
    for meta_field in ("plain_guide", "headline", "stance", "regime"):
        leaked_enums = _INTERNAL_ENUM_RE.findall(str(dumped.get("meta", {}).get(meta_field) or ""))
        if leaked_enums:
            forbidden.append(f"$.meta.{meta_field}: leaked internal enum {leaked_enums[0]}")
    counts_ok = (
        len(repaired_state.mainlines) == 5
        and len(repaired_state.candidates) == 6
        and len(repaired_state.linkage) == 4
        and len(repaired_state.macro) == 5
        and len(repaired_state.calendar) >= 1
        and 1 <= len(repaired_state.history) <= 20
    )
    dim2_ok = counts_ok and not forbidden
    if forbidden:
        warnings.extend(forbidden[:3])
    checks.append(
        AuditCheck(
            dim="Schema 洁净与禁词",
            passed=dim2_ok,
            detail="结构数量合规、无 Date()/NaN/Inf 残留" if dim2_ok else f"结构数量合规={counts_ok}; 内容异常: {', '.join(forbidden[:2])}",
        )
    )

    # --- Dimension 3: Causal Chain & Ticker Pairs (including allowlist purity check) ---
    dim3_ok = all(
        len([p for p in _CHAIN_SPLIT_RE.split(m.chain) if p.strip()]) >= 3
        and len([p for p in m.stocks.split(",") if ":" in p]) >= 2
        and all(sym in allowed_story_syms for sym in _extract_syms_any_sep(m.stocks))
        and len(m.spark) == 11
        for m in repaired_state.mainlines
    )
    checks.append(
        AuditCheck(
            dim="因果链与标的完整",
            passed=dim3_ok,
            detail="5条主线均具 >=3步因果链、>=2组合法标的与11点曲线" if dim3_ok else "存在主线链条、未授权标的或曲线不完整",
            repaired=chain_repaired,
        )
    )

    # --- Dimension 4: Price Ruler Sanity (strict live-price & freshness anchoring gate) ---
    total_mls = len(repaired_state.mainlines)
    anchored_cnt = 0
    stale_cnt = 0
    historical_cnt = 0
    unverifiable_cnt = 0
    for m in repaired_state.mainlines:
        q_chk = bundle.market.get_quote(m.anchor_sym)
        q_fresh, _, _ = classify_quote_freshness(
            q_chk,
            now_utc=bundle.market.fetched_at_utc,
            market_session=bundle.market.live.marketSession,
        )
        if (
            q_fresh
            and m.ruler_status == "anchored"
            and m.accel is not None
            and m.flip is not None
            and m.accel > 0
            and m.flip > 0
            and m.accel != m.flip
        ):
            anchored_cnt += 1
        elif m.ruler_status == "stale_unverified":
            stale_cnt += 1
        elif m.ruler_status == "historical_unverified" and m.accel is not None and m.flip is not None:
            historical_cnt += 1
        else:
            unverifiable_cnt += 1

    dim4_ok = total_mls > 0 and anchored_cnt == total_mls
    dim4_detail = (
        f"全部 {anchored_cnt}/{total_mls} 条主线 accel/flip 锚定本轮实测现价且非零分离"
        if dim4_ok
        else (
            f"仅 {anchored_cnt}/{total_mls} 条锚定本轮实测现价"
            f"（过时报价未核验 {stale_cnt} 条、历史标尺未按本轮现价验证 {historical_cnt} 条、缺报价不可验证 {unverifiable_cnt} 条）"
        )
    )
    checks.append(
        AuditCheck(
            dim="方向性价位标尺",
            passed=dim4_ok,
            detail=dim4_detail,
            repaired=ruler_repaired,
        )
    )

    # --- Dimension 5: Three-Tier Citation Grounding (syntax / traceability / claim support) ---
    cal_cleared_cnt = sum(
        1 for c in repaired_state.calendar if c.url_audit_status == "invalid_cleared"
    )
    all_urls_valid = (
        all(_is_valid_http_url(m.source_url) for m in repaired_state.mainlines)
        and all(_is_valid_http_url(m.source_url) for m in repaired_state.macro)
        and all(
            _is_valid_http_url(c.source_url) or c.url_audit_status == "invalid_cleared"
            for c in repaired_state.calendar
        )
    )
    trace_current = sum(
        1 for m in repaired_state.mainlines
        if m.citation_audit and m.citation_audit.source_traceability == "current_cycle_verified"
    )
    trace_prior = sum(
        1 for m in repaired_state.mainlines
        if m.citation_audit and m.citation_audit.source_traceability == "prior_cycle_carried"
    )
    trace_generic = sum(
        1 for m in repaired_state.mainlines
        if m.citation_audit and m.citation_audit.source_traceability == "generic_quote_page"
    )
    claim_direct = sum(
        1 for m in repaired_state.mainlines
        if m.citation_audit and m.citation_audit.claim_support == "company_catalyst_supported"
    )
    claim_macro = sum(
        1 for m in repaired_state.mainlines
        if m.citation_audit and m.citation_audit.claim_support == "macro_inferred"
    )
    claim_unverified = total_mls - claim_direct - claim_macro
    checks.append(
        AuditCheck(
            dim="来源地址与证据分级检查",
            passed=all_urls_valid,
            detail=(
                f"链接语法合法{'（含日历非法链接置空 ' + str(cal_cleared_cnt) + ' 条）' if cal_cleared_cnt else ''} · 本轮可追溯 {trace_current}/{total_mls}"
                f"（上轮延续 {trace_prior}、通用行情页 {trace_generic}）"
                f" · 正文支持论点 {claim_direct}、宏观推断 {claim_macro}、行情/待核验 {claim_unverified}"
                if all_urls_valid
                else "存在非法信源 URL"
            ),
            repaired=url_repaired,
        )
    )

    # --- Dimension 6: Quantitative Consistency & Stance Allocation Conservation ---
    stance_alloc_ok, stance_alloc_errs = audit_stance_allocation_conservation(
        repaired_state.meta.stance,
        repaired_state.setups,
    )
    if not stance_alloc_ok:
        warnings.extend(stance_alloc_errs[:3])
    scissor_series_count = len(repaired_state.analytics.linkageTrend.series)
    if scissor_series_count < 4:
        warnings.append(f"30D 剪刀差有效序列仅 {scissor_series_count} 条（部分标的缺共同起始价已诚实跳过）")
    dim6_ok = (
        len(repaired_state.analytics.sparkLabels) == 11
        and len(repaired_state.analytics.corrLabels) == 6
        and len(repaired_state.analytics.corrMatrix) == 6
        and len(repaired_state.analytics.rotationAssets) >= 5
        and len(repaired_state.analytics.linkageTrend.labels) >= 5
        and scissor_series_count >= 2
        and stance_alloc_ok
    )
    dim6_detail = (
        "6x6 相关性、30D 剪刀差、轮动指标与主线仓位守恒均对齐"
        if dim6_ok
        else (
            "; ".join(stance_alloc_errs[:2])
            if not stance_alloc_ok
            else "量化分析块不完整"
        )
    )
    checks.append(
        AuditCheck(
            dim="定量一致性与防幻觉",
            passed=dim6_ok,
            detail=dim6_detail,
            repaired=quant_repaired,
        )
    )

    # Deterministic quant-guardrails (correlation cluster overlap, volume-price conflict, high vol)
    quant_alerts = evaluate_quant_guard(
        repaired_state,
        bundle.market,
        fred_metrics=bundle.primary.fred_metrics,
    )
    for alert in quant_alerts:
        if alert.severity in ("warn", "high"):
            warnings.append(f"{alert.title}：{alert.detail}")

    # Separate structural self-audit pass from causal-evidence grounding; flag unverified strong causal verbs in headline.
    headline_now = repaired_state.meta.headline
    causal_headline_repaired = False
    if claim_direct == 0 and headline_now:
        softened, changed = _soften_unsupported_causal_headline(headline_now)
        if changed:
            repaired_state = repaired_state.model_copy(
                update={"meta": repaired_state.meta.model_copy(update={"headline": softened})}
            )
            causal_headline_repaired = True
            repairs.append("meta.headline: 缺少直接正文因果证据，将强归因动词柔化为同期联动并标注因果待证")
            warnings.append("meta.headline 含强因果措辞但本轮无直接正文证据支持，已标注跨市场因果待证")

    passed_count = sum(1 for c in checks if c.passed)
    overall_ok = passed_count == len(checks)
    mode_tag = f"{engine_mode} ({model_used})" if engine_mode in ("gemini", "deepseek") else "定量降级引擎"
    repair_note = f"自动修复 {len(repairs)} 项" if repairs else "未触发自动修复（不代表事实已逐项核验）"
    guard_note = f" | 量化风控提示 {len(quant_alerts)} 条" if quant_alerts else ""
    causal_badge = (
        f"因果证据: 实证{claim_direct}/{total_mls}·推断{claim_macro}·待证{claim_unverified}"
        + ("(标题已柔化)" if causal_headline_repaired else "")
    )
    failed_dims = [f"{c.dim}({c.detail})" for c in checks if not c.passed]
    failed_note = f" | 未过维度: {'; '.join(failed_dims)}" if failed_dims else ""
    summary_text = (
        f"6维自审 {passed_count}/6 通过(仅结构合规) | {causal_badge} | 引擎: {mode_tag} | "
        f"行情 {live_ok}/{live_total} | SEC {len(bundle.primary.sec_filings)} | "
        f"新闻 {bundle.news.response.count} | {repair_note}{guard_note}{failed_note}"
    )

    final_state = StateResponse.model_validate(
        repaired_state.model_copy(
            update={
                "meta": repaired_state.meta.model_copy(
                    update={"self_review": summary_text}
                ),
                "quant_alerts": quant_alerts,
            }
        ).model_dump(mode="json")
    )

    report = AuditReport(
        passed=overall_ok,
        checks=checks,
        repairs=repairs,
        warnings=warnings,
        summary=summary_text,
    )
    return final_state, report
