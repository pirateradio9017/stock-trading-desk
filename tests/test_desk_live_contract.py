"""Exercise the shipped frontend predicates, including the Array.filter calling convention."""
from pathlib import Path
import subprocess
from datetime import datetime, timezone, timedelta
from types import SimpleNamespace

from src.research.auditor import resolve_effective_watch_gate_price


def test_entry_zone_and_stop_boundaries():
    html = Path(__file__).resolve().parents[1] / "frontend/index.html"
    js = r"""
const fs=require('fs'), vm=require('vm'), assert=require('assert/strict');
const html=fs.readFileSync(process.argv[1],'utf8');
const ctx=vm.createContext({STORE:{live:{marketSession:'INTRADAY'}}});
const code=['numOrNull','effectiveQuoteDisplay','watchGatePrice','isSetupCashPark','parseSetupEntryZoneBounds',
  'resolveEffectiveSetupExecStatus','isSetupActionable'].map(name =>
  html.match(new RegExp('function '+name+'\\([^]*?\\n      }'))[0]).join('\n');
vm.runInContext(code,ctx);
const row={symbol:'TEST',category:'leader',conviction_tier:'A',position_pct:5,
  entry_zone:'$613.71–$626.89',invalidation_price:606.83,execution_status:'IN_ENTRY_ZONE'};
for(const [price,expected] of [[605,false],[606.83,false],[611,false],[613.70,false],
  [613.71,true],[626,true],[626.89,true],[626.90,false]]){
  ctx.quoteMap=()=>({TEST:{price}});
  assert.equal([row,row].filter(ctx.isSetupActionable).length,expected?2:0,String(price));
}
ctx.quoteMap=()=>({TEST:{price:626,isStale:true}});
assert.equal(ctx.isSetupActionable(row),false);
ctx.quoteMap=()=>({});
for(const status of ['BELOW_BUY_ZONE_ABOVE_STOP','UNKNOWN','']) {
  assert.equal(ctx.isSetupActionable({...row,execution_status:status,entry_zone:''}),false);
}
"""
    subprocess.run(["node", "-e", js, str(html)], check=True, timeout=15)


def test_producer_ignores_invalid_extended_quotes():
    now = datetime(2026, 12, 29, 22, 0, tzinfo=timezone.utc)
    q = SimpleNamespace(price=99.5, ahSession="AFTER_HOURS", ahPrice=102,
                        ahTsUtc=now.isoformat(), isStale=False)
    assert resolve_effective_watch_gate_price(q, "AFTER_HOURS", now) == 102
    q.isStale = True
    assert resolve_effective_watch_gate_price(q, "AFTER_HOURS", now) is None
    q.isStale = False
    q.ahTsUtc = (now - timedelta(seconds=19)).isoformat()
    assert resolve_effective_watch_gate_price(q, "AFTER_HOURS", now) is None
