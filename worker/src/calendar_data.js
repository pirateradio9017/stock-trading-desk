// Auto-generated from src/us_market_calendar.json by scripts/deploy_worker.py
const US_MARKET_CALENDAR = {
  "schema_version": 1,
  "exchange": "NYSE",
  "timezone": "America/New_York",
  "verified_range": {
    "start": "2026-01-01",
    "end": "2028-12-31"
  },
  "regular_close_et": "16:00",
  "early_close_et": "13:00",
  "out_of_range_policy": "regular_close_fallback_unverified",
  "source_url": "https://www.nyse.com/trade/hours-calendars",
  "extra_holidays": {},
  "early_close_dates": [
    "2026-11-27",
    "2026-12-24",
    "2027-11-26",
    "2028-07-03",
    "2028-11-24"
  ]
};
export default US_MARKET_CALENDAR;
