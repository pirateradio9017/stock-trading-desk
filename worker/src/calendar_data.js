// Auto-generated from src/us_market_calendar.json by scripts/deploy_worker.py
const US_MARKET_CALENDAR = {
  "schema_version": 2,
  "exchange": "NYSE/Nasdaq",
  "timezone": "America/New_York",
  "verified_range": {
    "start": "2026-01-01",
    "end": "2028-12-31"
  },
  "regular_close_et": "16:00",
  "early_close_et": "13:00",
  "night_session_23h": {
    "effective_start_et": "2026-12-06T21:00:00",
    "start_et": "21:00",
    "end_et": "04:00",
    "daily_pause_et": [
      "20:00",
      "21:00"
    ],
    "transition_pause_et": [
      "03:55",
      "04:00"
    ],
    "source_url": "https://www.nasdaq.com/solutions/23-5-trading"
  },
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
