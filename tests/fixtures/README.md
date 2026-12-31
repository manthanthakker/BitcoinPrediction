# Synthetic compatibility fixtures

All prices, observations and corporate actions here are hand-created synthetic
test data. They do not represent any real security, provider feed or vendor
license. No API key, paid source, live download or GPU is necessary.

- `synthetic_crypto_daily.csv`: 85 consecutive UTC-midnight labels, including
  weekends and February 29, 2024. At zero-based row i, Close = 100 + i,
  Open = Close - 1, High = Close + 2, Low = Close - 2, Volume = 1000 + i.
  It is a complete input for the current BTC CLI. For the last 20 one-day
  persistence forecasts, MAE and RMSE are exactly 1 and directional accuracy
  is 0. The final close is 184; the forecast for March 26 has a calibration
  radius of 1 (bounds 183–185). These golden values were derived from the
  fixture definition, independent of the forecast code.
- `synthetic_equity_calendar.csv`: a *synthetic* exchange's expected sessions
  with actual open and close timestamps explicitly supplied. Weekend dates
  and January 15 are designated non-sessions in this fixture. January 17 is
  an expected session, so a missing observation on that date is a data gap
  rather than a calendar closure. This is not an authoritative market calendar.
- `synthetic_equity_bars.csv`: raw unadjusted equity bars for that exchange.
  January 17 is deliberately absent; January 22 has a deliberately missing
  volume. AvailableAtUTC is one minute after each session's close. A split
  changes the scale of raw prices on January 18.
- `synthetic_equity_actions.csv`: a two-for-one split and a one-unit cash
  dividend per post-split share, with explicit availability timestamps.
  These are fixture events for later engineering of action-aware accounting;
  no such support is asserted in the current BTC-only production code.

The equity data intentionally exercises calendar/observation distinctions,
missing fields and the need to account for actions. Do not fill gaps or
interpret raw price changes as total returns. The current BTC validator
requires contiguous UTC daily bars and correctly rejects the equity bars.

The migration guardrail is `python -m unittest tests.integration.test_legacy_compatibility -v`.
The fixture directory is intentionally not a Python package because
`tests/fixtures.py` already exports a legacy fixture generator.
