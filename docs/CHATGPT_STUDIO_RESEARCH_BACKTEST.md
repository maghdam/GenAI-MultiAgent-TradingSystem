# Strategy Studio — offline historical research backtest

## Use case

Run one saved, independently reviewed Python strategy against a local historical OHLC CSV and return the existing Studio engine's metrics. No broker connection, network data fetch, lifecycle evidence, saved strategy modification, optimization or trade is requested by this command.

The input must be a trusted local CSV of 200–5,000 **completed** historical bars (up to 2 MB), with this exact header, optionally followed by `volume`:

```csv
time,open,high,low,close,volume
2026-01-05T09:00:00+00:00,100,102,99,101,10
2026-01-05T09:05:00+00:00,101,103,100,102,12
```

The two illustrative rows are not sufficient to run a backtest. Use real exported historical data, sorted by timestamp with explicit UTC or timezone offsets, no duplicate rows, and valid OHLC prices. Do not substitute invented market data for real market research. The symbol/timeframe and the origin/completeness of the file are supplied by the operator, not independently attested. Gaps are reported rather than filled. Never include broker credentials in the file.

## Run from the repository root in the independent operator console

First review the saved strategy source in `backend/strategies_generated` and the data file. For example:

```powershell
conda activate tradeagent-v2
python -m scripts.studio_research_backtest --strategy us30_research_v1 --symbol US30 --timeframe M5 --candles-file "C:\path\us30_m5.csv" --validation-kind development_backtest --fee-bps 1 --slippage-bps 1 --spread-bps 2 --position-size-pct 10
```

Example assumptions are illustrative, **not** verified broker costs or recommended position sizes. Supply realistic values for the instrument. The named strategy and CSV must exist; these are not bundled fixtures.

Inspect the displayed source/data SHA256, symbol, timeframe, bar count, costs and window, then type the exact prompted `BACKTEST <strategy>` to authorize a single historical simulation. No noninteractive approval flag is provided. Only the reviewed in-memory snapshots are passed to the engine; the source is not executed in the CLI process. The existing AST policy and resource-bounded subprocess are reused, not a hardened OS security sandbox; only run trusted, independently reviewed code.

The final JSON line contains strategy and market-data hashes, provenance limitations, and engine metrics: total return, number of trades, win rate, max drawdown, Sharpe, cost assumptions, gap diagnostics and actual selected timestamps. Copy that line to ChatGPT or Codex to analyze the results. No MCP tool is added.

## Development versus holdout

The existing engine uses the first chronological 70% for `development_backtest` and final 30% for `out_of_sample`. Use the identical data snapshot and avoid tuning on holdout results. This command does not attest independence or detect look-ahead in strategy code; no automatic optimization, walk-forward, robustness or eligibility claim follows. Results are intentionally non-persistent and do not advance Strategy Studio lifecycle or grant paper/live authorization.

## Acceptance

Focused Windows tests:

```powershell
python -m pytest backend/tests/test_studio_research_backtest.py backend/tests/test_draft_backtest_correctness.py backend/tests/test_backtest_realism.py backend/tests/test_validation_methodology.py -q
```

The tests use synthetic temporary input and isolated DB state, not actual broker data or an operator's strategy. CI runs the full existing suite and frontend build. A real historical demonstration is a separate operator action; the native MCP proposal authentication limitation remains unchanged.
