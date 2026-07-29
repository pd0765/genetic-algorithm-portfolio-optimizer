# Point-in-Time Dow 30 Constituents

Place annual snapshot files here named `YYYY.csv`, one ticker per row, no header.

Example — `2004.csv`:
```
MMM
AXP
BA
CAT
...
```

The backtest uses the most recent snapshot on or before each rebalance date.
Sources: Wikipedia Dow Jones Industrial Average history, or a financial data provider.
