import pandas as pd

CONSTITUENTS = r"C:\CAPM_BL\SP500 constituent files.csv"
RETURNS      = r"C:\CAPM_BL\monthly total returns.csv"
OUTPUT       = r"C:\Users\Dominic\Desktop\genetic_algorithm_weight_optimizer\data\raw\sp500_estimation_windows.csv"

# --- Load constituents (monthly snapshots, Jan 2001 – Jun 2022) ---
print("Loading S&P 500 constituents...")
constituents = pd.read_csv(
    CONSTITUENTS,
    usecols=["CURRENT DATE", "LATEST CUSIP", "BBG"],
    dtype={"CURRENT DATE": str}
)
constituents["date"] = pd.to_datetime(constituents["CURRENT DATE"], format="%Y%m%d")
constituents = constituents.rename(columns={"LATEST CUSIP": "latest_cusip", "BBG": "bbg"})
snapshot_dates = sorted(constituents["date"].unique())

# --- Load returns ---
print("Loading returns...")
returns = pd.read_csv(
    RETURNS,
    usecols=["LATEST CUSIP", "CURRENT DATE", "MONTHLY TOTAL RETURN"],
    dtype={"CURRENT DATE": str}
)
returns["CURRENT DATE"] = pd.to_datetime(returns["CURRENT DATE"], format="%Y%m%d")

# --- Quarterly rebalance dates: Jan 2004 through Apr 2022 ---
rebalance_dates = pd.date_range("2004-01-01", "2022-04-01", freq="QS")

def get_universe(rb_date):
    eligible = [d for d in snapshot_dates if d <= rb_date]
    return constituents[constituents["date"] == max(eligible)][["latest_cusip", "bbg"]]

# --- Main loop ---
records = []
for rb_date in rebalance_dates:
    universe     = get_universe(rb_date)
    cusips       = universe["latest_cusip"].tolist()
    window_start = rb_date - pd.DateOffset(months=36)
    window_end   = rb_date

    mask = (
        returns["LATEST CUSIP"].isin(cusips) &
        (returns["CURRENT DATE"] >= window_start) &
        (returns["CURRENT DATE"] <  window_end)
    )
    window = returns[mask].copy()
    window["rebalance_date"] = rb_date.strftime("%Y%m%d")
    records.append(window)

    n_stocks = window["LATEST CUSIP"].nunique()
    n_months = window["CURRENT DATE"].nunique()
    print(f"{rb_date.date()}: {n_stocks} stocks, {n_months} months")

# --- Save ---
output = pd.concat(records, ignore_index=True)
output = output[["rebalance_date", "LATEST CUSIP", "CURRENT DATE", "MONTHLY TOTAL RETURN"]]
output.to_csv(OUTPUT, index=False)
print(f"\nDone. {len(output):,} rows saved to {OUTPUT}")
