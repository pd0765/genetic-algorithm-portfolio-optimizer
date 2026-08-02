"""
Download the 1-month T-bill risk-free rate and save to data/raw/tb1ms.csv.

Source: Fama-French Research Data Factors (Kenneth French / Dartmouth).
The file contains a monthly RF column (1-month T-bill, monthly return in %).
We convert to annualized % so the column stays compatible with the TB1MS
convention used by the rest of the codebase (loader divides by 100 to get
an annualized decimal rate).
"""
import io
import zipfile
import requests
import pandas as pd
from pathlib import Path

URL = "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/F-F_Research_Data_Factors_CSV.zip"
OUT = Path(__file__).parent / "data" / "raw" / "tb1ms.csv"


def main():
    print("Fetching Fama-French factors from Dartmouth ...")
    resp = requests.get(URL, timeout=60)
    resp.raise_for_status()

    with zipfile.ZipFile(io.BytesIO(resp.content)) as zf:
        csv_name = next(n for n in zf.namelist() if n.endswith(".CSV") or n.endswith(".csv"))
        raw = zf.read(csv_name).decode("latin-1")

    # The file has a header block, then monthly data, then an annual block.
    # Monthly rows have a 6-digit YYYYMM date; annual rows have a 4-digit year.
    rows = []
    in_monthly = False
    for line in raw.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        parts = [p.strip() for p in stripped.split(",")]
        if parts[0].lstrip("-").isdigit() and len(parts[0]) == 6:
            in_monthly = True
            rows.append(parts)
        elif in_monthly and len(parts[0]) == 4:
            break  # hit the annual section

    df = pd.DataFrame(rows, columns=["DATE", "Mkt-RF", "SMB", "HML", "RF"])
    df["DATE"] = pd.to_datetime(df["DATE"], format="%Y%m") + pd.offsets.MonthEnd(0)
    df["RF"] = pd.to_numeric(df["RF"], errors="coerce")
    df = df.dropna(subset=["RF"])

    # RF is monthly %; multiply by 12 to match FRED TB1MS annualized % convention.
    df["TB1MS"] = df["RF"] * 12
    df[["DATE", "TB1MS"]].to_csv(OUT, index=False)
    print(f"Saved {len(df)} monthly observations to {OUT}")
    print(f"  date range: {df['DATE'].min().date()} — {df['DATE'].max().date()}")
    print(f"  sample TB1MS values:\n{df[['DATE','TB1MS']].tail(5).to_string(index=False)}")


if __name__ == "__main__":
    main()
