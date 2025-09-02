import yfinance as yf
import pandas as pd
import matplotlib.pyplot as plt

# 1) get user input ----------------------------------------------------------
raw = input("Enter ticker(s), comma-separated (e.g., AAPL, MSFT, NVDA): ").strip()
tickers = [t.strip().upper() for t in raw.split(",") if t.strip()]
period = input("Enter period (1mo, 3mo, 6mo, 1y, 5y, max) [default=1y]: ").strip() or "1y"

print(f"\nFetching {', '.join(tickers)} for {period} ...")

# 2) download historical data with yfinance ---------------------------------
raw_df = yf.download(tickers, period=period, progress=False)

if raw_df.empty:
    print(" No data found. Check tickers/period")
    raise SystemExit

# 3) extract only closing prices into a clean table --------------------------
if isinstance(raw_df.columns, pd.MultiIndex):
    # multiple tickers case → columns like ('Close','AAPL'), ('Close','MSFT'), etc.
    close = raw_df["Close"].copy()      # pick just the 'Close' layer → columns become AAPL, MSFT, ...
else:
    # single ticker case → raw_df['Close'] is a Series, make it a 1-column DataFrame
    name = tickers[0] if tickers else "TICKER"
    close = raw_df["Close"].to_frame(name=name)

# show the most recent closing price for each ticker
print("\nLatest closing prices:")
print(close.tail(1).T.to_string(header=False))   # last row, transposed → one ticker per line

# 4) choose plot path: single vs multiple tickers ----------------------------
if close.shape[1] == 1:
    # ----- single ticker: compute moving averages and plot -----
    name = close.columns[0]
    s = close[name].dropna()

    ma20 = s.rolling(20).mean()
    ma50 = s.rolling(50).mean()

    plt.figure(figsize=(10, 6))
    plt.plot(s.index, s.values, label=f"{name} Close")
    plt.plot(ma20.index, ma20.values, label="MA 20", linestyle="--")
    plt.plot(ma50.index, ma50.values, label="MA 50", linestyle="--")
    plt.title(f"{name} price with moving averages ({period})")
    plt.xlabel("Date")
    plt.ylabel("Price (USD)")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    out_png = f"{name}_{period}_ma.png"
    plt.savefig(out_png)
    print(f"[saved] {out_png}")
    plt.show()

else:
    # ----- multiple tickers: normalize and compare on the same scale -----
    # normalization: set the first value of each series to 100
    # so lines show % performance since the start
    norm = close / close.iloc[0] * 100

    plt.figure(figsize=(10, 6))
    for col in norm.columns:
        plt.plot(norm.index, norm[col], label=col)
    plt.title(f"Normalized performance (start = 100) — {', '.join(norm.columns)} — {period}")
    plt.xlabel("Date")
    plt.ylabel("Index (100 = start)")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    out_png = f"comparison_{period}_norm.png"
    plt.savefig(out_png)
    print(f"[saved] {out_png}")
    plt.show()
