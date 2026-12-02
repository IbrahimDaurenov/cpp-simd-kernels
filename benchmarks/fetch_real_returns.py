"""Refresh the offline heatmap using Yahoo Finance adjusted daily closes."""

from datetime import datetime, timedelta
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from zoneinfo import ZoneInfo

import numpy as np
import yfinance as yf


BENCHMARKS = Path(__file__).resolve().parent
SESSION_COUNT = 400
SECTORS = [
    {"name": "Tech", "tickers": ["AAPL", "MSFT", "NVDA", "GOOGL", "META"]},
    {"name": "Finance", "tickers": ["JPM", "BAC", "GS", "V", "MA"]},
    {"name": "Energy & Industrials", "tickers": ["XOM", "CVX", "CAT", "BA", "GE"]},
    {"name": "Defensive & Macro Hedges", "tickers": ["JNJ", "PG", "WMT", "GLD", "TLT"]},
]
DATA_TAG = '<script type="application/json" id="real-returns">'


def download_returns():
    tickers = [ticker for sector in SECTORS for ticker in sector["tickers"]]
    # The exclusive end date keeps a still-open US trading session out of the data.
    end = datetime.now(ZoneInfo("America/New_York")).date()
    start = end - timedelta(days=730)
    with TemporaryDirectory(prefix="heatmap-yfinance-") as cache:
        yf.set_tz_cache_location(cache)
        history = yf.download(tickers, start=start.isoformat(), end=end.isoformat(),
                              interval="1d", auto_adjust=True, keepna=True, ignore_tz=True,
                              threads=4, progress=False)
    if history is None or history.empty:
        raise RuntimeError("Yahoo Finance returned no daily prices")

    close = history["Close"].reindex(columns=tickers).sort_index()
    close = close.where(np.isfinite(close) & (close > 0))
    # Form each return on consecutive sessions before dropping incomplete dates.
    aligned = np.log(close / close.shift()).dropna().tail(SESSION_COUNT)
    if len(aligned) != SESSION_COUNT:
        missing = ", ".join(close.columns[close.isna().all()])
        detail = f". Missing tickers: {missing}" if missing else ""
        raise RuntimeError(f"Found {len(aligned)} aligned sessions, expected {SESSION_COUNT}{detail}")

    # Each observation contains its ISO date followed by decimal returns in sector order.
    rows = [[day.date().isoformat(), *(round(value, 12) for value in row)]
            for day, row in zip(aligned.index, aligned.to_numpy())]
    return {"source": "Yahoo Finance", "price": "adjusted close", "return": "daily log return",
            "sectors": SECTORS, "observations": rows}


def encode_dataset(dataset):
    fields = {key: value for key, value in dataset.items() if key != "observations"}
    header = json.dumps(fields, indent=2)[:-2]
    rows = ",\n".join("    " + json.dumps(row, separators=(",", ":"), allow_nan=False)
                      for row in dataset["observations"])
    return header + ',\n  "observations": [\n' + rows + "\n  ]\n}\n"


def main():
    demo = BENCHMARKS.parent / "demo" / "index.html"
    before, marker, rest = demo.read_text(encoding="utf-8").partition(DATA_TAG)
    _, closing, after = rest.partition("</script>")
    if not marker or not closing:
        raise RuntimeError("The demo is missing its real-returns data script")

    dataset = download_returns()
    data = encode_dataset(dataset)
    (BENCHMARKS / "real_returns.json").write_text(data, encoding="utf-8")
    demo.write_text(before + marker + "\n" + data + "  " + closing + after, encoding="utf-8")
    rows = dataset["observations"]
    print(f"Embedded {len(rows)} sessions from {rows[0][0]} to {rows[-1][0]}")


if __name__ == "__main__":
    main()
