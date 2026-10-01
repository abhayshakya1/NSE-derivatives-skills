"""Results calendar from NSE board-meeting announcements (public JSON API), for E1:
  data/raw/nse_boardmeetings/YYYYMM.json (one file per month, resumable; the current month is refetched)
  data/processed/results_calendar.parquet: symbol, date, purpose, desc (purpose mentions results)."""
import json, time, calendar, datetime as dt, pathlib, requests
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
RAW = ROOT / "data/raw/nse_boardmeetings"
API = "https://www.nseindia.com/api/corporate-board-meetings"
HDR = {"User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 Chrome/124 Safari/537.36",
       "Accept": "application/json, text/plain, */*", "Referer": "https://www.nseindia.com/companies-listing/corporate-filings-board-meetings"}


def fetch(start=dt.date(2016, 1, 1)):
    RAW.mkdir(parents=True, exist_ok=True)
    s, today, d = requests.Session(), dt.date.today(), start
    s.headers.update(HDR)
    while d <= today:
        f = RAW / f"{d:%Y%m}.json"
        if not f.exists() or (d.year, d.month) == (today.year, today.month):
            last = calendar.monthrange(d.year, d.month)[1]
            for attempt in range(4):
                try:
                    r = s.get(API, params={"index": "equities", "from_date": f"01-{d:%m-%Y}", "to_date": f"{last:02d}-{d:%m-%Y}"}, timeout=40)
                    r.raise_for_status()
                    f.write_text(json.dumps(r.json())); print(f.name, len(r.json()), flush=True); break
                except (requests.RequestException, ValueError) as e:
                    print("retry", f.name, attempt, type(e).__name__, flush=True); time.sleep(10 * (attempt + 1))
            time.sleep(2)
        d = (d.replace(day=28) + dt.timedelta(days=4)).replace(day=1)


def build():
    rows = [r for f in sorted(RAW.glob("*.json")) for r in json.loads(f.read_text())]
    df = pd.DataFrame(rows)
    df = df.assign(symbol=df.bm_symbol.str.strip(), date=pd.to_datetime(df.bm_date, format="%d-%b-%Y", errors="coerce"),
                   purpose=df.bm_purpose.astype(str), desc=df.bm_desc.astype(str))
    res = df[df.purpose.str.contains("result", case=False) & df.date.notna()][["symbol", "date", "purpose", "desc"]]
    res = res.drop_duplicates(["symbol", "date"]).sort_values(["symbol", "date"]).reset_index(drop=True)
    res.to_parquet(ROOT / "data/processed/results_calendar.parquet")
    print(len(df), "meetings ->", len(res), "results meetings,", res.symbol.nunique(), "symbols,", res.date.min().date(), "->", res.date.max().date())


if __name__ == "__main__":
    fetch(); build()
