"""Download NSE F&O daily bhavcopies (every futures/options contract, EOD) into data/raw/nse_fo/.
Idempotent: skips files already present; holidays return 404 and are logged to holidays.txt.
Usage: python fetch_bhavcopy.py 2016-01-01 [2026-09-30]
"""
import sys, time, datetime as dt, pathlib, requests

OUT = pathlib.Path(__file__).resolve().parents[1] / "data/raw/nse_fo"
UA = {"User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 Chrome/124 Safari/537.36"}
UDIFF_START = dt.date(2024, 7, 8)  # NSE switched to UDiFF bhavcopy format


def url(d):
    if d >= UDIFF_START:
        return f"https://nsearchives.nseindia.com/content/fo/BhavCopy_NSE_FO_0_0_0_{d:%Y%m%d}_F_0000.csv.zip"
    mon = d.strftime("%b").upper()
    return f"https://nsearchives.nseindia.com/content/historical/DERIVATIVES/{d:%Y}/{mon}/fo{d:%d}{mon}{d:%Y}bhav.csv.zip"


def main(start, end):
    OUT.mkdir(parents=True, exist_ok=True)
    holidays = OUT / "holidays.txt"
    known = set(holidays.read_text().split()) if holidays.exists() else set()
    s = requests.Session(); s.headers.update(UA)
    d = start
    while d <= end:
        f = OUT / f"{d:%Y%m%d}.csv.zip"
        if d.weekday() < 5 and not f.exists() and str(d) not in known:
            for attempt in range(4):
                try:
                    r = s.get(url(d), timeout=30)
                    break
                except requests.RequestException:
                    time.sleep(5 * (attempt + 1))
            else:
                print("FAILED", d, flush=True); d += dt.timedelta(1); continue
            if r.status_code == 200 and r.content[:2] == b"PK":
                f.write_bytes(r.content); print("ok", d, len(r.content), flush=True)
            elif r.status_code == 404:
                with holidays.open("a") as h: h.write(f"{d}\n")
            else:
                print("status", r.status_code, d, flush=True)
            time.sleep(0.35)
        d += dt.timedelta(1)


if __name__ == "__main__":
    a = dt.date.fromisoformat(sys.argv[1])
    b = dt.date.fromisoformat(sys.argv[2]) if len(sys.argv) > 2 else dt.date.today() - dt.timedelta(1)
    assert url(dt.date(2016, 1, 4)).endswith("/2016/JAN/fo04JAN2016bhav.csv.zip"), url(dt.date(2016, 1, 4))
    main(a, b)
