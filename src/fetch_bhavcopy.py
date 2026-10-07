"""Download NSE daily archives per trading day:
  data/raw/nse_fo/YYYYMMDD.csv.zip  F&O bhavcopy (every futures/options contract, EOD)
  data/raw/nse_idx/YYYYMMDD.csv     official index OHLC (closing value = final settlement price on expiry days)
  data/raw/nse_part/YYYYMMDD.csv    participant-wise OI (Client/DII/FII/Pro long/short, index & stock F&O)
Idempotent: skips files already present; holidays return 404 and are logged to nse_fo/holidays.txt.
Usage: python fetch_bhavcopy.py 2016-01-01 [2026-09-30] [FO_DIR]  (FO_DIR: F&O zips only, into that dir; S2P pre-sample)
"""
import sys, time, datetime as dt, pathlib, requests

ROOT = pathlib.Path(__file__).resolve().parents[1]
OUT, IDX, PART = ROOT / "data/raw/nse_fo", ROOT / "data/raw/nse_idx", ROOT / "data/raw/nse_part"
UA = {"User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 Chrome/124 Safari/537.36"}
UDIFF_START = dt.date(2024, 7, 8)  # NSE switched to UDiFF bhavcopy format


def url(d):
    if d >= UDIFF_START:
        return f"https://nsearchives.nseindia.com/content/fo/BhavCopy_NSE_FO_0_0_0_{d:%Y%m%d}_F_0000.csv.zip"
    mon = d.strftime("%b").upper()
    return f"https://nsearchives.nseindia.com/content/historical/DERIVATIVES/{d:%Y}/{mon}/fo{d:%d}{mon}{d:%Y}bhav.csv.zip"


def idx_url(d):
    return f"https://nsearchives.nseindia.com/content/indices/ind_close_all_{d:%d%m%Y}.csv"


def part_url(d):
    return f"https://nsearchives.nseindia.com/content/nsccl/fao_participant_oi_{d:%d%m%Y}.csv"


def _get(s, u):
    for attempt in range(4):
        try:
            r = s.get(u, timeout=30); time.sleep(0.35); return r
        except requests.RequestException:
            time.sleep(5 * (attempt + 1))
    return None


def main(start, end, out=OUT):
    only_fo = out != OUT
    for d_ in (out, IDX, PART): d_.mkdir(parents=True, exist_ok=True)
    holidays = out / "holidays.txt"
    known = set(holidays.read_text().split()) if holidays.exists() else set()
    s = requests.Session(); s.headers.update(UA)
    d = start
    while d <= end:
        f, fi = out / f"{d:%Y%m%d}.csv.zip", IDX / f"{d:%Y%m%d}.csv"
        if d.weekday() < 5 and not f.exists() and str(d) not in known:
            r = _get(s, url(d))
            if r is None:
                print("FAILED", d, flush=True)
            elif r.status_code == 200 and r.content[:2] == b"PK":
                f.write_bytes(r.content); print("ok", d, len(r.content), flush=True)
            elif r.status_code == 404 and (dt.date.today() - d).days >= 3:  # a fresh 404 may be a late upload: retry
                with holidays.open("a") as h: h.write(f"{d}\n")
            else:
                print("status", r.status_code, d, flush=True)
        if only_fo:
            d += dt.timedelta(1); continue
        if f.exists() and not fi.exists():
            r = _get(s, idx_url(d))
            if r is not None and r.status_code == 200 and r.content.startswith(b"Index Name"):
                fi.write_bytes(r.content)
            else:
                print("idx missing", d, None if r is None else r.status_code, flush=True)
        fp = PART / f"{d:%Y%m%d}.csv"
        if f.exists() and not fp.exists():
            r = _get(s, part_url(d))
            if r is not None and r.status_code == 200 and b"Participant wise" in r.content[:200]:
                fp.write_bytes(r.content)
            else:
                print("part missing", d, None if r is None else r.status_code, flush=True)
        d += dt.timedelta(1)


if __name__ == "__main__":
    a = dt.date.fromisoformat(sys.argv[1])
    b = dt.date.fromisoformat(sys.argv[2]) if len(sys.argv) > 2 else dt.date.today() - dt.timedelta(1)
    assert url(dt.date(2016, 1, 4)).endswith("/2016/JAN/fo04JAN2016bhav.csv.zip"), url(dt.date(2016, 1, 4))
    main(a, b, ROOT / sys.argv[3] if len(sys.argv) > 3 else OUT)
