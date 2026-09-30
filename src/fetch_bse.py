"""Download BSE equity-derivatives bhavcopies (SENSEX/BANKEX weeklies) per NSE trading day into data/raw/bse_fo/.
UDiFF CSV (2024+) preferred, else the older bhavcopyDD-MM-YY.zip. Idempotent. Usage: python fetch_bse.py 2023-05-01"""
import sys, time, datetime as dt, pathlib, requests

ROOT = pathlib.Path(__file__).resolve().parents[1]
OUT = ROOT / "data/raw/bse_fo"
HDR = {"User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 Chrome/124 Safari/537.36",
       "Referer": "https://www.bseindia.com/"}
BASE = "https://www.bseindia.com/download/Bhavcopy/Derivative/"


def main(start, end):
    OUT.mkdir(parents=True, exist_ok=True)
    nse_days = sorted(p.name[:8] for p in (ROOT / "data/raw/nse_fo").glob("*.csv.zip"))
    s = requests.Session(); s.headers.update(HDR)
    for d in nse_days:
        day = dt.date(int(d[:4]), int(d[4:6]), int(d[6:]))
        if not (start <= day <= end) or list(OUT.glob(f"{d}.*")):
            continue
        r = s.get(BASE + f"BhavCopy_BSE_FO_0_0_0_{d}_F_0000.CSV", timeout=30); time.sleep(0.4)
        if r.ok and r.content.startswith(b"TradDt"):
            (OUT / f"{d}.csv").write_bytes(r.content); continue
        r = s.get(BASE + f"bhavcopy{day:%d-%m-%y}.zip", timeout=30); time.sleep(0.4)
        if r.ok and r.content[:2] == b"PK":
            (OUT / f"{d}.zip").write_bytes(r.content)
        else:
            print("missing", d, r.status_code, flush=True)


if __name__ == "__main__":
    a = dt.date.fromisoformat(sys.argv[1])
    b = dt.date.fromisoformat(sys.argv[2]) if len(sys.argv) > 2 else dt.date.today() - dt.timedelta(1)
    main(a, b)
