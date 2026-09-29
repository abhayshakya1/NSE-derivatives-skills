"""Model vs reality: bt.model_source prices against REAL 1-min option candles.
  python validate_model.py            listed-contract tape (opt_tape/), :00/:30 bars, excludes expiry day   (V1)
  python validate_model.py expired    expired weeklies (opt_tape_expired/NIFTY_*), incl. expiry day (dte 0) (V1b)
Error = model/real - 1 on bars with volume > 0. A strategy may only be promoted on model prices if its edge is large
relative to these errors (and it must later pass on real tape)."""
import sys, glob
import numpy as np, pandas as pd
import bt, lib

expired = sys.argv[1:] == ["expired"]
files = sorted(glob.glob(str(lib.ROOT / ("data/raw/opt_tape_expired/NIFTY_*.parquet" if expired else "data/raw/opt_tape/*.parquet"))))
tape = pd.concat(pd.read_parquet(f) for f in files)
last = min(bt.sessions()[-1], bt.minute("nifty").index.max().normalize(), bt.minute("vix").index.max().normalize())
hhmm = tape.ts.dt.strftime("%H:%M")
keep_t = tape.ts.dt.minute.isin([0, 30]) | hhmm.isin(["09:20", "15:20"]) if expired else tape.ts.dt.minute.isin([0, 30])
day = tape.ts.dt.normalize()
tape = tape[tape.symbol.isin(["NIFTY", "BANKNIFTY"]) & keep_t & (tape.volume > 0) & (tape.close >= (1 if expired else 2))
            & (day <= last) & ((day <= tape.expiry) if expired else (day < tape.expiry))].reset_index(drop=True)
px, _ = bt.model_source(tape[bt.KEYS + ["ts"]])
tape["model"] = px
tape = tape.dropna(subset=["model"])
tape["err"] = tape.model / tape.close - 1
tape["abs_rs"] = (tape.model - tape.close).abs()
tape["hour"] = tape.ts.dt.strftime("%H:%M")
tape["dte"] = np.round(lib.tau(tape.ts.dt.normalize(), tape.expiry) * 252).astype(int).clip(0, 10)  # sessions after today
spot = {s: bt.minute(n) for s, n in bt.SPOT_FILE.items() if s in ("NIFTY", "BANKNIFTY")}
tape["S"] = np.concatenate([spot[s].reindex(g.ts, method="ffill").to_numpy() for s, g in tape.groupby("symbol", sort=False)]) \
    if tape.symbol.nunique() == 1 else [spot[s].asof(t) for s, t in zip(tape.symbol, tape.ts)]
tape["mny"] = pd.cut(np.log(tape.strike / tape.S) * np.where(tape.opt == "CE", 1, -1), [-1, -0.01, 0.005, 0.02, 0.05, 1],
                     labels=["ITM", "ATM", "OTM<2%", "OTM2-5%", "OTM>5%"])
tape["px_bucket"] = pd.cut(tape.close, [0, 5, 20, 50, 100, 200, 1e9]).astype(str)
agg = dict(n=("err", "size"), bias=("err", "median"), mae=("err", lambda e: e.abs().median()), mae_rs=("abs_rs", "median"))
print("points", len(tape), "days", tape.ts.dt.normalize().nunique(), tape.ts.min(), "->", tape.ts.max())
print("overall bias", round(tape.err.median(), 4), "mae", round(tape.err.abs().median(), 4))
for col in ["dte", "mny", "px_bucket", "opt"] + ([] if expired else ["hour", "symbol"]):
    print(tape.groupby(col, observed=True).agg(**agg).round(4).to_string(), "\n")
if expired:
    near = tape[tape.mny.astype(str).isin(["ATM", "OTM<2%"])]
    print("ATM + OTM<2% by dte:\n", near.groupby("dte").agg(**agg).round(4).to_string(), "\n")
    for d in (0, 1):
        print(f"ATM + OTM<2%, dte={d}, by hour:\n", near[near.dte == d].groupby("hour").agg(**agg).round(4).to_string(), "\n")
tape.to_parquet(lib.ROOT / f"runs/validate_model{'_expired' if expired else ''}.parquet")
