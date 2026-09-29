"""Model vs reality: bt.model_source prices against the real 1-min option tape (Upstox) at :00/:30 bars.
Reports relative error (model/real - 1) by time of day, sessions-to-expiry and moneyness. A strategy may only be
promoted on model prices if its edge is large relative to these errors (and it must later pass on real tape)."""
import glob
import numpy as np, pandas as pd
import bt, lib

tape = pd.concat(pd.read_parquet(f) for f in sorted(glob.glob(str(lib.ROOT / "data/raw/opt_tape/*.parquet"))))
last = min(bt.sessions()[-1], bt.minute("nifty").index.max().normalize(), bt.minute("vix").index.max().normalize())
tape = tape[tape.symbol.isin(["NIFTY", "BANKNIFTY"]) & tape.ts.dt.minute.isin([0, 30]) & (tape.volume > 0)
            & (tape.close >= 2) & (tape.ts.dt.normalize() <= last) & (tape.ts.dt.normalize() < tape.expiry)]
tape = tape.reset_index(drop=True)
px, _ = bt.model_source(tape[bt.KEYS + ["ts"]])
tape["model"] = px
tape = tape.dropna(subset=["model"])
tape["err"] = tape.model / tape.close - 1
tape["hour"] = tape.ts.dt.strftime("%H:%M")
tape["dte"] = np.minimum(np.ceil(lib.tau(tape.ts, tape.expiry) * 252), 10).astype(int)
spot = {s: bt.minute(n) for s, n in bt.SPOT_FILE.items() if s in ("NIFTY", "BANKNIFTY")}
tape["S"] = [spot[s].asof(t) for s, t in zip(tape.symbol, tape.ts)]
tape["mny"] = pd.cut(np.log(tape.strike / tape.S) * np.where(tape.opt == "CE", 1, -1), [-1, -0.01, 0.005, 0.02, 0.05, 1],
                     labels=["ITM", "ATM", "OTM<2%", "OTM2-5%", "OTM>5%"])
agg = dict(n=("err", "size"), bias=("err", "median"), mae=("err", lambda e: e.abs().median()))
print("points", len(tape), "days", tape.ts.dt.normalize().nunique(), tape.ts.min(), "->", tape.ts.max())
print("overall", tape.err.median().round(4), tape.err.abs().median().round(4))
for col in ["symbol", "hour", "dte", "mny", "opt"]:
    print(tape.groupby(col, observed=True).agg(**agg).round(4).to_string(), "\n")
tape.to_parquet(lib.ROOT / "runs/validate_model.parquet")
