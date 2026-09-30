"""M3: neural residual pricer on real 1-min option tape (design registered in RESEARCH.md, it21).
  python m3_pricer.py build train        # research-period dataset (expiries 2024-10-01 .. 2024-12-31)
  python m3_pricer.py build test         # pricing-check dataset (expiries 2025-01-01 .. 2026-09-30), rule 6
  CUDA_VISIBLE_DEVICES=g python m3_pricer.py train <hidden> <depth>
  python m3_pricer.py eval <tag>         # errors vs analytic model_source on the test set
Target y = log(real / analytic model_source price); corrected price = model * exp(y_hat)."""
import sys, glob, json
import numpy as np, pandas as pd
import bt, lib

OUT = lib.ROOT / "runs/m3"
SYMS = {"NIFTY": 0, "BANKNIFTY": 1, "SENSEX": 2, "FINNIFTY": 3, "MIDCPNIFTY": 4}
SPOT = {**bt.SPOT_FILE, "SENSEX": "sensex"}
PERIODS = {"train": ("2024-10-01", "2024-12-31", 5), "test": ("2025-01-01", "2026-09-30", 15)}
FEATS = ["x", "is_call", "logT", "dte", "mod", "dow", "atm_prev", "rr_prev", "iv_model", "vix_ratio", "ret_open",
         "rv_today", "log_model_px", "sym"]


def build(which):
    lo, hi, step = PERIODS[which]
    files = [f for f in glob.glob(str(lib.ROOT / "data/raw/opt_tape_expired/*.parquet"))
             if f.split("/")[-1].split("_")[0] in SYMS and lo <= f.split("_")[-1][:10] <= hi]
    t = pd.concat(pd.read_parquet(f) for f in files)
    hhmm = t.ts.dt.hour * 60 + t.ts.dt.minute
    day = t.ts.dt.normalize()
    t = t[(hhmm >= 9 * 60 + 20) & (hhmm <= 15 * 60 + 25) & (hhmm % step == 0) & (t.volume > 0) & (t.close >= 1) & (day <= t.expiry)]
    t = t[t.ts.dt.normalize() <= min(bt.sessions()[-1], bt.minute("vix").index.max().normalize())].reset_index(drop=True)
    t["model_px"], _ = bt.model_source(t[bt.KEYS + ["ts"]])
    t = t.dropna(subset=["model_px"])
    t = t[t.model_px > 0.05].reset_index(drop=True)
    ses = bt.sessions()
    t["day"] = t.ts.dt.normalize()
    prev = pd.Series(ses[ses.searchsorted(t.day) - 1], index=t.index)
    T = lib.tau(t.ts, t.expiry)
    S = np.empty(len(t)); vr = np.empty(len(t)); ro = np.empty(len(t)); rvt = np.empty(len(t))
    vix = bt.minute("vix")
    for sym, g in t.groupby("symbol"):
        m = bt.minute(SPOT[sym])
        s = m.reindex(g.ts, method="ffill").to_numpy()
        S[g.index] = s
        d0 = m.groupby(m.index.normalize()).first()
        ro[g.index] = np.log(s / d0.reindex(g.day).to_numpy())
        r2 = (np.log(m).diff() ** 2).where(m.index.normalize() == m.index.normalize().to_series().shift().values, 0)
        cum = r2.groupby(m.index.normalize()).cumsum()
        rvt[g.index] = np.sqrt(cum.reindex(g.ts, method="ffill").to_numpy())
        vr[g.index] = vix.reindex(g.ts, method="ffill").to_numpy() / vix.groupby(vix.index.normalize()).last().reindex(prev[g.index]).to_numpy()
    atm = pd.read_parquet(lib.ROOT / "data/processed/atm.parquet").set_index(["date", "symbol", "expiry"])
    a = atm.reindex(pd.MultiIndex.from_arrays([prev, t.symbol, t.expiry]))
    is_call = (t.opt == "CE").to_numpy()
    t = t.assign(S=S, T=T, x=np.log(t.strike / S) / np.sqrt(np.maximum(T, 1e-9)), is_call=is_call.astype(float),
                 logT=np.log(np.maximum(T * 252, 1e-3)), dte=np.round(lib.tau(t.day, t.expiry) * 252),
                 mod=(t.ts.dt.hour * 60 + t.ts.dt.minute - 555) / 375, dow=t.ts.dt.dayofweek.astype(float),
                 atm_prev=a.atm_iv.to_numpy(), rr_prev=a.rr25.to_numpy(),
                 iv_model=lib.implied_vol(t.model_px, S, t.strike, np.maximum(T, 1e-9), is_call), vix_ratio=vr,
                 ret_open=ro * 100, rv_today=rvt * 100, log_model_px=np.log(t.model_px), sym=t.symbol.map(SYMS).astype(float))
    t["y"] = np.log(t.close / t.model_px)
    t = t.replace([np.inf, -np.inf], np.nan).dropna(subset=FEATS + ["y"])
    OUT.mkdir(parents=True, exist_ok=True)
    t.to_parquet(OUT / f"{which}.parquet")
    print(which, len(t), "rows", t.day.min().date(), "->", t.day.max().date(), t.symbol.value_counts().to_dict(),
          "| y median", round(t.y.median(), 4), "| |y| median", round(t.y.abs().median(), 4))


def train(hidden, depth):
    import torch, torch.nn as nn
    torch.manual_seed(7)
    dev = torch.device("cuda")
    d = pd.read_parquet(OUT / "train.parquet")
    va = d.day >= "2024-12-01"
    X, y = d[FEATS].to_numpy(np.float32), np.clip(d.y.to_numpy(np.float32), -1.5, 1.5)
    mu, sd = X[~va.to_numpy()].mean(0), X[~va.to_numpy()].std(0) + 1e-6
    Xt = torch.tensor((X - mu) / sd, device=dev); yt = torch.tensor(y, device=dev)
    layers, w = [], len(FEATS)
    for _ in range(depth):
        layers += [nn.Linear(w, hidden), nn.GELU(), nn.Dropout(0.1)]; w = hidden
    net = nn.Sequential(*layers, nn.Linear(w, 1)).to(dev)
    opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=1e-4)
    loss_f = nn.HuberLoss(delta=0.1)
    tri, vai = torch.tensor(np.where(~va)[0], device=dev), torch.tensor(np.where(va)[0], device=dev)
    best, state, bad = np.inf, None, 0
    for ep in range(60):
        net.train()
        perm = tri[torch.randperm(len(tri), device=dev)]
        for i in range(0, len(perm), 4096):
            b = perm[i:i + 4096]
            loss = loss_f(net(Xt[b]).squeeze(1), yt[b])
            opt.zero_grad(); loss.backward(); opt.step()
        net.eval()
        with torch.no_grad():
            vl = loss_f(net(Xt[vai]).squeeze(1), yt[vai]).item()
        if vl < best - 1e-6:
            best, state, bad = vl, {k: v.clone() for k, v in net.state_dict().items()}, 0
        else:
            bad += 1
            if bad >= 6:
                break
    tag = f"h{hidden}_d{depth}"
    torch.save({"state": state, "mu": mu, "sd": sd, "hidden": hidden, "depth": depth}, OUT / f"{tag}.pt")
    base = float(loss_f(torch.zeros_like(yt[vai]), yt[vai]).item())
    (OUT / f"{tag}.json").write_text(json.dumps({"tag": tag, "val_loss": best, "val_loss_zero_correction": base, "epochs": ep + 1}))
    print(tag, "val loss", round(best, 5), "vs no-correction", round(base, 5), "epochs", ep + 1, flush=True)


def evaluate(tag):
    import torch, torch.nn as nn
    ck = torch.load(OUT / f"{tag}.pt", weights_only=False)
    layers, w = [], len(FEATS)
    for _ in range(ck["depth"]):
        layers += [nn.Linear(w, ck["hidden"]), nn.GELU(), nn.Dropout(0.1)]; w = ck["hidden"]
    net = nn.Sequential(*layers, nn.Linear(w, 1)); net.load_state_dict(ck["state"]); net.eval()
    d = pd.read_parquet(OUT / "test.parquet")
    with torch.no_grad():
        yh = np.concatenate([net(torch.tensor((d[FEATS].to_numpy(np.float32)[i:i + 200000] - ck["mu"]) / ck["sd"])).squeeze(1).numpy()
                             for i in range(0, len(d), 200000)])
    d["err_model"] = d.model_px / d.close - 1
    d["err_nn"] = d.model_px * np.exp(yh) / d.close - 1
    d["mny"] = pd.cut(d.x.abs() * np.sqrt(np.maximum(d["T"], 1e-9)), [0, 0.005, 0.02, 1], labels=["ATM", "OTM<2%", "far"])
    near = d[d.mny.isin(["ATM", "OTM<2%"]) & (d.close >= 5)]
    agg = dict(n=("err_nn", "size"), bias_model=("err_model", "median"), mae_model=("err_model", lambda e: e.abs().median()),
               bias_nn=("err_nn", "median"), mae_nn=("err_nn", lambda e: e.abs().median()))
    print(f"test rows {len(d)} ({d.day.min().date()} -> {d.day.max().date()}); ATM/near-OTM premium>=5: {len(near)}")
    print(near.groupby(near.dte.clip(upper=5)).agg(**agg).round(4).to_string())
    print(near.groupby("symbol").agg(**agg).round(4).to_string())


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "build":
        build(sys.argv[2])
    elif cmd == "train":
        train(int(sys.argv[2]), int(sys.argv[3]))
    elif cmd == "eval":
        evaluate(sys.argv[2])
