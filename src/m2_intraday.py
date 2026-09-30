"""M2: intraday temporal-CNN on 1-min index bars (design registered in RESEARCH.md, it18).
Samples every 5 min 09:45..14:45; input = previous 120 bars x [log-return, log high/low range, VIX log-change] + scalars;
targets = next-30-min log return (bp) and log|return|. Walk-forward: train < Jan 1 of Y, test Y, Y = 2019..2024.
Run on GPU: CUDA_VISIBLE_DEVICES=<free A6000> python -u m2_intraday.py"""
import numpy as np, pandas as pd, torch, torch.nn as nn
import lib

SYMS, WIN, H, COST_BP = {"NIFTY": "nifty", "BANKNIFTY": "banknifty"}, 120, 30, 8.0
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load(name):
    m = pd.read_parquet(lib.ROOT / f"data/processed/minute_{name}.parquet")
    return m[m.index < lib.HOLDOUT]


def samples(sym):
    m, v = load(SYMS[sym]), load("vix").close
    day = m.index.normalize()
    r = np.log(m.close).diff().fillna(0).to_numpy()                      # crosses overnight: the gap bar is informative
    rng = np.log(m.high / m.low).fillna(0).to_numpy()
    dv = np.log(v.reindex(m.index, method="ffill")).diff().fillna(0).to_numpy()
    X = np.stack([r * 1e4, rng * 1e4, dv * 1e2], 1).astype(np.float32)   # bp / bp / 1e-2 units
    pos = pd.Series(np.arange(len(m)), index=m.index)
    minute = (m.index.hour * 60 + m.index.minute - 555).to_numpy()       # minutes since 09:15
    close = m.close.to_numpy()
    d_close = m.close.groupby(day).last()
    d_open = m.close.groupby(day).first()
    rv = (pd.Series(r, index=m.index) ** 2).groupby(day).sum()
    gap = np.log(d_open / d_close.shift()).fillna(0)
    prv = np.log(rv.shift().replace(0, np.nan)).fillna(np.log(rv.median()))
    keep = np.isin(minute, np.arange(30, 331, 5)) & (pos.to_numpy() >= WIN)
    idx = np.where(keep)[0]
    idx = idx[(idx + 1 + H < len(m)) & (day[np.minimum(idx + 1 + H, len(m) - 1)] == day[idx])]
    win = np.lib.stride_tricks.sliding_window_view(X, (WIN, 3))[idx - WIN + 1, 0]  # (n, WIN, 3), bars up to and incl. t
    dd = day[idx]
    dow = np.eye(5, dtype=np.float32)[np.clip(dd.dayofweek.to_numpy(), 0, 4)]
    sc = np.c_[minute[idx] / 375, gap.reindex(dd).to_numpy() * 1e2, prv.reindex(dd).to_numpy() / 10, dow].astype(np.float32)
    ret = np.log(close[idx + 1 + H] / close[idx + 1]) * 1e4               # enter one bar after the signal bar (no lookahead)
    base = np.c_[[np.log(pd.Series(np.abs(r)).rolling(k).mean().to_numpy()[idx] * 1e4 + 1e-3) for k in (5, 30, 120)]].T
    tod = np.eye(11, dtype=np.float32)[np.minimum((minute[idx] - 30) // 30, 10)]
    lvix = np.log(v.reindex(m.index, method="ffill").to_numpy()[idx])
    return dict(win=win, sc=sc, ret=ret.astype(np.float32), lvol=np.log(np.abs(ret) + 1e-2).astype(np.float32),
                year=dd.year.to_numpy(), day=dd, base=np.c_[base, tod, lvix].astype(np.float64))


class Net(nn.Module):
    def __init__(s, n_sc, ch=32):
        super().__init__()
        s.conv = nn.Sequential(nn.Conv1d(3, ch, 5, padding=2), nn.GELU(), nn.Conv1d(ch, ch, 5, padding=4, dilation=2), nn.GELU(),
                               nn.Conv1d(ch, ch, 5, padding=8, dilation=4), nn.GELU())
        s.head = nn.Sequential(nn.Linear(2 * ch + n_sc, 64), nn.GELU(), nn.Linear(64, 2))

    def forward(s, x, sc):
        h = s.conv(x.transpose(1, 2))
        return s.head(torch.cat([h.mean(-1), h.amax(-1), sc], 1))


def fit_predict(tr, te, epochs=8, bs=1024):
    torch.manual_seed(7)
    n_val = len(tr["ret"]) // 10
    T = {k: torch.tensor(v) for k, v in tr.items() if k in ("win", "sc", "ret", "lvol")}
    mu, sd = T["win"][:-n_val].mean((0, 1)), T["win"][:-n_val].std((0, 1)) + 1e-6
    norm = lambda w: (w - mu) / sd
    net = Net(tr["sc"].shape[1]).to(dev)
    opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=1e-4)
    hub, mse = nn.HuberLoss(delta=20.0), nn.MSELoss()
    best, state = np.inf, None
    for ep in range(epochs):
        net.train()
        perm = torch.randperm(len(T["ret"]) - n_val)
        for i in range(0, len(perm), bs):
            b = perm[i:i + bs]
            out = net(norm(T["win"][b]).to(dev), T["sc"][b].to(dev))
            loss = hub(out[:, 0], T["ret"][b].to(dev)) / 20 + mse(out[:, 1], T["lvol"][b].to(dev))
            opt.zero_grad(); loss.backward(); opt.step()
        net.eval()
        with torch.no_grad():
            v = slice(len(T["ret"]) - n_val, None)
            out = net(norm(T["win"][v]).to(dev), T["sc"][v].to(dev))
            vl = (hub(out[:, 0], T["ret"][v].to(dev)) / 20 + mse(out[:, 1], T["lvol"][v].to(dev))).item()
        if vl < best:
            best, state = vl, {k: x.clone() for k, x in net.state_dict().items()}
    net.load_state_dict(state); net.eval()
    pred = lambda d: np.concatenate([net(norm(torch.tensor(d["win"][i:i + 8192])).to(dev), torch.tensor(d["sc"][i:i + 8192]).to(dev))
                                     .detach().cpu().numpy() for i in range(0, len(d["ret"]), 8192)])
    with torch.no_grad():
        return pred(tr), pred(te)


if __name__ == "__main__":
    print("device", dev, torch.cuda.get_device_name(0) if dev.type == "cuda" else "")
    data = {s: samples(s) for s in SYMS}
    for s, d in data.items():
        print(s, "samples", len(d["ret"]), "years", d["year"].min(), "-", d["year"].max())
    cat = lambda ds, sel: {k: np.concatenate([d[k][m] for d, m in zip(ds, sel)]) for k in ("win", "sc", "ret", "lvol")}
    rows, trades_all = [], {s: [] for s in SYMS}
    for Y in range(2019, 2025):
        tr_sel = [d["year"] < Y for d in data.values()]
        tr = cat(list(data.values()), tr_sel)
        order = np.argsort(np.concatenate([d["day"].values[m] for d, m in zip(data.values(), tr_sel)]), kind="stable")
        tr = {k: v[order] for k, v in tr.items()}                        # chronological -> last 10% = latest validation
        te_all = cat(list(data.values()), [d["year"] == Y for d in data.values()])
        ptr, pte = fit_predict(tr, te_all)
        thr = np.quantile(np.abs(ptr[:, 0]), 0.9)                      # threshold from TRAIN predictions (no lookahead)
        off = 0
        for s, d in data.items():
            m = d["year"] == Y
            n = int(m.sum())
            p = pte[off:off + n]; off += n
            b_tr, b_te = d["base"][d["year"] < Y], d["base"][m]
            beta = np.linalg.lstsq(np.c_[np.ones(len(b_tr)), b_tr], d["lvol"][d["year"] < Y], rcond=None)[0]
            base = np.c_[np.ones(len(b_te)), b_te] @ beta
            y = d["lvol"][m]
            r2 = lambda pr: 1 - np.mean((y - pr) ** 2) / np.var(y)
            sig = np.abs(p[:, 0]) >= thr
            trades = np.sign(p[sig, 0]) * d["ret"][m][sig] - COST_BP
            trades_all[s].append(trades)
            rows.append({"symbol": s, "year": Y, "r2_cnn": r2(p[:, 1]), "r2_base": r2(base), "ic": np.corrcoef(p[:, 0], d["ret"][m])[0, 1],
                         "n_trades": int(sig.sum()), "net_bp": trades.mean() if len(trades) else np.nan,
                         "gross_bp": (trades + COST_BP).mean() if len(trades) else np.nan})
        print(pd.DataFrame(rows[-2:]).round(4).to_string(index=False), flush=True)
    R = pd.DataFrame(rows)
    R.to_csv(lib.ROOT / "runs/m2_intraday.csv", index=False)
    for s, g in R.groupby("symbol"):
        t_ = np.concatenate(trades_all[s])
        print(f"{s}: mean R2 CNN {g.r2_cnn.mean():.3f} vs base {g.r2_base.mean():.3f} | IC {g.ic.mean():.3f} | trades {len(t_)}, "
              f"net {t_.mean():.2f} bp/trade (t {t_.mean() / t_.std() * np.sqrt(len(t_)):.2f}), years net+ {(g.net_bp > 0).sum()}/{len(g)}")
