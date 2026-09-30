"""M3 diagnostic: analytic vs corrected error by dte on the Dec-2024 validation slice (research period)."""
import sys, numpy as np, pandas as pd, torch, torch.nn as nn
import m3_pricer as m3

tag = sys.argv[1]
ck = torch.load(m3.OUT / f"{tag}.pt", weights_only=False)
layers, w = [], len(m3.FEATS)
for _ in range(ck["depth"]):
    layers += [nn.Linear(w, ck["hidden"]), nn.GELU(), nn.Dropout(0.1)]; w = ck["hidden"]
net = nn.Sequential(*layers, nn.Linear(w, 1)); net.load_state_dict(ck["state"]); net.eval()
d = pd.read_parquet(m3.OUT / "train.parquet")
d = d[d.day >= "2024-12-01"]
with torch.no_grad():
    yh = net(torch.tensor((d[m3.FEATS].to_numpy(np.float32) - ck["mu"]) / ck["sd"])).squeeze(1).numpy()
d = d.assign(err_model=d.model_px / d.close - 1, err_nn=d.model_px * np.exp(yh) / d.close - 1)
near = d[(np.abs(np.log(d.strike / d.S)) <= 0.02) & (d.close >= 5)]
f = lambda e: e.abs().median()
print(near.groupby(near.dte.clip(upper=5)).agg(n=("err_nn", "size"), bias_model=("err_model", "median"), mae_model=("err_model", f),
      bias_nn=("err_nn", "median"), mae_nn=("err_nn", f)).round(4).to_string())
