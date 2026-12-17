---
description: Risk report for NSE/BSE indices and stocks (1-year return, max drawdown, realised volatility, ATM implied vs realised volatility)
argument-hint: SYMBOL [SYMBOL ...]   e.g. NIFTY BANKNIFTY RELIANCE
---

Use the upstox-readonly skill for these symbols: $ARGUMENTS

1. Run from this plugin's root:
   `python3 "${CLAUDE_PLUGIN_ROOT}/skills/upstox-readonly/scripts/nse_report.py" $ARGUMENTS`
   In a clone, run `python3 skills/upstox-readonly/scripts/nse_report.py ...` from the repository root; if the path
   does not resolve, use `find ~/.claude/plugins -path '*upstox-readonly/scripts/nse_report.py' | head -1`.
   Indices: NIFTY, BANKNIFTY, FINNIFTY, MIDCPNIFTY, SENSEX, BANKEX, VIX; any other name is read as an NSE symbol.
2. Daily candles need no token. The implied-volatility columns appear only when the day's Upstox access token is in
   `.env` (`python3 tools/upstox_token.py`); if they are missing, say how to add them.
3. Show the table unchanged, then up to five plain bullets: the most volatile name, the deepest drawdown, whether
   options price more or less movement than the last month delivered (IV-RV), and any note the script printed.
4. End with what the report cannot tell: it describes the past and is not a forecast. No buy or sell views.
