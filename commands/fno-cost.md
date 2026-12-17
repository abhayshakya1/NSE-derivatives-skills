---
description: True cost and break-even of an NSE/BSE F&O trade (brokerage, STT, exchange charges, SEBI fee, stamp duty, GST, slippage)
argument-hint: SYMBOL BUY SELL [LOTS] [fut]   e.g. NIFTY 150 165
---

Use the india-fno-costs skill to price this trade: $ARGUMENTS

1. If no symbol or prices were given, ask for them. For a stock option or future, ask for the lot size and use
   `--buy B --sell S --qty LOT_SIZE` instead of the symbol.
2. Run the calculator from this plugin's root (the folder that holds `.claude-plugin/`):
   `python3 "${CLAUDE_PLUGIN_ROOT}/skills/india-fno-costs/scripts/roundtrip.py" $ARGUMENTS`
   In a clone of the repository, run `python3 skills/india-fno-costs/scripts/roundtrip.py ...` from its root. If the
   path does not resolve, find it with `find ~/.claude/plugins -path '*india-fno-costs/scripts/roundtrip.py' | head -1`.
3. Show the printed table unchanged, then three short lines: what the charges take out of the gross move, the
   break-even move per unit and as a share of the premium, and the largest single charge.
4. If a Python package is missing, say which one and offer `pip install -r requirements.txt` from the plugin root;
   install only if the user agrees.

The rates are the ones coded in `src/lib.py` (a ₹20 flat-fee broker). Never recommend a trade.
