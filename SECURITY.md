# Security policy

## What this project guarantees

- The only broker client, `src/upstox.py`, sends HTTP GET requests to market-data path prefixes listed in `ALLOWED`
  and refuses everything else, including any path containing `..`. There is no POST, PUT or DELETE code path.
- No code places, modifies or cancels orders, or reads holdings, positions, funds or margin.
- API keys and the daily access token are read from `.env`, which is git-ignored, and are never printed.

## Reporting a problem

Please report privately through GitHub: **Security → Report a vulnerability** on this repository. Include the file,
the line and how to reproduce it. Examples of what counts:

- any code path that could send a non-GET request to a broker, or reach an endpoint outside the allowlist;
- any way a token, API key or secret could be printed, logged, committed or sent elsewhere;
- a dependency or script that downloads and runs code without the user asking.

Please do not open a public issue for these. You will get a reply within a week.
