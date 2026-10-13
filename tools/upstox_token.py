#!/usr/bin/env python3
"""Morning Upstox token refresh, one command: opens the Upstox login in your browser, catches the OAuth
redirect on localhost, exchanges the code for a fresh access token, rewrites the token line in .env,
pushes .env to the research server (0600) and verifies with a read-only quote. Never prints secrets.

One-time setup: register the redirect URI below in the Upstox app settings (account.upstox.com ->
My Apps -> your app -> edit). Upstox requires the interactive login + 2FA daily by design;
this reduces the ritual to: run script, log in, done.

Usage: python3 tools/upstox_token.py
"""
import http.server
import pathlib
import subprocess
import sys
import urllib.parse
import webbrowser

import requests

ROOT = pathlib.Path(__file__).resolve().parents[1]
ENV = next(p for p in (ROOT / ".env", ROOT.parent / ".env") if p.exists())
REDIRECT = "http://localhost:8787/callback"  # must match the redirect URL registered in the Upstox app
SERVER, SERVER_ENV = "user@research-server", "/srv/deriv/.env"


def env_lines():
    return ENV.read_text().splitlines()


def find(pred):
    for line in env_lines():
        k, sep, v = line.partition("=")
        if sep and pred(k.lower()):
            return v.strip().strip("'\"")
    return None


def main():
    key = find(lambda k: "key" in k and "token" not in k)
    secret = find(lambda k: "secret" in k)
    if not (key and secret):
        sys.exit("API key/secret not found in .env")

    auth_url = ("https://api.upstox.com/v2/login/authorization/dialog?response_type=code"
                f"&client_id={key}&redirect_uri={urllib.parse.quote(REDIRECT, safe='')}")
    print("Opening Upstox login (finish the login + 2FA in the browser)...")
    webbrowser.open(auth_url)

    code = {}

    class H(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            code["v"] = urllib.parse.parse_qs(urllib.parse.urlparse(self.path).query).get("code", [None])[0]
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b"Token captured - you can close this tab.")

        def log_message(self, *a):
            pass

    port = urllib.parse.urlparse(REDIRECT).port or 80
    with http.server.HTTPServer(("localhost", port), H) as srv:
        while not code.get("v"):
            srv.handle_request()

    r = requests.post("https://api.upstox.com/v2/login/authorization/token",
                      data={"code": code["v"], "client_id": key, "client_secret": secret,
                            "redirect_uri": REDIRECT, "grant_type": "authorization_code"},
                      headers={"Accept": "application/json"}, timeout=30)
    r.raise_for_status()
    token = r.json()["access_token"]

    # replace the first line whose key contains "token" (matches src/upstox.py's parser)
    out, done = [], False
    for line in env_lines():
        k, sep, _ = line.partition("=")
        if sep and "token" in k.lower() and not done:
            out.append(f"{k}={token}")
            done = True
        else:
            out.append(line)
    if not done:
        out.append(f"UPSTOX_ACCESS_TOKEN={token}")
    ENV.write_text("\n".join(out) + "\n")
    ENV.chmod(0o600)
    print(f"token written to {ENV}")

    # VPN creds stay on this Mac: strip VPN_* lines before pushing to the shared server
    remote_env = "\n".join(l for l in env_lines() if not l.startswith("VPN_")) + "\n"
    push = subprocess.run(["ssh", SERVER, f"umask 077; cat > {SERVER_ENV} && chmod 600 {SERVER_ENV} && echo pushed"],
                          input=remote_env.encode(), capture_output=True)
    print(push.stdout.decode().strip() or f"server push FAILED: {push.stderr.decode().strip()}")

    q = requests.get("https://api.upstox.com/v3/market-quote/ltp",
                     params={"instrument_key": "NSE_INDEX|Nifty 50"},
                     headers={"Authorization": f"Bearer {token}", "Accept": "application/json"}, timeout=15)
    print("verify:", "OK" if q.ok else f"FAILED {q.status_code}",
          "- NIFTY", q.json().get("data", {}).get("NSE_INDEX:Nifty 50", {}).get("last_price") if q.ok else "")


if __name__ == "__main__":
    main()
