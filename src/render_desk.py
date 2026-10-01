"""Render the NSE Paper Desk page: web/desk_template.html + a dashboard.json (from dashboard.py) -> one HTML file,
which is published as a private web page and republished after each refresh."""
import json, pathlib, sys

ROOT = pathlib.Path(__file__).resolve().parents[1]

if __name__ == "__main__":
    data, out = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2])
    t = (ROOT / "web/desk_template.html").read_text()
    assert t.count("/*DATA*/null") == 1
    payload = json.dumps(json.loads(data.read_text()), separators=(",", ":")).replace("</", "<\\/")  # keep </script> inert
    out.write_text(t.replace("/*DATA*/null", payload))
    print(out, out.stat().st_size, "bytes")
